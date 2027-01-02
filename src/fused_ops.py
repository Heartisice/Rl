"""Fused Token-Tiled Linear Logprob & Asymmetric GRPO/DAPO Loss Kernels (Triton + PyTorch).

Eliminates the single largest VRAM bottleneck in LLM RL post-training: materializing the full
`[N, P + C, V]` float32 vocabulary logits tensor (`V = 151,936` on Qwen2.5, costing >2.5 GB VRAM
per forward/backward pass even on moderate micro-batches).

Key Systems Mechanisms:
1. **Prompt-Skipping Hidden-State Slicing**: Unwraps the CausalLM into `(backbone, lm_head)` and
   slices ONLY completion hidden states `H_comp = H[:, P - 1 : P + C - 1, :]` (`[N, C, D]`, `D << V`),
   skipping `lm_head` matrix multiplication on all prompt tokens completely.
2. **Tiled Online-Softmax Logprob Autograd (`fused_linear_logprobs`)**: Projects `tile_tokens` rows
   at a time (`[tile_tokens, V]`), computes exact `logp_i = Z_{i, y_i} - logsumexp(Z_i)` via a
   single-pass **Triton Online-Softmax Kernel** (or tiled PyTorch fallback on CPU), and saves only
   1D scalar `lse_i` (`[N * C]`) for exact in-place gradient recomputation in `backward()`.
3. **Triton Fused Asymmetric GRPO/DAPO Loss (`fused_grpo_loss`)**: Fuses importance ratio,
   DAPO Clip-Higher `[1 - eps_low, 1 + eps_high]`, and Schulman `k3` KL into a single elementwise
   Triton kernel without intermediate `[N, C]` HBM round-trips.
"""

from __future__ import annotations

import importlib.util

import torch
import torch.nn as nn
import torch.nn.functional as F

HAS_TRITON = importlib.util.find_spec("triton") is not None

if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _online_logsoftmax_gather_fwd_kernel(
        logits_ptr,
        targets_ptr,
        logp_ptr,
        lse_ptr,
        stride_row: int,
        vocab_size: int,
        BLOCK_V: tl.constexpr,
    ):
        """One program per token row: streaming online-softmax LSE + target logit gather."""
        row = tl.program_id(axis=0)
        row_start = logits_ptr + row * stride_row
        target = tl.load(targets_ptr + row)

        m_i = -float("inf")
        d_i = 0.0
        for v_start in range(0, vocab_size, BLOCK_V):
            cols = v_start + tl.arange(0, BLOCK_V)
            mask = cols < vocab_size
            z = tl.load(row_start + cols, mask=mask, other=-float("inf")).to(tl.float32)
            block_max = tl.max(z, axis=0)
            m_new = tl.maximum(m_i, block_max)
            d_i = d_i * tl.exp(m_i - m_new) + tl.sum(tl.exp(z - m_new), axis=0)
            m_i = m_new

        lse = m_i + tl.log(d_i)
        target_z = tl.load(row_start + target).to(tl.float32)
        tl.store(lse_ptr + row, lse)
        tl.store(logp_ptr + row, target_z - lse)

    @triton.jit
    def _logprob_grad_inplace_bwd_kernel(
        logits_ptr,
        targets_ptr,
        lse_ptr,
        grad_out_ptr,
        stride_row: int,
        vocab_size: int,
        BLOCK_V: tl.constexpr,
    ):
        """Overwrite `logits_ptr` in-place with `dL/dZ_{i,j} = g_i * (1[j==y_i] - exp(Z_{i,j} - lse_i))`."""
        row = tl.program_id(axis=0)
        row_start = logits_ptr + row * stride_row
        target = tl.load(targets_ptr + row)
        lse = tl.load(lse_ptr + row).to(tl.float32)
        g = tl.load(grad_out_ptr + row).to(tl.float32)

        for v_start in range(0, vocab_size, BLOCK_V):
            cols = v_start + tl.arange(0, BLOCK_V)
            mask = cols < vocab_size
            z = tl.load(row_start + cols, mask=mask, other=-float("inf")).to(tl.float32)
            prob = tl.exp(z - lse)
            indicator = tl.where(cols == target, 1.0, 0.0)
            dz = g * (indicator - prob)
            tl.store(row_start + cols, dz.to(logits_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _fused_grpo_fwd_kernel(
        logp_ptr,
        old_logp_ptr,
        ref_logp_ptr,
        adv_ptr,
        mask_ptr,
        loss_ptr,
        kl_ptr,
        clip_flag_ptr,
        n_elements: int,
        seq_len: int,
        clip_eps_low: float,
        clip_eps_high: float,
        kl_beta: float,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        valid = offs < n_elements

        m = tl.load(mask_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        logp = tl.load(logp_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        old_logp = tl.load(old_logp_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        ref_logp = tl.load(ref_logp_ptr + offs, mask=valid, other=0.0).to(tl.float32)

        row_idx = offs // seq_len
        adv = tl.load(adv_ptr + row_idx, mask=valid, other=0.0).to(tl.float32)

        ratio = tl.exp(logp - old_logp)
        low_bound = 1.0 - clip_eps_low
        high_bound = 1.0 + clip_eps_high
        clipped_ratio = tl.minimum(tl.maximum(ratio, low_bound), high_bound)
        pg_loss = -tl.minimum(ratio * adv, clipped_ratio * adv)

        is_clipped = ((adv > 0.0) & (ratio > high_bound)) | ((adv < 0.0) & (ratio < low_bound))
        tl.store(clip_flag_ptr + offs, tl.where(is_clipped, m, 0.0), mask=valid)

        log_diff = ref_logp - logp
        kl = tl.exp(log_diff) - log_diff - 1.0
        tl.store(kl_ptr + offs, kl * m, mask=valid)
        tl.store(loss_ptr + offs, (pg_loss + kl_beta * kl) * m, mask=valid)

    @triton.jit
    def _fused_grpo_bwd_kernel(
        logp_ptr,
        old_logp_ptr,
        ref_logp_ptr,
        adv_ptr,
        mask_ptr,
        grad_logp_ptr,
        scale_factor: float,
        n_elements: int,
        seq_len: int,
        clip_eps_low: float,
        clip_eps_high: float,
        kl_beta: float,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        valid = offs < n_elements

        m = tl.load(mask_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        logp = tl.load(logp_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        old_logp = tl.load(old_logp_ptr + offs, mask=valid, other=0.0).to(tl.float32)
        ref_logp = tl.load(ref_logp_ptr + offs, mask=valid, other=0.0).to(tl.float32)

        row_idx = offs // seq_len
        adv = tl.load(adv_ptr + row_idx, mask=valid, other=0.0).to(tl.float32)

        ratio = tl.exp(logp - old_logp)
        unclipped = ((adv >= 0.0) & (ratio <= 1.0 + clip_eps_high)) | (
            (adv < 0.0) & (ratio >= 1.0 - clip_eps_low)
        )
        d_pg = tl.where(unclipped, -ratio * adv, 0.0)
        d_kl = kl_beta * (1.0 - tl.exp(ref_logp - logp))
        tl.store(grad_logp_ptr + offs, (d_pg + d_kl) * m * scale_factor, mask=valid)


def _tile_logprob_fwd(
    z_tile: torch.Tensor,
    y_tile: torch.Tensor,
    use_triton: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, vocab_size = z_tile.shape
    if use_triton and HAS_TRITON and z_tile.is_cuda:
        z_c = z_tile.contiguous()
        y_c = y_tile.contiguous()
        logp_tile = torch.empty((rows,), device=z_c.device, dtype=torch.float32)
        lse_tile = torch.empty((rows,), device=z_c.device, dtype=torch.float32)
        _online_logsoftmax_gather_fwd_kernel[(rows,)](
            z_c,
            y_c,
            logp_tile,
            lse_tile,
            stride_row=z_c.stride(0),
            vocab_size=vocab_size,
            BLOCK_V=2048,
        )
        return logp_tile, lse_tile

    z_f32 = z_tile.to(torch.float32)
    lse_tile = torch.logsumexp(z_f32, dim=-1)
    target_z = z_f32.gather(dim=-1, index=y_tile.unsqueeze(-1)).squeeze(-1)
    return target_z - lse_tile, lse_tile


def _tile_logprob_bwd_dz(
    z_tile: torch.Tensor,
    y_tile: torch.Tensor,
    lse_tile: torch.Tensor,
    grad_tile: torch.Tensor,
    use_triton: bool,
) -> torch.Tensor:
    rows, vocab_size = z_tile.shape
    if use_triton and HAS_TRITON and z_tile.is_cuda:
        z_c = z_tile.contiguous()
        _logprob_grad_inplace_bwd_kernel[(rows,)](
            z_c,
            y_tile.contiguous(),
            lse_tile.contiguous(),
            grad_tile.contiguous(),
            stride_row=z_c.stride(0),
            vocab_size=vocab_size,
            BLOCK_V=2048,
        )
        return z_c

    probs = torch.exp(z_tile.to(torch.float32) - lse_tile.unsqueeze(-1))
    dz_f32 = -probs
    dz_f32.scatter_add_(
        dim=-1,
        index=y_tile.unsqueeze(-1),
        src=torch.ones((rows, 1), device=z_tile.device, dtype=torch.float32),
    )
    dz_f32.mul_(grad_tile.to(torch.float32).unsqueeze(-1))
    return dz_f32.to(z_tile.dtype)


class _FusedLinearLogprobAutograd(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        targets: torch.Tensor,
        tile_tokens: int,
        use_triton: bool,
    ) -> torch.Tensor:
        assert hidden_states.ndim == 3, f"Expected [N, C, D] hidden_states, got {hidden_states.shape}"
        assert targets.shape == hidden_states.shape[:2]
        assert weight.ndim == 2 and weight.shape[1] == hidden_states.shape[2]
        assert tile_tokens >= 1

        batch_rows, comp_len, hidden_dim = hidden_states.shape
        total_tokens = batch_rows * comp_len
        flat_h = hidden_states.reshape(total_tokens, hidden_dim)
        flat_y = targets.reshape(total_tokens).to(torch.long)

        w_cast = weight.to(flat_h.dtype)
        b_cast = bias.to(flat_h.dtype) if bias is not None else None

        logp_out = torch.empty((total_tokens,), device=flat_h.device, dtype=torch.float32)
        lse_out = torch.empty((total_tokens,), device=flat_h.device, dtype=torch.float32)

        for start in range(0, total_tokens, tile_tokens):
            end = min(start + tile_tokens, total_tokens)
            z_tile = F.linear(flat_h[start:end], w_cast, b_cast)
            lp_tile, lse_tile = _tile_logprob_fwd(z_tile, flat_y[start:end], use_triton=use_triton)
            logp_out[start:end] = lp_tile
            lse_out[start:end] = lse_tile

        has_bias = bias is not None
        saved = (flat_h, weight, bias, flat_y, lse_out) if has_bias else (flat_h, weight, flat_y, lse_out)
        ctx.save_for_backward(*saved)
        ctx.has_bias = has_bias
        ctx.orig_shape = (batch_rows, comp_len, hidden_dim)
        ctx.tile_tokens = tile_tokens
        ctx.use_triton = use_triton
        return logp_out.view(batch_rows, comp_len)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if ctx.has_bias:
            flat_h, weight, bias, flat_y, lse_out = ctx.saved_tensors
        else:
            flat_h, weight, flat_y, lse_out = ctx.saved_tensors
            bias = None

        batch_rows, comp_len, hidden_dim = ctx.orig_shape
        total_tokens = batch_rows * comp_len
        flat_grad = grad_output.reshape(total_tokens).to(torch.float32)

        w_cast = weight.to(flat_h.dtype)
        b_cast = bias.to(flat_h.dtype) if bias is not None else None

        need_dh = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        need_db = ctx.has_bias and ctx.needs_input_grad[2]

        grad_h = torch.empty_like(flat_h) if need_dh else None
        grad_w = torch.zeros_like(weight, dtype=torch.float32) if need_dw else None
        grad_b = torch.zeros_like(bias, dtype=torch.float32) if (need_db and bias is not None) else None

        for start in range(0, total_tokens, ctx.tile_tokens):
            end = min(start + ctx.tile_tokens, total_tokens)
            h_tile = flat_h[start:end]
            z_tile = F.linear(h_tile, w_cast, b_cast)
            dz_tile = _tile_logprob_bwd_dz(
                z_tile,
                flat_y[start:end],
                lse_out[start:end],
                flat_grad[start:end],
                use_triton=ctx.use_triton,
            )
            if need_dh and grad_h is not None:
                grad_h[start:end] = dz_tile @ w_cast
            if need_dw and grad_w is not None:
                grad_w.add_(dz_tile.to(torch.float32).t() @ h_tile.to(torch.float32))
            if need_db and grad_b is not None:
                grad_b.add_(dz_tile.to(torch.float32).sum(dim=0))

        dh_reshaped = grad_h.view(batch_rows, comp_len, hidden_dim) if grad_h is not None else None
        dw_cast = grad_w.to(weight.dtype) if grad_w is not None else None
        db_cast = grad_b.to(bias.dtype) if (grad_b is not None and bias is not None) else None
        return dh_reshaped, dw_cast, db_cast, None, None, None


def fused_linear_logprobs(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    bias: torch.Tensor | None = None,
    tile_tokens: int = 256,
    use_triton: bool = True,
) -> torch.Tensor:
    """Compute `[N, C]` target token logprobs from `[N, C, D]` hidden states without full `[N, C, V]` allocation."""
    active_triton = bool(use_triton and HAS_TRITON and hidden_states.is_cuda)
    return _FusedLinearLogprobAutograd.apply(
        hidden_states, weight, bias, targets, tile_tokens, active_triton
    )


def extract_causal_backbone_and_head(model: nn.Module) -> tuple[nn.Module, nn.Linear]:
    """Unwrap PEFT/HF CausalLM into `(transformer_backbone, lm_head)` preserving live LoRA hooks."""
    unwrapped = model.get_base_model() if hasattr(model, "get_base_model") else model
    lm_head = unwrapped.get_output_embeddings()
    assert isinstance(lm_head, nn.Linear), f"Expected nn.Linear output embeddings, got {type(lm_head)}"
    backbone_attr = getattr(unwrapped, "base_model_prefix", "model")
    assert hasattr(unwrapped, backbone_attr), f"Model missing backbone attribute {backbone_attr!r}"
    backbone = getattr(unwrapped, backbone_attr)
    return backbone, lm_head


class _FusedGRPOLossSumAutograd(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        logprobs: torch.Tensor,
        old_logprobs: torch.Tensor,
        ref_logprobs: torch.Tensor,
        advantages: torch.Tensor,
        mask: torch.Tensor,
        clip_eps_low: float,
        clip_eps_high: float,
        kl_beta: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert HAS_TRITON and logprobs.is_cuda, "Triton fused GRPO loss requires CUDA + triton."
        logp_c = logprobs.contiguous()
        old_c = old_logprobs.contiguous()
        ref_c = ref_logprobs.contiguous()
        adv_c = advantages.contiguous()
        mask_c = mask.contiguous()

        n_elements = logp_c.numel()
        seq_len = logp_c.shape[1]
        token_loss = torch.empty_like(logp_c, dtype=torch.float32)
        token_kl = torch.empty_like(logp_c, dtype=torch.float32)
        clip_flags = torch.empty_like(logp_c, dtype=torch.float32)

        block_size = 1024
        grid = ((n_elements + block_size - 1) // block_size,)
        _fused_grpo_fwd_kernel[grid](
            logp_c,
            old_c,
            ref_c,
            adv_c,
            mask_c,
            token_loss,
            token_kl,
            clip_flags,
            n_elements=n_elements,
            seq_len=seq_len,
            clip_eps_low=clip_eps_low,
            clip_eps_high=clip_eps_high,
            kl_beta=kl_beta,
            BLOCK_SIZE=block_size,
        )
        ctx.save_for_backward(logp_c, old_c, ref_c, adv_c, mask_c)
        ctx.clip_eps_low = clip_eps_low
        ctx.clip_eps_high = clip_eps_high
        ctx.kl_beta = kl_beta
        ctx.mark_non_differentiable(token_kl, clip_flags)
        return token_loss.sum(), token_kl.sum(), clip_flags.sum()

    @staticmethod
    def backward(ctx, grad_loss_sum: torch.Tensor, _grad_kl: torch.Tensor, _grad_clip: torch.Tensor):
        logp_c, old_c, ref_c, adv_c, mask_c = ctx.saved_tensors
        n_elements = logp_c.numel()
        seq_len = logp_c.shape[1]
        grad_logp = torch.empty_like(logp_c, dtype=torch.float32)
        scale_factor = float(grad_loss_sum.to(torch.float32).item())

        block_size = 1024
        grid = ((n_elements + block_size - 1) // block_size,)
        _fused_grpo_bwd_kernel[grid](
            logp_c,
            old_c,
            ref_c,
            adv_c,
            mask_c,
            grad_logp,
            scale_factor=scale_factor,
            n_elements=n_elements,
            seq_len=seq_len,
            clip_eps_low=ctx.clip_eps_low,
            clip_eps_high=ctx.clip_eps_high,
            kl_beta=ctx.kl_beta,
            BLOCK_SIZE=block_size,
        )
        return grad_logp.to(logp_c.dtype), None, None, None, None, None, None, None


def triton_grpo_asymmetric_loss_sum(
    cur_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    completion_mask: torch.Tensor,
    clip_eps_low: float = 0.20,
    clip_eps_high: float = 0.28,
    kl_beta: float = 0.02,
) -> tuple[torch.Tensor, float, float]:
    """Triton-fused drop-in replacement for `grpo_asymmetric_token_loss_sum`."""
    loss_sum, kl_sum_t, clip_sum_t = _FusedGRPOLossSumAutograd.apply(
        cur_logprobs,
        old_logprobs,
        ref_logprobs,
        advantages,
        completion_mask,
        clip_eps_low,
        clip_eps_high,
        kl_beta,
    )
    return loss_sum, float(kl_sum_t.detach().item()), float(clip_sum_t.detach().item())
