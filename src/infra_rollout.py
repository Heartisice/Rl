"""KV-Cache Prefix Sharing & High-Entropy KV-Forking Tree Rollout for RLVR Exploration.

Implements two inference-systems accelerations integrated directly with `RolloutSamples`:
1. **Prompt Prefix KV Broadcasting (`sample_prefix_cached_rollouts`)**:
   Prefills `[B, P]` prompts once (`1x` compute instead of `Gx` redundant prefills), broadcasts
   `DynamicCache` to `[B * G, P]`, and decodes with active-row compaction on `</answer>` or
   5-gram degeneration loops.
2. **Peak-Entropy KV-Forking Tree Rollout (`sample_tree_rollouts`)**:
   Decodes `num_trunks` reasoning trunks per prompt while tracking exact token-level Shannon
   entropy `H_t = -sum_v p_v log p_v`, locates the highest-uncertainty reasoning decision step
   `t*` inside the first half of `<think>`, slices the live `DynamicCache` at `P + t*`, and forks
   sibling reasoning branches without recomputing either the prompt or the shared `<think>` stem!
"""

from __future__ import annotations

import time
from typing import Any

import torch
from transformers.cache_utils import DynamicCache

from src.common import RolloutSamples, _find_subseq_end
from src.tracker import detect_ngram_loop_cutoff


def num_cached_layers(cache: DynamicCache) -> int:
    if hasattr(cache, "layers"):
        return len(cache.layers)
    return len(cache)


def get_layer_kv(cache: DynamicCache, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
    if hasattr(cache, "layers"):
        layer = cache.layers[layer_idx]
        assert layer.keys is not None and layer.values is not None
        return layer.keys, layer.values
    return cache[layer_idx]


def clone_and_expand_kv_cache(cache: DynamicCache, repeats: int) -> DynamicCache:
    """Broadcast `[B, H_kv, L, D]` KV cache into `[B * repeats, H_kv, L, D]`."""
    assert repeats >= 1
    out = DynamicCache()
    n_layers = num_cached_layers(cache)
    for idx in range(n_layers):
        k, v = get_layer_kv(cache, idx)
        k_rep = k.repeat_interleave(repeats, dim=0).contiguous() if repeats > 1 else k.clone()
        v_rep = v.repeat_interleave(repeats, dim=0).contiguous() if repeats > 1 else v.clone()
        out.update(k_rep, v_rep, idx)
    return out


def select_kv_batch_rows(cache: DynamicCache, row_indices: torch.Tensor) -> DynamicCache:
    """Compact active rows in `DynamicCache` when completed or loop-pruned trajectories exit."""
    assert row_indices.ndim == 1 and row_indices.numel() >= 1
    out = DynamicCache()
    n_layers = num_cached_layers(cache)
    for idx in range(n_layers):
        k, v = get_layer_kv(cache, idx)
        out.update(
            k.index_select(0, row_indices).contiguous(),
            v.index_select(0, row_indices).contiguous(),
            idx,
        )
    return out


def fork_kv_cache_at_step(
    cache: DynamicCache,
    batch_idx: int,
    prefix_total_len: int,
    num_branches: int,
) -> DynamicCache:
    """Slice trajectory `batch_idx`'s KV cache `[0 : prefix_total_len]` and fork `num_branches` copies."""
    assert prefix_total_len >= 1 and num_branches >= 1
    out = DynamicCache()
    n_layers = num_cached_layers(cache)
    for idx in range(n_layers):
        k, v = get_layer_kv(cache, idx)
        assert 0 <= batch_idx < k.shape[0] and prefix_total_len <= k.shape[2]
        k_slice = k[batch_idx : batch_idx + 1, :, :prefix_total_len, :].expand(
            num_branches, -1, -1, -1
        ).contiguous()
        v_slice = v[batch_idx : batch_idx + 1, :, :prefix_total_len, :].expand(
            num_branches, -1, -1, -1
        ).contiguous()
        out.update(k_slice, v_slice, idx)
    return out


def sample_next_token(logits: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
    """Nucleus (`top_p`) + temperature token sampler over `[N, V]` logits."""
    if temperature <= 0.0:
        return logits.argmax(dim=-1, keepdim=True)
    scaled = logits.to(torch.float32) / temperature
    probs = torch.softmax(scaled, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        cutoff = (cum_probs - sorted_probs) >= top_p
        sorted_probs = sorted_probs.masked_fill(cutoff, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        sampled_pos = torch.multinomial(sorted_probs, num_samples=1)
        return sorted_idx.gather(dim=-1, index=sampled_pos)
    return torch.multinomial(probs, num_samples=1)


def shannon_entropy_from_logits(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Exact Shannon entropy `H(p)` in nats for `[N, V]` logits."""
    scaled = logits.to(torch.float32) / max(temperature, 1e-5)
    log_probs = torch.log_softmax(scaled, dim=-1)
    probs = torch.exp(log_probs)
    return -(probs * log_probs).sum(dim=-1)


def _is_row_done(
    tokens: list[int],
    eos_id: int | None,
    close_tag_ids: list[int],
    user_stop_ids: list[int],
    check_loop: bool,
) -> tuple[bool, bool]:
    """Return `(is_finished, stopped_by_loop)`."""
    if eos_id is not None and tokens and tokens[-1] == eos_id:
        return True, False
    if close_tag_ids and len(tokens) >= len(close_tag_ids):
        if tokens[-len(close_tag_ids) :] == close_tag_ids or _find_subseq_end(tokens[-24:], close_tag_ids) is not None:
            return True, False
    if user_stop_ids and len(tokens) >= len(user_stop_ids):
        if _find_subseq_end(tokens[-24:], user_stop_ids) is not None:
            return True, False
    if check_loop and detect_ngram_loop_cutoff(tokens) is not None:
        return True, True
    return False, False


@torch.no_grad()
def _compacted_decode_from_kv(
    model: torch.nn.Module,
    init_next_tokens: torch.Tensor,
    init_attn_mask: torch.Tensor,
    kv_cache: DynamicCache,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    eos_id: int | None,
    close_tag_ids: list[int],
    user_stop_ids: list[int],
    stop_on_loop: bool,
    loop_check_interval: int = 8,
) -> tuple[list[list[int]], int]:
    """Decode `N` trajectories from prefilled `kv_cache`, compacting finished rows out of active batch."""
    total_n = init_next_tokens.shape[0]
    device = init_next_tokens.device
    generated: list[list[int]] = [[int(init_next_tokens[i, 0].item())] for i in range(total_n)]
    if max_new_tokens <= 1:
        return generated, 0

    active_ids = list(range(total_n))
    cur_tokens = init_next_tokens
    cur_mask = init_attn_mask
    cur_cache = kv_cache
    loop_stops = 0

    keep0 = [
        i
        for i, gid in enumerate(active_ids)
        if not _is_row_done(generated[gid], eos_id, close_tag_ids, user_stop_ids, False)[0]
    ]
    if not keep0:
        return generated, 0
    if len(keep0) < len(active_ids):
        idx_t = torch.tensor(keep0, device=device, dtype=torch.long)
        active_ids = [active_ids[i] for i in keep0]
        cur_tokens = cur_tokens.index_select(0, idx_t)
        cur_mask = cur_mask.index_select(0, idx_t)
        cur_cache = select_kv_batch_rows(cur_cache, idx_t)

    for step in range(1, max_new_tokens):
        cur_mask = torch.cat(
            [cur_mask, torch.ones((cur_tokens.shape[0], 1), device=device, dtype=cur_mask.dtype)],
            dim=1,
        )
        out = model(
            input_ids=cur_tokens,
            attention_mask=cur_mask,
            past_key_values=cur_cache,
            use_cache=True,
        )
        cur_cache = out.past_key_values
        next_tok = sample_next_token(out.logits[:, -1, :], temperature=temperature, top_p=top_p)
        check_loop = stop_on_loop and ((step + 1) % max(loop_check_interval, 1) == 0)

        keep_local: list[int] = []
        for local_i, gid in enumerate(active_ids):
            generated[gid].append(int(next_tok[local_i, 0].item()))
            done, by_loop = _is_row_done(
                generated[gid], eos_id, close_tag_ids, user_stop_ids, check_loop
            )
            if by_loop:
                loop_stops += 1
            if not done:
                keep_local.append(local_i)

        if not keep_local:
            break
        if len(keep_local) < len(active_ids):
            idx_t = torch.tensor(keep_local, device=device, dtype=torch.long)
            active_ids = [active_ids[i] for i in keep_local]
            cur_tokens = next_tok.index_select(0, idx_t)
            cur_mask = cur_mask.index_select(0, idx_t)
            cur_cache = select_kv_batch_rows(cur_cache, idx_t)
        else:
            cur_tokens = next_tok

    return generated, loop_stops


def _pack_rollout_samples(
    tokenizer: Any,
    prompt_ids_rep: torch.Tensor,
    prompt_mask_rep: torch.Tensor,
    token_rows: list[list[int]],
    close_tag_ids: list[int],
    stop_on_loop: bool,
    rollout_dt: float,
    extra_loop_stops: int = 0,
    kv_tokens_reused: int = 0,
    mean_fork_entropy: float = 0.0,
) -> RolloutSamples:
    device = prompt_ids_rep.device
    total_n, prompt_len = prompt_ids_rep.shape
    assert len(token_rows) == total_n
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id
    max_comp_len = max((len(r) for r in token_rows), default=1)
    max_comp_len = max(max_comp_len, 1)

    comp_ids = torch.full((total_n, max_comp_len), pad_id, dtype=torch.long, device=device)
    comp_mask = torch.zeros((total_n, max_comp_len), dtype=torch.float32, device=device)
    loop_trunc_cnt = extra_loop_stops

    for i, row_list in enumerate(token_rows):
        valid_len = len(row_list)
        if eos_id is not None and eos_id != pad_id and eos_id in row_list:
            valid_len = min(valid_len, row_list.index(eos_id) + 1)
        if close_tag_ids:
            tag_end = _find_subseq_end(row_list[:valid_len], close_tag_ids)
            if tag_end is not None:
                valid_len = min(valid_len, tag_end)
        if stop_on_loop:
            loop_cut = detect_ngram_loop_cutoff(row_list[:valid_len])
            if loop_cut is not None and loop_cut < valid_len:
                valid_len = loop_cut
                loop_trunc_cnt += 1
        while valid_len > 1 and row_list[valid_len - 1] == pad_id:
            valid_len -= 1
        valid_len = max(valid_len, 1)
        if row_list:
            slice_ids = row_list[:valid_len]
            comp_ids[i, : len(slice_ids)] = torch.tensor(slice_ids, dtype=torch.long, device=device)
            comp_mask[i, : len(slice_ids)] = 1.0
        else:
            comp_mask[i, 0] = 1.0

    full_ids = torch.cat([prompt_ids_rep, comp_ids], dim=1)
    full_mask = torch.cat([prompt_mask_rep, comp_mask.to(prompt_mask_rep.dtype)], dim=1)
    completions = tokenizer.batch_decode(comp_ids, skip_special_tokens=True)
    completions = [
        (t.split("</answer>", 1)[0] + "</answer>") if "</answer>" in t else t for t in completions
    ]
    return RolloutSamples(
        input_ids=full_ids,
        attention_mask=full_mask,
        completion_mask=comp_mask,
        prompt_len=prompt_len,
        completions=completions,
        num_generated_tokens=int(comp_mask.sum().item()),
        rollout_latency_s=round(rollout_dt, 3),
        loop_truncated_count=loop_trunc_cnt,
        kv_tokens_reused=kv_tokens_reused,
        mean_fork_entropy=round(mean_fork_entropy, 4),
    )


@torch.no_grad()
def sample_prefix_cached_rollouts(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: list[str],
    max_prompt_len: int = 224,
    max_new_tokens: int = 256,
    temperature: float = 0.9,
    top_p: float = 0.95,
    group_size: int = 4,
    stop_on_answer_tag: bool = True,
    stop_on_loop: bool = True,
) -> RolloutSamples:
    """Prefill `[B, P]` prompts ONCE, broadcast KV cache `Gx`, and decode with active-row compaction."""
    assert prompts and group_size >= 1
    t0 = time.perf_counter()
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device

    prev_side = getattr(tokenizer, "padding_side", "left")
    tokenizer.padding_side = "left"
    enc = tokenizer(
        prompts, return_tensors="pt", padding=True, truncation=True, max_length=max_prompt_len
    ).to(device)
    tokenizer.padding_side = prev_side

    prompt_ids = enc["input_ids"]
    prompt_mask = enc["attention_mask"]
    prompt_toks = int(prompt_mask.sum().item())

    close_tag_ids = (
        (
            tokenizer.encode_single("</answer>", 16)
            if hasattr(tokenizer, "encode_single")
            else tokenizer.encode("</answer>", add_special_tokens=False)
        )
        if stop_on_answer_tag
        else []
    )
    user_stop_ids = (
        tokenizer.encode_single("\nUser:", 16)
        if hasattr(tokenizer, "encode_single")
        else tokenizer.encode("\nUser:", add_special_tokens=False)
    )

    prefill_cache = DynamicCache()
    prefill_out = model(
        input_ids=prompt_ids,
        attention_mask=prompt_mask,
        past_key_values=prefill_cache,
        use_cache=True,
    )
    expanded_cache = clone_and_expand_kv_cache(prefill_out.past_key_values, group_size)
    rep_logits = prefill_out.logits[:, -1, :].repeat_interleave(group_size, dim=0)
    first_tokens = sample_next_token(rep_logits, temperature=temperature, top_p=top_p)
    rep_ids = prompt_ids.repeat_interleave(group_size, dim=0)
    rep_mask = prompt_mask.repeat_interleave(group_size, dim=0)

    token_rows, loop_stops = _compacted_decode_from_kv(
        model=model,
        init_next_tokens=first_tokens,
        init_attn_mask=rep_mask,
        kv_cache=expanded_cache,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        eos_id=tokenizer.eos_token_id,
        close_tag_ids=close_tag_ids,
        user_stop_ids=user_stop_ids,
        stop_on_loop=stop_on_loop,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    if was_training:
        model.train()

    return _pack_rollout_samples(
        tokenizer=tokenizer,
        prompt_ids_rep=rep_ids,
        prompt_mask_rep=rep_mask,
        token_rows=token_rows,
        close_tag_ids=close_tag_ids,
        stop_on_loop=stop_on_loop,
        rollout_dt=dt,
        extra_loop_stops=loop_stops,
        kv_tokens_reused=prompt_toks * max(group_size - 1, 0),
        mean_fork_entropy=0.0,
    )


@torch.no_grad()
def sample_tree_rollouts(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: list[str],
    max_prompt_len: int = 224,
    max_new_tokens: int = 256,
    temperature: float = 0.9,
    top_p: float = 0.95,
    group_size: int = 4,
    stop_on_answer_tag: bool = True,
    stop_on_loop: bool = True,
    min_fork_offset: int = 6,
    max_fork_fraction: float = 0.55,
) -> RolloutSamples:
    """High-Entropy KV-Forking Tree Rollout: decode trunks, find peak-entropy step `t*`, and branch subtrees."""
    assert prompts and group_size >= 2
    t0 = time.perf_counter()
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device

    prev_side = getattr(tokenizer, "padding_side", "left")
    tokenizer.padding_side = "left"
    enc = tokenizer(
        prompts, return_tensors="pt", padding=True, truncation=True, max_length=max_prompt_len
    ).to(device)
    tokenizer.padding_side = prev_side

    prompt_ids = enc["input_ids"]
    prompt_mask = enc["attention_mask"]
    batch_size, prompt_seq_len = prompt_ids.shape
    valid_prompt_lens = prompt_mask.sum(dim=1)
    eos_id = tokenizer.eos_token_id

    close_tag_ids = (
        (
            tokenizer.encode_single("</answer>", 16)
            if hasattr(tokenizer, "encode_single")
            else tokenizer.encode("</answer>", add_special_tokens=False)
        )
        if stop_on_answer_tag
        else []
    )
    user_stop_ids = (
        tokenizer.encode_single("\nUser:", 16)
        if hasattr(tokenizer, "encode_single")
        else tokenizer.encode("\nUser:", add_special_tokens=False)
    )

    # Use 2 independent trunks when G >= 6 (root diversity + mid-chain branching), else 1 trunk
    num_trunks = 2 if group_size >= 6 else 1
    total_trunks = batch_size * num_trunks

    prefill_cache = DynamicCache()
    prefill_out = model(
        input_ids=prompt_ids,
        attention_mask=prompt_mask,
        past_key_values=prefill_cache,
        use_cache=True,
    )
    trunk_cache = clone_and_expand_kv_cache(prefill_out.past_key_values, num_trunks)
    trunk_prompt_mask = prompt_mask.repeat_interleave(num_trunks, dim=0)
    step_logits = prefill_out.logits[:, -1, :].repeat_interleave(num_trunks, dim=0)

    trunk_tokens: list[list[int]] = [[] for _ in range(total_trunks)]
    trunk_entropies: list[list[float]] = [[] for _ in range(total_trunks)]
    trunk_logits_hist: list[list[torch.Tensor]] = [[] for _ in range(total_trunks)]
    finished = [False] * total_trunks
    total_loop_stops = 0

    cur_tok = sample_next_token(step_logits, temperature=temperature, top_p=top_p)
    init_ent = shannon_entropy_from_logits(step_logits, temperature=temperature)
    for r in range(total_trunks):
        tid = int(cur_tok[r, 0].item())
        trunk_tokens[r].append(tid)
        trunk_entropies[r].append(float(init_ent[r].item()))
        trunk_logits_hist[r].append(step_logits[r].detach())
        done, _ = _is_row_done(trunk_tokens[r], eos_id, close_tag_ids, user_stop_ids, False)
        finished[r] = done

    cur_mask = trunk_prompt_mask
    for step in range(1, max_new_tokens):
        if all(finished):
            break
        cur_mask = torch.cat(
            [cur_mask, torch.ones((total_trunks, 1), device=device, dtype=cur_mask.dtype)], dim=1
        )
        out = model(
            input_ids=cur_tok,
            attention_mask=cur_mask,
            past_key_values=trunk_cache,
            use_cache=True,
        )
        trunk_cache = out.past_key_values
        step_logits = out.logits[:, -1, :]
        ent_vec = shannon_entropy_from_logits(step_logits, temperature=temperature)
        next_tok = sample_next_token(step_logits, temperature=temperature, top_p=top_p)
        check_loop = stop_on_loop and ((step + 1) % 8 == 0)

        for r in range(total_trunks):
            if not finished[r]:
                trunk_tokens[r].append(int(next_tok[r, 0].item()))
                trunk_entropies[r].append(float(ent_vec[r].item()))
                trunk_logits_hist[r].append(step_logits[r].detach())
                done, by_loop = _is_row_done(
                    trunk_tokens[r], eos_id, close_tag_ids, user_stop_ids, check_loop
                )
                if by_loop:
                    total_loop_stops += 1
                finished[r] = done
        cur_tok = next_tok

    # Fork sibling subtrees from each trunk's peak-entropy reasoning step `t*`
    all_token_rows: list[list[int]] = []
    peak_ents: list[float] = []
    kv_reused = int(valid_prompt_lens.sum().item()) * max(num_trunks - 1, 0)

    for b in range(batch_size):
        prompt_rows: list[list[int]] = []
        for tr_local in range(num_trunks):
            tr_idx = b * num_trunks + tr_local
            # Distribute `group_size` evenly across `num_trunks`
            target_k = (group_size // num_trunks) + (1 if tr_local < (group_size % num_trunks) else 0)
            t_seq = trunk_tokens[tr_idx]
            prompt_rows.append(t_seq)
            siblings = target_k - 1
            if siblings <= 0:
                continue

            t_len = len(t_seq)
            ent_seq = trunk_entropies[tr_idx]
            low_i = min(min_fork_offset, max(t_len - 1, 0))
            high_i = max(low_i + 1, min(int(t_len * max_fork_fraction), t_len))
            window = ent_seq[low_i:high_i]
            rel_peak = max(range(len(window)), key=lambda i: window[i]) if window else 0
            t_star = low_i + rel_peak
            peak_ents.append(ent_seq[t_star])

            shared_prefix = t_seq[:t_star]
            cached_len = prompt_seq_len + t_star
            rem_budget = max(max_new_tokens - t_star, 1)

            fork_kv = fork_kv_cache_at_step(
                trunk_cache, batch_idx=tr_idx, prefix_total_len=cached_len, num_branches=siblings
            )
            fork_logits = trunk_logits_hist[tr_idx][t_star].unsqueeze(0).expand(siblings, -1)
            branch_first = sample_next_token(fork_logits, temperature=temperature, top_p=top_p)
            base_m = torch.cat(
                [prompt_mask[b], torch.ones((t_star,), device=device, dtype=prompt_mask.dtype)],
                dim=0,
            )
            branch_mask = base_m.unsqueeze(0).expand(siblings, -1).contiguous()

            suffixes, b_loops = _compacted_decode_from_kv(
                model=model,
                init_next_tokens=branch_first,
                init_attn_mask=branch_mask,
                kv_cache=fork_kv,
                max_new_tokens=rem_budget,
                temperature=temperature,
                top_p=top_p,
                eos_id=eos_id,
                close_tag_ids=close_tag_ids,
                user_stop_ids=user_stop_ids,
                stop_on_loop=stop_on_loop,
            )
            total_loop_stops += b_loops
            for sfx in suffixes:
                prompt_rows.append(shared_prefix + sfx)
            kv_reused += (int(valid_prompt_lens[b].item()) + t_star) * siblings

        assert len(prompt_rows) == group_size
        all_token_rows.extend(prompt_rows)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    if was_training:
        model.train()

    rep_ids = prompt_ids.repeat_interleave(group_size, dim=0)
    rep_mask = prompt_mask.repeat_interleave(group_size, dim=0)
    mean_ent = (sum(peak_ents) / len(peak_ents)) if peak_ents else 0.0
    return _pack_rollout_samples(
        tokenizer=tokenizer,
        prompt_ids_rep=rep_ids,
        prompt_mask_rep=rep_mask,
        token_rows=all_token_rows,
        close_tag_ids=close_tag_ids,
        stop_on_loop=stop_on_loop,
        rollout_dt=dt,
        extra_loop_stops=total_loop_stops,
        kv_tokens_reused=kv_reused,
        mean_fork_entropy=mean_ent,
    )
