"""End-to-End RL x LLM Infra Systems Benchmark Suite (Logprob Kernels, Loss Kernels & Rollout Engines).

Measures controlled hardware latency (`ms` / `s`), throughput (`tok/s`), numerical accuracy, and
peak GPU VRAM (`MB`) across:
1. **Logprob Projection Backends**:
   - `naive_full_logits_ce` (Materializes full `[N, P+C, V]` logits)
   - `chunked_ce_k2` (Micro-chunked `F.cross_entropy`, `chunk_size=2`)
   - `pytorch_fused_tiled` (Prompt-skipping hidden slice + tiled `logsumexp` autograd)
   - `triton_fused_linear_logprobs` (Prompt-skipping + single-pass Triton Online-Softmax Gather & In-Place Bwd)
2. **GRPO/DAPO Loss Kernels**:
   - `pytorch_grpo_loss` vs `triton_fused_grpo_loss`
3. **Online RL Rollout Schedulers (`G in {4, 8}` on real GSM8K + Countdown reasoning prompts)**:
   - `hf_naive_no_early_stop` (Static full-length batch decode)
   - `hf_answer_and_ngram_loop_stop` (`</answer>` + 5-gram degeneration loop pruning)
   - `hf_prefix_kv_cache_compacted` (`1x` Prompt KV prefill + active-row KV compaction)
   - `entropy_tree_kv_forking` (Peak-entropy `<think>` KV slicing & subtree branching)
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
import time
from typing import Any

import torch
import yaml

from src.common import compute_completion_logprobs, load_model_and_tokenizer, sample_rollouts
from src.datasets_industrial import build_reasoning_splits
from src.fused_ops import HAS_TRITON, triton_grpo_asymmetric_loss_sum
from src.grpo import grpo_asymmetric_token_loss_sum
from src.infra_rollout import sample_prefix_cached_rollouts, sample_tree_rollouts
from src.tracker import ExperimentTracker, maybe_apply_lora


def _sync_and_reset_vram() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _peak_vram_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    torch.cuda.synchronize()
    return round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1)


def benchmark_logprob_and_loss_kernels(
    policy_model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    completion_mask: torch.Tensor,
    prompt_len: int,
    iters: int = 3,
) -> dict[str, Any]:
    """Compare forward+backward latency, peak VRAM, and numerical parity across logprob & loss backends."""
    device = input_ids.device
    n_rows, total_len = input_ids.shape
    comp_len = total_len - prompt_len
    total_comp_tokens = n_rows * comp_len

    modes: list[tuple[str, int, str]] = [
        ("naive_full_logits_ce", 0, "chunked_ce"),
        ("chunked_ce_k2", 2, "chunked_ce"),
        ("pytorch_fused_tiled", 4, "fused_tiled"),
    ]
    if HAS_TRITON and input_ids.is_cuda:
        modes.append(("triton_fused_linear_logprobs", 4, "fused_triton"))

    policy_model.train()
    trainable = [p for p in policy_model.parameters() if p.requires_grad]
    ref_out: torch.Tensor | None = None
    logprob_results: list[dict[str, Any]] = []

    for label, c_size, lp_mode in modes:
        for p in trainable:
            p.grad = None
        _sync_and_reset_vram()

        # Warmup 1 pass
        lp_warm = compute_completion_logprobs(
            policy_model, input_ids, attention_mask, prompt_len, chunk_size=c_size, logprob_mode=lp_mode
        )
        (lp_warm * completion_mask).sum().backward()
        if ref_out is None:
            ref_out = lp_warm.detach().clone()
        max_diff = float((lp_warm.detach() - ref_out).abs().max().item())

        for p in trainable:
            p.grad = None
        _sync_and_reset_vram()
        t0 = time.perf_counter()
        for _ in range(iters):
            for p in trainable:
                p.grad = None
            lp = compute_completion_logprobs(
                policy_model, input_ids, attention_mask, prompt_len, chunk_size=c_size, logprob_mode=lp_mode
            )
            ((lp * completion_mask).sum() / max(total_comp_tokens, 1)).backward()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        mean_ms = (time.perf_counter() - t0) * 1000.0 / max(iters, 1)
        vram_mb = _peak_vram_mb()
        tok_s = total_comp_tokens / max(mean_ms / 1000.0, 1e-6)
        rec = {
            "backend": label,
            "fwd_bwd_ms": round(mean_ms, 2),
            "tok_per_s": round(tok_s, 1),
            "peak_vram_mb": vram_mb,
            "max_abs_diff_vs_naive": round(max_diff, 6),
        }
        logprob_results.append(rec)
        print(
            f"  [Logprob Bench] {label:<30} | {mean_ms:7.1f} ms | {tok_s:8.0f} tok/s | "
            f"Peak VRAM={vram_mb:6.1f} MB | diff={max_diff:.2e}",
            flush=True,
        )

    # Micro-benchmark GRPO/DAPO loss kernel (`[64, 512]` synthetic tensor on active device)
    loss_results: list[dict[str, Any]] = []
    b_syn, t_syn = (64, 512) if device.type == "cuda" else (8, 64)
    loss_iters = 40 if device.type == "cuda" else 5
    torch.manual_seed(42)
    base_lp = torch.randn(b_syn, t_syn, device=device, dtype=torch.float32)
    old_lp = base_lp.detach() + 0.05 * torch.randn_like(base_lp)
    ref_lp = base_lp.detach() + 0.10 * torch.randn_like(base_lp)
    adv_syn = torch.randn(b_syn, device=device, dtype=torch.float32)
    mask_syn = torch.ones(b_syn, t_syn, device=device, dtype=torch.float32)

    loss_fns: list[tuple[str, Any]] = [("pytorch_grpo_loss", grpo_asymmetric_token_loss_sum)]
    if HAS_TRITON and device.type == "cuda":
        loss_fns.append(("triton_fused_grpo_loss", triton_grpo_asymmetric_loss_sum))

    for l_name, fn in loss_fns:
        _sync_and_reset_vram()
        for _ in range(3):
            x = base_lp.detach().clone().requires_grad_(True)
            l_s, _, _ = fn(x, old_lp, ref_lp, adv_syn, mask_syn, 0.20, 0.28, 0.02)
            l_s.backward()
        _sync_and_reset_vram()
        t0 = time.perf_counter()
        for _ in range(loss_iters):
            x = base_lp.detach().clone().requires_grad_(True)
            l_s, _, _ = fn(x, old_lp, ref_lp, adv_syn, mask_syn, 0.20, 0.28, 0.02)
            l_s.backward()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / loss_iters
        vram = _peak_vram_mb()
        loss_results.append(
            {
                "kernel": l_name,
                "fwd_bwd_ms": round(ms, 3),
                "million_tok_per_s": round((b_syn * t_syn) / max(ms * 1000.0, 1e-6), 2),
                "peak_vram_mb": vram,
            }
        )
        print(f"  [Loss Kernel]   {l_name:<30} | {ms:7.3f} ms | Peak VRAM={vram:6.1f} MB", flush=True)

    return {"logprob_backends": logprob_results, "loss_kernels": loss_results}


def benchmark_rollout_strategies(
    policy_model: torch.nn.Module,
    tokenizer: Any,
    prompts: list[str],
    max_prompt_len: int,
    max_new_tokens: int,
    group_sizes: list[int],
) -> list[dict[str, Any]]:
    """Benchmark 4 rollout scheduling & KV-reuse strategies across `group_sizes`."""
    policy_model.eval()
    rows: list[dict[str, Any]] = []

    for g_size in group_sizes:
        strategies = [
            (
                "1_hf_naive_no_early_stop",
                lambda g=g_size: sample_rollouts(
                    policy_model,
                    tokenizer,
                    prompts,
                    max_prompt_len=max_prompt_len,
                    max_new_tokens=max_new_tokens,
                    temperature=0.9,
                    group_size=g,
                    gen_batch_size=len(prompts) * g,
                    stop_on_answer_tag=False,
                    stop_on_loop=False,
                ),
            ),
            (
                "2_hf_answer_and_ngram_loop_stop",
                lambda g=g_size: sample_rollouts(
                    policy_model,
                    tokenizer,
                    prompts,
                    max_prompt_len=max_prompt_len,
                    max_new_tokens=max_new_tokens,
                    temperature=0.9,
                    group_size=g,
                    gen_batch_size=len(prompts) * g,
                    stop_on_answer_tag=True,
                    stop_on_loop=True,
                ),
            ),
            (
                "3_prefix_kv_cache_compacted",
                lambda g=g_size: sample_prefix_cached_rollouts(
                    policy_model,
                    tokenizer,
                    prompts,
                    max_prompt_len=max_prompt_len,
                    max_new_tokens=max_new_tokens,
                    temperature=0.9,
                    group_size=g,
                    stop_on_answer_tag=True,
                    stop_on_loop=True,
                ),
            ),
            (
                "4_entropy_tree_kv_forking",
                lambda g=g_size: sample_tree_rollouts(
                    policy_model,
                    tokenizer,
                    prompts,
                    max_prompt_len=max_prompt_len,
                    max_new_tokens=max_new_tokens,
                    temperature=0.9,
                    group_size=g,
                    stop_on_answer_tag=True,
                    stop_on_loop=True,
                ),
            ),
        ]

        baseline_s: float | None = None
        for strat_name, fn in strategies:
            _sync_and_reset_vram()
            torch.manual_seed(1234 + g_size)
            roll = fn()
            vram_mb = _peak_vram_mb()
            if baseline_s is None:
                baseline_s = max(roll.rollout_latency_s, 1e-4)
            wall_speedup = baseline_s / max(roll.rollout_latency_s, 1e-4)
            tok_s = roll.num_generated_tokens / max(roll.rollout_latency_s, 1e-4)
            total_seqs = len(prompts) * g_size
            rec = {
                "group_size": g_size,
                "strategy": strat_name,
                "latency_s": roll.rollout_latency_s,
                "wall_speedup_vs_naive": round(wall_speedup, 2),
                "tok_per_s": round(tok_s, 1),
                "mean_tokens_per_seq": round(roll.num_generated_tokens / max(total_seqs, 1), 1),
                "loop_pruned_count": roll.loop_truncated_count,
                "kv_tokens_reused": roll.kv_tokens_reused,
                "mean_fork_entropy": roll.mean_fork_entropy,
                "peak_vram_mb": vram_mb,
            }
            rows.append(rec)
            print(
                f"  [Rollout G={g_size}] {strat_name:<32} | {roll.rollout_latency_s:6.2f}s "
                f"({wall_speedup:4.2f}x) | {tok_s:6.1f} tok/s | len={rec['mean_tokens_per_seq']:5.1f} | "
                f"kv_reused={roll.kv_tokens_reused:5d} | VRAM={vram_mb:6.1f}MB",
                flush=True,
            )
    return rows


def run_infra_benchmark(
    cfg: dict[str, Any],
    output_dir_override: str | None = None,
    synthetic_tiny: bool = False,
    enable_swanlab: bool = False,
    swanlab_project: str = "RL-4Day-Shanghai-Research",
    run_name: str | None = None,
) -> Path:
    model_cfg = cfg["model"]
    bench_cfg = cfg.get("infra_bench", {})
    out_dir = Path(output_dir_override or cfg["output"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    base_model, tokenizer, device = load_model_and_tokenizer(model_cfg, synthetic_tiny=synthetic_tiny)
    policy_model, _ = maybe_apply_lora(base_model, cfg.get("lora"))

    train_probs, _ = build_reasoning_splits(
        cfg["dataset"], cache_dir=model_cfg.get("cache_dir"), synthetic_tiny=synthetic_tiny
    )
    num_prompts = int(bench_cfg.get("num_prompts", 4))
    max_prompt_len = int(bench_cfg.get("max_prompt_len", 224))
    max_new_tokens = int(bench_cfg.get("max_new_tokens", 192))
    group_sizes = [int(g) for g in bench_cfg.get("group_sizes", [4, 8])]
    prompts = [p.prompt for p in train_probs[:num_prompts]]

    gpu_label = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    exp_name = run_name or "infra-systems-bench"
    tracker = ExperimentTracker(
        project=swanlab_project,
        run_name=exp_name,
        config={"algo": "infra_benchmark", "gpu": gpu_label, **cfg},
        output_dir=out_dir,
        enable_swanlab=enable_swanlab,
    )

    print(
        f"=== Running RL x LLM Infra End-to-End Benchmark (GPU={gpu_label}, Triton={HAS_TRITON}, "
        f"prompts={num_prompts}, group_sizes={group_sizes}) ===",
        flush=True,
    )

    rollout_rows = benchmark_rollout_strategies(
        policy_model, tokenizer, prompts, max_prompt_len, max_new_tokens, group_sizes
    )
    for idx, row in enumerate(rollout_rows, start=1):
        tracker.log_metrics(
            {
                "infra_rollout/latency_s": float(row["latency_s"]),
                "infra_rollout/wall_speedup": float(row["wall_speedup_vs_naive"]),
                "infra_rollout/tok_per_s": float(row["tok_per_s"]),
                "infra_rollout/peak_vram_mb": float(row["peak_vram_mb"]),
                "infra_rollout/kv_tokens_reused": float(row["kv_tokens_reused"]),
                "infra_rollout/group_size": float(row["group_size"]),
            },
            step=idx,
        )

    # Prepare realistic `[N, P + C]` batch for Logprob & GRPO Loss forward+backward kernel benchmark
    sample_batch = sample_prefix_cached_rollouts(
        policy_model,
        tokenizer,
        prompts,
        max_prompt_len=max_prompt_len,
        max_new_tokens=min(max_new_tokens, 160),
        temperature=0.8,
        group_size=group_sizes[0],
    )
    kernel_res = benchmark_logprob_and_loss_kernels(
        policy_model,
        sample_batch.input_ids,
        sample_batch.attention_mask,
        sample_batch.completion_mask,
        sample_batch.prompt_len,
        iters=int(bench_cfg.get("kernel_iters", 3)),
    )
    for idx, k_row in enumerate(kernel_res["logprob_backends"], start=1):
        tracker.log_metrics(
            {
                "infra_logprob/fwd_bwd_ms": float(k_row["fwd_bwd_ms"]),
                "infra_logprob/tok_per_s": float(k_row["tok_per_s"]),
                "infra_logprob/peak_vram_mb": float(k_row["peak_vram_mb"]),
            },
            step=idx,
            is_eval=True,
        )

    out_file = tracker.save_and_close(
        "infra_benchmark.json",
        extra={
            "gpu_name": gpu_label,
            "has_triton": HAS_TRITON,
            "model_name": model_cfg.get("model_name_or_path"),
            "rollout_benchmarks": rollout_rows,
            "kernel_benchmarks": kernel_res,
        },
    )
    print(f"Saved Infra systems benchmark results to {out_file}", flush=True)
    return out_file


def main() -> None:
    parser = argparse.ArgumentParser(description="RL x LLM Infra End-to-End GPU Benchmark.")
    parser.add_argument("--config", type=str, default="configs/w3_infra_bench.yaml")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--synthetic-tiny", action="store_true")
    parser.add_argument("--swanlab", action="store_true")
    parser.add_argument("--swanlab-project", type=str, default="RL-4Day-Shanghai-Research")
    parser.add_argument("--run-name", type=str, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    run_infra_benchmark(
        cfg,
        output_dir_override=args.output_dir,
        synthetic_tiny=args.synthetic_tiny,
        enable_swanlab=args.swanlab,
        swanlab_project=args.swanlab_project,
        run_name=args.run_name,
    )


if __name__ == "__main__":
    main()
