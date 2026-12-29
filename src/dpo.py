"""DPO / RPO Preference Alignment (Tutorial & Industrial Multi-Domain A100 Scale).

Supports both:
1. **Tutorial Mode** (`configs/default.yaml`): Minimal self-contained DPO on `Qwen2.5-0.5B`.
2. **Industrial Mode** (`configs/industrial_a100.yaml`):
   - `Qwen2.5-3B-Instruct` + 7-module Full-Linear LoRA (`r=32, alpha=64`) with **Zero-Memory Reference
     Adapter Toggle** (`with policy_model.disable_adapter():`).
   - 2,200+ training preference pairs & 200 validation pairs across real `GSM8K`, `Countdown`, and `Algebra`.
   - **cDPO Label Smoothing + RPO Length-Normalized SFT Anchor (`sft_alpha * NLL_chosen`)**, which
     prevents long-run DPO from degrading chosen-response token likelihoods.
   - Gradient accumulation, Cosine Warmup LR schedule, periodic validation preference margin AND
     240-problem Held-Out Generative `Pass@1` evaluation logged live to SwanLab!
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn.functional as F
import yaml

from src.common import (
    PreferenceExample,
    get_toy_preference_dataset,
    load_model_and_tokenizer,
)
from src.datasets_industrial import (
    PreferencePair,
    build_dpo_preference_splits,
    build_reasoning_splits,
)
from src.evaluator import evaluate_reasoning_suite
from src.tracker import (
    ExperimentTracker,
    build_cosine_warmup_scheduler,
    current_gpu_mem_mb,
    maybe_apply_lora,
)


def encode_preference_side(
    tokenizer: Any,
    examples: list[PreferenceExample] | list[PreferencePair],
    use_chosen: bool,
    max_seq_len: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tokenize `(prompt + response)` with right-padding and build shifted `response_mask`."""
    input_rows: list[list[int]] = []
    mask_rows: list[list[float]] = []
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id

    for ex in examples:
        resp_text = ex.chosen if use_chosen else ex.rejected
        if hasattr(tokenizer, "encode_single"):
            p_ids = tokenizer.encode_single(ex.prompt, max_seq_len // 2)
            r_ids = tokenizer.encode_single(resp_text, max_seq_len // 2) + [eos_id]
        else:
            p_ids = tokenizer.encode(ex.prompt, add_special_tokens=True)
            r_ids = tokenizer.encode(resp_text, add_special_tokens=False) + [eos_id]

        # Preserve full response if prompt + response exceeds max_seq_len by left-trimming prompt only if needed
        if len(p_ids) + len(r_ids) > max_seq_len:
            keep_r = min(len(r_ids), max(max_seq_len // 2, max_seq_len - min(len(p_ids), max_seq_len // 2)))
            r_ids = r_ids[:keep_r]
            p_ids = p_ids[-(max_seq_len - len(r_ids)) :]

        full = (p_ids + r_ids)[:max_seq_len]
        p_len = min(len(p_ids), max(len(full) - 1, 1))
        prefix_zeros = max(p_len - 1, 0)
        target_mask = [0.0] * prefix_zeros + [1.0] * max(len(full) - 1 - prefix_zeros, 0)
        input_rows.append(full)
        mask_rows.append(target_mask)

    max_l = max(len(r) for r in input_rows)
    ids_t = torch.full((len(input_rows), max_l), pad_id, dtype=torch.long, device=device)
    attn_t = torch.zeros((len(input_rows), max_l), dtype=torch.long, device=device)
    resp_mask_t = torch.zeros((len(input_rows), max(max_l - 1, 1)), dtype=torch.float32, device=device)

    for i, (row, rmask) in enumerate(zip(input_rows, mask_rows)):
        ids_t[i, : len(row)] = torch.tensor(row, dtype=torch.long, device=device)
        attn_t[i, : len(row)] = 1
        if rmask:
            resp_mask_t[i, : len(rmask)] = torch.tensor(rmask, dtype=torch.float32, device=device)

    return ids_t, attn_t, resp_mask_t


def sequence_logprobs_chunked(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    response_mask: torch.Tensor,
    chunk_size: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(summed_logprobs [B], mean_token_logprobs [B])` using memory-safe micro-chunks."""
    total_rows = input_ids.shape[0]
    step = total_rows if chunk_size <= 0 else chunk_size
    sum_list: list[torch.Tensor] = []
    mean_list: list[torch.Tensor] = []

    for start in range(0, total_rows, step):
        end = min(start + step, total_rows)
        logits = model(
            input_ids=input_ids[start:end],
            attention_mask=attention_mask[start:end],
            use_cache=False,
        ).logits
        shifted_logits = logits[:, :-1, :]
        shifted_targets = input_ids[start:end, 1:]
        rmask = response_mask[start:end]

        flat_nll = F.cross_entropy(
            shifted_logits.reshape(-1, shifted_logits.shape[-1]),
            shifted_targets.reshape(-1),
            reduction="none",
        )
        tok_logps = (-flat_nll.to(torch.float32)).view(end - start, -1)
        masked_sum = (tok_logps * rmask).sum(dim=-1)
        tok_counts = rmask.sum(dim=-1).clamp_min(1.0)
        sum_list.append(masked_sum)
        mean_list.append(masked_sum / tok_counts)

    return torch.cat(sum_list, dim=0), torch.cat(mean_list, dim=0)


def dpo_rpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    policy_chosen_mean_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
    sft_alpha: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Conservative DPO (cDPO) loss + RPO SFT NLL anchor preventing chosen-likelihood decay."""
    chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps)
    rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps)
    margins = chosen_rewards - rejected_rewards

    dpo_term = (
        -(1.0 - label_smoothing) * F.logsigmoid(margins)
        - label_smoothing * F.logsigmoid(-margins)
    ).mean()
    sft_nll = -policy_chosen_mean_logps.mean()
    total_loss = dpo_term + sft_alpha * sft_nll

    pref_acc = float((margins > 0.0).to(torch.float32).mean().item())
    return total_loss, {
        "dpo/loss": float(total_loss.detach().item()),
        "dpo/dpo_term": float(dpo_term.detach().item()),
        "dpo/sft_nll": float(sft_nll.detach().item()),
        "dpo/chosen_reward": float(chosen_rewards.detach().mean().item()),
        "dpo/rejected_reward": float(rejected_rewards.detach().mean().item()),
        "dpo/reward_margin": float(margins.detach().mean().item()),
        "dpo/pref_accuracy": pref_acc,
        "dpo/policy_chosen_logp": float(policy_chosen_logps.detach().mean().item()),
        "dpo/policy_rejected_logp": float(policy_rejected_logps.detach().mean().item()),
    }


@torch.no_grad()
def evaluate_val_preferences(
    policy_model: torch.nn.Module,
    ref_model: torch.nn.Module | None,
    use_lora_ref: bool,
    tokenizer: Any,
    val_pairs: list[PreferencePair],
    batch_size: int,
    max_seq_len: int,
    beta: float,
    chunk_size: int,
    device: str,
) -> dict[str, float]:
    """Evaluate held-out validation preference accuracy & implicit reward margin."""
    was_training = policy_model.training
    policy_model.eval()
    margins_all: list[torch.Tensor] = []

    for start in range(0, len(val_pairs), batch_size):
        batch = val_pairs[start : start + batch_size]
        c_ids, c_attn, c_mask = encode_preference_side(tokenizer, batch, True, max_seq_len, device)
        r_ids, r_attn, r_mask = encode_preference_side(tokenizer, batch, False, max_seq_len, device)

        if use_lora_ref:
            with policy_model.disable_adapter():
                ref_c, _ = sequence_logprobs_chunked(policy_model, c_ids, c_attn, c_mask, chunk_size)
                ref_r, _ = sequence_logprobs_chunked(policy_model, r_ids, r_attn, r_mask, chunk_size)
        else:
            assert ref_model is not None
            ref_c, _ = sequence_logprobs_chunked(ref_model, c_ids, c_attn, c_mask, chunk_size)
            ref_r, _ = sequence_logprobs_chunked(ref_model, r_ids, r_attn, r_mask, chunk_size)

        pol_c, _ = sequence_logprobs_chunked(policy_model, c_ids, c_attn, c_mask, chunk_size)
        pol_r, _ = sequence_logprobs_chunked(policy_model, r_ids, r_attn, r_mask, chunk_size)
        margins_all.append(beta * ((pol_c - ref_c) - (pol_r - ref_r)))

    cat_m = torch.cat(margins_all, dim=0)
    if was_training:
        policy_model.train()
    return {
        "val_pref/reward_margin": round(float(cat_m.mean().item()), 4),
        "val_pref/pref_accuracy": round(float((cat_m > 0.0).to(torch.float32).mean().item()), 4),
    }


def run_dpo(
    cfg: dict[str, Any],
    steps_override: int | None = None,
    output_dir_override: str | None = None,
    synthetic_tiny: bool = False,
    enable_swanlab: bool = False,
    swanlab_project: str = "RL-industrial-A100",
    run_name: str | None = None,
) -> Path:
    dpo_cfg = cfg["dpo"]
    model_cfg = cfg["model"]
    industrial = bool(cfg.get("industrial", {}).get("enabled", False))

    num_steps = int(steps_override or dpo_cfg["num_steps"])
    batch_size = int(dpo_cfg["batch_size"])
    grad_accum = int(dpo_cfg.get("grad_accum_steps", 1))
    micro_bs = max(batch_size // grad_accum, 1)
    effective_bs = micro_bs * grad_accum
    beta = float(dpo_cfg["beta"])
    label_smoothing = float(dpo_cfg.get("label_smoothing", 0.0))
    sft_alpha = float(dpo_cfg.get("sft_alpha", 0.0))
    max_seq_len = int(dpo_cfg["max_seq_len"])
    chunk_size = int(dpo_cfg.get("logprob_chunk_size", 4))
    eval_every = int(dpo_cfg.get("eval_every", 0))

    out_dir = Path(output_dir_override or cfg["output"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    base_model, tokenizer, device = load_model_and_tokenizer(model_cfg, synthetic_tiny=synthetic_tiny)
    policy_model, use_lora = maybe_apply_lora(base_model, cfg.get("lora"))

    if use_lora:
        ref_model = None
    else:
        ref_model = copy.deepcopy(policy_model).eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    trainable_params = [p for p in policy_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(dpo_cfg["learning_rate"]),
        weight_decay=float(dpo_cfg.get("weight_decay", 0.01)),
    )
    scheduler = build_cosine_warmup_scheduler(
        optimizer,
        total_steps=num_steps,
        warmup_ratio=float(dpo_cfg.get("warmup_ratio", 0.08)),
    )

    val_pairs: list[PreferencePair] = []
    test_problems = []
    if industrial:
        train_probs, test_problems = build_reasoning_splits(
            cfg["dataset"], cache_dir=model_cfg.get("cache_dir"), synthetic_tiny=synthetic_tiny
        )
        dataset, val_pairs = build_dpo_preference_splits(
            train_probs,
            val_count=int(cfg["dataset"].get("dpo_val_count", 200)),
            seed=int(cfg["dataset"].get("seed", 42)),
        )
    else:
        dataset = get_toy_preference_dataset()

    model_short = Path(str(model_cfg.get("model_name_or_path", "tiny"))).name
    exp_name = run_name or f"dpo-{model_short}"
    tracker = ExperimentTracker(
        project=swanlab_project,
        run_name=exp_name,
        config={"algo": "dpo", **cfg},
        output_dir=out_dir,
        enable_swanlab=enable_swanlab,
    )

    eval_cfg = cfg.get("evaluation", {})
    eval_bs = int(eval_cfg.get("eval_batch_size", 24))
    eval_max_new = int(eval_cfg.get("max_new_tokens", 320))
    eval_max_prompt = int(eval_cfg.get("max_prompt_len", 256))

    print(
        f"=== Running DPO ({num_steps} steps, eff_bs={effective_bs}, train_pairs={len(dataset)}, "
        f"lora={use_lora}, device={device}) ===",
        flush=True,
    )

    latest_samples: list[dict[str, Any]] = []
    if industrial and eval_every > 0 and test_problems:
        val_m0 = evaluate_val_preferences(
            policy_model, ref_model, use_lora, tokenizer, val_pairs, micro_bs * 2, max_seq_len, beta, chunk_size, device
        )
        cached_base = out_dir / "base_eval.json"
        if cached_base.is_file():
            import json as _json
            gen_e0 = _json.loads(cached_base.read_text(encoding="utf-8"))
        else:
            gen_e0 = evaluate_reasoning_suite(
                policy_model, tokenizer, test_problems, eval_bs, eval_max_prompt, eval_max_new
            )
        latest_samples = gen_e0.get("samples", [])
        step0_metrics = {**val_m0, **gen_e0["metrics"]}
        tracker.log_metrics(step0_metrics, step=0, is_eval=True)
        print(
            f"[DPO Eval @ Step 000 (Untrained Base)] strict_pass@1={gen_e0['metrics']['eval/overall_pass_at_1']:.2%} "
            f"(lenient={gen_e0['metrics'].get('eval/lenient_pass_at_1', 0.0):.2%}) | "
            f"val_pref_acc={val_m0['val_pref/pref_accuracy']:.2%}",
            flush=True,
        )

    cursor = 0
    for step in range(1, num_steps + 1):
        t_step = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        policy_model.train()
        optimizer.zero_grad(set_to_none=True)

        agg: dict[str, float] = {}
        total_toks = 0
        for _micro in range(grad_accum):
            batch = [dataset[(cursor + i) % len(dataset)] for i in range(micro_bs)]
            cursor = (cursor + micro_bs) % len(dataset)

            c_ids, c_attn, c_mask = encode_preference_side(tokenizer, batch, True, max_seq_len, device)
            r_ids, r_attn, r_mask = encode_preference_side(tokenizer, batch, False, max_seq_len, device)
            total_toks += int((c_attn.sum() + r_attn.sum()).item())

            with torch.no_grad():
                if use_lora:
                    with policy_model.disable_adapter():
                        ref_c_lp, _ = sequence_logprobs_chunked(policy_model, c_ids, c_attn, c_mask, chunk_size)
                        ref_r_lp, _ = sequence_logprobs_chunked(policy_model, r_ids, r_attn, r_mask, chunk_size)
                else:
                    assert ref_model is not None
                    ref_c_lp, _ = sequence_logprobs_chunked(ref_model, c_ids, c_attn, c_mask, chunk_size)
                    ref_r_lp, _ = sequence_logprobs_chunked(ref_model, r_ids, r_attn, r_mask, chunk_size)

            pol_c_lp, pol_c_mean = sequence_logprobs_chunked(policy_model, c_ids, c_attn, c_mask, chunk_size)
            pol_r_lp, _ = sequence_logprobs_chunked(policy_model, r_ids, r_attn, r_mask, chunk_size)

            loss, m_dict = dpo_rpo_loss(
                pol_c_lp,
                pol_r_lp,
                pol_c_mean,
                ref_c_lp,
                ref_r_lp,
                beta=beta,
                label_smoothing=label_smoothing,
                sft_alpha=sft_alpha,
            )
            (loss / grad_accum).backward()
            for k, v in m_dict.items():
                agg[k] = agg.get(k, 0.0) + (v / grad_accum)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
        optimizer.step()
        scheduler.step()

        dt = time.perf_counter() - t_step
        peak_mb, global_mb = current_gpu_mem_mb()
        agg["dpo/grad_norm"] = round(grad_norm, 4)
        agg["dpo/lr"] = scheduler.get_last_lr()[0]
        agg["perf/tok_per_s"] = round(total_toks / max(dt, 1e-6), 1)
        agg["perf/peak_vram_mb"] = peak_mb
        agg["perf/global_gpu_mb"] = global_mb
        tracker.log_metrics(agg, step=step, is_eval=False)

        if step == 1 or step % max(int(dpo_cfg.get("log_every", 1)), 1) == 0 or step == num_steps:
            print(
                f"[DPO Step {step:03d}/{num_steps}] "
                f"loss={agg['dpo/loss']:.4f} | margin={agg['dpo/reward_margin']:+.3f} | "
                f"pref_acc={agg['dpo/pref_accuracy']:.1%} | sft_nll={agg['dpo/sft_nll']:.3f} | "
                f"tok/s={agg['perf/tok_per_s']:.0f} | vram={peak_mb:.0f}MB",
                flush=True,
            )

        if industrial and eval_every > 0 and test_problems and (step % eval_every == 0 or step == num_steps):
            val_m = evaluate_val_preferences(
                policy_model, ref_model, use_lora, tokenizer, val_pairs, micro_bs * 2, max_seq_len, beta, chunk_size, device
            )
            gen_e = evaluate_reasoning_suite(
                policy_model, tokenizer, test_problems, eval_bs, eval_max_prompt, eval_max_new
            )
            ev_payload = {**val_m, **gen_e["metrics"]}
            tracker.log_metrics(ev_payload, step=step, is_eval=True)
            latest_samples = gen_e.get("samples", [])
            if latest_samples:
                s0 = latest_samples[0]
                tracker.log_text_sample(
                    "dpo/eval_sample", s0["prompt"], s0["completion"], 1.0 if s0.get("strict_correct") else 0.0, step
                )
            print(
                f"  >>> [DPO Eval @ Step {step:03d}] overall_pass@1={gen_e['metrics']['eval/overall_pass_at_1']:.2%} "
                f"(gsm8k={gen_e['metrics'].get('eval/gsm8k_pass_at_1', 0.0):.2%}, "
                f"cd={gen_e['metrics'].get('eval/countdown_pass_at_1', 0.0):.2%}, "
                f"alg={gen_e['metrics'].get('eval/algebra_pass_at_1', 0.0):.2%}) | "
                f"val_pref_acc={val_m['val_pref/pref_accuracy']:.2%}",
                flush=True,
            )

    if use_lora and bool(cfg.get("output", {}).get("save_checkpoints", False)):
        ckpt_dir = out_dir / "checkpoints" / "dpo_final"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        policy_model.save_pretrained(ckpt_dir)
        print(f"Saved DPO LoRA checkpoint to {ckpt_dir}", flush=True)

    out_file = tracker.save_and_close("dpo_metrics.json", extra={"final_eval_samples": latest_samples})
    print(f"Saved DPO metrics to {out_file}", flush=True)
    return out_file


def main() -> None:
    parser = argparse.ArgumentParser(description="DPO / RPO Preference Alignment Trainer.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--synthetic-tiny", action="store_true")
    parser.add_argument("--swanlab", action="store_true", help="Enable SwanLab logging.")
    parser.add_argument("--swanlab-project", type=str, default="RL-industrial-A100")
    parser.add_argument("--run-name", type=str, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    run_dpo(
        cfg,
        steps_override=args.steps,
        output_dir_override=args.output_dir,
        synthetic_tiny=args.synthetic_tiny,
        enable_swanlab=args.swanlab,
        swanlab_project=args.swanlab_project,
        run_name=args.run_name,
    )


if __name__ == "__main__":
    main()
