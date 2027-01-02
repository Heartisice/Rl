"""GRPO / DAPO Group Relative Policy Optimization (Tutorial & Industrial Multi-Domain A100 Scale).

Industrial Upgrades over Minimal GRPO:
1. `Qwen2.5-3B-Instruct` + 7-Module Full-Linear LoRA (`r=32, alpha=64`) with **Zero-Memory Reference
   Adapter Toggle** (`with policy_model.disable_adapter():`).
2. Large Group Rollouts (`B=8, G=8 -> 64` trajectories per step) with `</answer>` early-stopping.
3. **DAPO Asymmetric Clip-Higher (`[1 - clip_eps, 1 + clip_eps_high]`, e.g. `[0.80, 1.28]`)**,
   preserving low-probability reasoning exploration tokens against premature entropy collapse.
4. **Dynamic Zero-Variance Group Filtering (`filter_zero_std_groups`)** + **Global Active-Token
   Loss Normalization** (eliminating response-length bias across micro-batches).
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
import time
from typing import Any

import torch
import yaml

from src.common import (
    compute_completion_logprobs,
    get_toy_math_tasks,
    load_model_and_tokenizer,
    sample_rollouts,
    score_math_completions,
)
from src.datasets_industrial import build_reasoning_splits, score_reasoning_batch
from src.evaluator import evaluate_reasoning_suite
from src.fused_ops import HAS_TRITON, triton_grpo_asymmetric_loss_sum
from src.infra_rollout import sample_prefix_cached_rollouts, sample_tree_rollouts
from src.tracker import (
    ExperimentTracker,
    build_cosine_warmup_scheduler,
    current_gpu_mem_mb,
    maybe_apply_lora,
)


def compute_grpo_group_stats(
    rewards: torch.Tensor,
    group_size: int,
    norm_by_std: bool = True,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Return `(advantages [B*G], active_row_mask [B*G], mean_group_std, zero_adv_group_frac)`."""
    assert rewards.ndim == 1 and rewards.numel() % group_size == 0
    grouped = rewards.view(-1, group_size).to(torch.float32)
    mean = grouped.mean(dim=1, keepdim=True)
    std = grouped.std(dim=1, unbiased=False, keepdim=True)

    nonzero_groups = std > eps
    zero_frac = 1.0 - float(nonzero_groups.to(torch.float32).mean().item())
    mean_std = float(std.mean().item())

    centered = grouped - mean
    adv = (centered / (std + eps)) if norm_by_std else centered
    active_mask = nonzero_groups.expand_as(grouped).reshape(-1)
    return adv.reshape(-1), active_mask, mean_std, zero_frac


def grpo_asymmetric_token_loss_sum(
    cur_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    completion_mask: torch.Tensor,
    clip_eps_low: float = 0.20,
    clip_eps_high: float = 0.28,
    kl_beta: float = 0.02,
) -> tuple[torch.Tensor, float, float]:
    """Compute unnormalized token-summed GRPO/DAPO loss + `(kl_token_sum, clipped_token_sum)`."""
    adv_2d = advantages.unsqueeze(-1)
    ratio = torch.exp(cur_logprobs - old_logprobs)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps_low, 1.0 + clip_eps_high)
    pg_loss = -torch.minimum(ratio * adv_2d, clipped_ratio * adv_2d)

    is_clipped = ((adv_2d > 0.0) & (ratio > 1.0 + clip_eps_high)) | (
        (adv_2d < 0.0) & (ratio < 1.0 - clip_eps_low)
    )
    clipped_tok_sum = float((is_clipped.to(torch.float32) * completion_mask).sum().detach().item())

    log_diff = ref_logprobs - cur_logprobs
    kl_k3 = torch.exp(log_diff) - log_diff - 1.0

    loss_sum = ((pg_loss + kl_beta * kl_k3) * completion_mask).sum()
    kl_sum = float((kl_k3 * completion_mask).sum().detach().item())
    return loss_sum, kl_sum, clipped_tok_sum


def run_grpo(
    cfg: dict[str, Any],
    steps_override: int | None = None,
    output_dir_override: str | None = None,
    synthetic_tiny: bool = False,
    enable_swanlab: bool = False,
    swanlab_project: str = "RL-industrial-A100",
    run_name: str | None = None,
) -> Path:
    grpo_cfg = cfg["grpo"]
    model_cfg = cfg["model"]
    industrial = bool(cfg.get("industrial", {}).get("enabled", False))

    num_steps = int(steps_override or grpo_cfg["num_steps"])
    batch_size = int(grpo_cfg["batch_size"])
    group_size = int(grpo_cfg["group_size"])
    ppo_epochs = int(grpo_cfg["ppo_epochs"])
    micro_bs = int(grpo_cfg.get("micro_batch_size", batch_size * group_size))
    clip_eps_low = float(grpo_cfg["clip_eps"])
    clip_eps_high = float(grpo_cfg.get("clip_eps_high", clip_eps_low))
    kl_beta = float(grpo_cfg["kl_beta"])
    filter_zero_std = bool(grpo_cfg.get("filter_zero_std_groups", industrial))
    norm_by_std = bool(grpo_cfg.get("norm_adv_by_std", True))
    reward_mode = str(grpo_cfg.get("reward_mode", "standard"))
    loss_norm_mode = str(grpo_cfg.get("loss_norm_mode", "token_mean"))
    stop_on_loop = bool(grpo_cfg.get("stop_on_loop", False))
    rollout_mode = str(grpo_cfg.get("rollout_mode", "standard"))
    logprob_mode = str(grpo_cfg.get("logprob_mode", "chunked_ce"))
    use_triton_loss = bool(grpo_cfg.get("use_triton_loss", False))
    lora_relay_mode = str(grpo_cfg.get("lora_relay_mode", "merge"))
    init_lora_path = grpo_cfg.get("init_lora_path")
    assert loss_norm_mode in {"token_mean", "dr_grpo_fixed"}, f"Unknown loss_norm_mode: {loss_norm_mode}"
    assert rollout_mode in {"standard", "prefix_kv", "entropy_tree"}, f"Unknown rollout_mode: {rollout_mode}"
    chunk_size = int(grpo_cfg.get("logprob_chunk_size", 4))
    eval_every = int(grpo_cfg.get("eval_every", 0))

    out_dir = Path(output_dir_override or cfg["output"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    base_model, tokenizer, device = load_model_and_tokenizer(model_cfg, synthetic_tiny=synthetic_tiny)
    policy_model, use_lora = maybe_apply_lora(
        base_model,
        cfg.get("lora"),
        init_adapter_path=init_lora_path,
        relay_mode=lora_relay_mode,
    )
    has_dual_ref = bool(getattr(policy_model, "_has_dual_ref_adapter", False))

    if use_lora:
        ref_model = None
    else:
        ref_model = copy.deepcopy(policy_model).eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    trainable_params = [p for p in policy_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(grpo_cfg["learning_rate"]),
        weight_decay=float(grpo_cfg.get("weight_decay", 0.01)),
    )
    scheduler = build_cosine_warmup_scheduler(
        optimizer,
        total_steps=num_steps,
        warmup_ratio=float(grpo_cfg.get("warmup_ratio", 0.08)),
    )

    train_problems = []
    test_problems = []
    if industrial:
        train_problems, test_problems = build_reasoning_splits(
            cfg["dataset"], cache_dir=model_cfg.get("cache_dir"), synthetic_tiny=synthetic_tiny
        )

    model_short = Path(str(model_cfg.get("model_name_or_path", "tiny"))).name
    exp_name = run_name or f"grpo-{model_short}"
    tracker = ExperimentTracker(
        project=swanlab_project,
        run_name=exp_name,
        config={"algo": "grpo", **cfg},
        output_dir=out_dir,
        enable_swanlab=enable_swanlab,
    )

    eval_cfg = cfg.get("evaluation", {})
    eval_bs = int(eval_cfg.get("eval_batch_size", 24))
    eval_max_new = int(eval_cfg.get("max_new_tokens", 320))
    eval_max_prompt = int(eval_cfg.get("max_prompt_len", 256))

    print(
        f"=== Running GRPO ({num_steps} steps, B={batch_size}, G={group_size}, "
        f"clip=[{1.0 - clip_eps_low:.2f}, {1.0 + clip_eps_high:.2f}], norm={loss_norm_mode}, "
        f"reward={reward_mode}, rollout={rollout_mode}, logprob={logprob_mode}, "
        f"loop_stop={stop_on_loop}, warmstart={bool(init_lora_path)} ({lora_relay_mode}), device={device}) ===",
        flush=True,
    )

    resume_ckpt = out_dir / "grpo_resume.pt"
    start_step = 1
    prob_cursor = 0
    latest_samples: list[dict[str, Any]] = []

    if resume_ckpt.is_file():
        ckpt = torch.load(resume_ckpt, map_location="cpu", weights_only=False)
        saved_trainable = ckpt["trainable_state"]
        for name, param in policy_model.named_parameters():
            if param.requires_grad and name in saved_trainable:
                param.data.copy_(saved_trainable[name].to(device=param.device, dtype=param.dtype))
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        tracker.history = list(ckpt.get("train_history", []))
        tracker.eval_history = list(ckpt.get("eval_history", []))
        latest_samples = list(ckpt.get("latest_samples", []))
        start_step = int(ckpt["step"]) + 1
        prob_cursor = int(ckpt["prob_cursor"])
        print(
            f"[GRPO Resume] Restored checkpoint from Step {ckpt['step']}/{num_steps} -> continuing from Step {start_step}",
            flush=True,
        )
    elif industrial and eval_every > 0 and test_problems:
        cached_base = out_dir / "base_eval.json"
        if init_lora_path is not None:
            import json as _json
            e0 = evaluate_reasoning_suite(
                policy_model, tokenizer, test_problems, eval_bs, eval_max_prompt, eval_max_new
            )
            (out_dir / "coldstart_eval.json").write_text(
                _json.dumps(e0, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            step0_tag = "Stage-1 Cold-Start Init"
        elif cached_base.is_file():
            import json as _json
            e0 = _json.loads(cached_base.read_text(encoding="utf-8"))
            step0_tag = "Untrained Base"
        else:
            e0 = evaluate_reasoning_suite(
                policy_model, tokenizer, test_problems, eval_bs, eval_max_prompt, eval_max_new
            )
            step0_tag = "Untrained Base"
        latest_samples = e0.get("samples", [])
        tracker.log_metrics(e0["metrics"], step=0, is_eval=True)
        print(
            f"[GRPO Eval @ Step 000 ({step0_tag})] strict_pass@1={e0['metrics']['eval/overall_pass_at_1']:.2%} "
            f"(lenient={e0['metrics'].get('eval/lenient_pass_at_1', 0.0):.2%}, "
            f"format={e0['metrics'].get('eval/format_compliance', 0.0):.2%})",
            flush=True,
        )

    for step in range(start_step, num_steps + 1):
        t_step = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        if industrial:
            cur_probs = [train_problems[(prob_cursor + i) % len(train_problems)] for i in range(batch_size)]
            prob_cursor = (prob_cursor + batch_size) % len(train_problems)
            prompts = [p.prompt for p in cur_probs]
        else:
            toy_tasks = get_toy_math_tasks(batch_size=batch_size, step_idx=step - 1)
            prompts = [t.prompt for t in toy_tasks]

        if rollout_mode == "entropy_tree" and group_size >= 2:
            rollout = sample_tree_rollouts(
                policy_model,
                tokenizer,
                prompts,
                max_prompt_len=int(grpo_cfg["max_prompt_len"]),
                max_new_tokens=int(grpo_cfg["max_new_tokens"]),
                temperature=float(grpo_cfg["temperature"]),
                group_size=group_size,
                stop_on_answer_tag=True,
                stop_on_loop=stop_on_loop,
            )
        elif rollout_mode == "prefix_kv":
            rollout = sample_prefix_cached_rollouts(
                policy_model,
                tokenizer,
                prompts,
                max_prompt_len=int(grpo_cfg["max_prompt_len"]),
                max_new_tokens=int(grpo_cfg["max_new_tokens"]),
                temperature=float(grpo_cfg["temperature"]),
                group_size=group_size,
                stop_on_answer_tag=True,
                stop_on_loop=stop_on_loop,
            )
        else:
            rollout = sample_rollouts(
                policy_model,
                tokenizer,
                prompts,
                max_prompt_len=int(grpo_cfg["max_prompt_len"]),
                max_new_tokens=int(grpo_cfg["max_new_tokens"]),
                temperature=float(grpo_cfg["temperature"]),
                group_size=group_size,
                gen_batch_size=int(grpo_cfg.get("gen_batch_size", 32)),
                stop_on_answer_tag=True,
                stop_on_loop=stop_on_loop,
            )

        if industrial:
            ver = score_reasoning_batch(
                cur_probs, rollout.completions, group_size=group_size, reward_mode=reward_mode
            )
            rewards = ver.rewards.to(device)
            acc_mean = float(ver.accuracies.mean().item())
            fmt_mean = float(ver.format_valid.mean().item())
            gen_cot_mean = float(ver.genuine_cot.mean().item()) if ver.genuine_cot is not None else fmt_mean
        else:
            rewards = score_math_completions(toy_tasks, rollout.completions, group_size=group_size).to(device)
            acc_mean = float((rewards >= 1.0).to(torch.float32).mean().item())
            fmt_mean = float((rewards >= 0.1).to(torch.float32).mean().item())
            gen_cot_mean = fmt_mean

        advantages, active_mask, mean_std, zero_frac = compute_grpo_group_stats(
            rewards, group_size=group_size, norm_by_std=norm_by_std
        )

        train_ids = rollout.input_ids
        train_attn = rollout.attention_mask
        train_cmask = rollout.completion_mask
        train_adv = advantages
        if filter_zero_std and bool(active_mask.any().item()):
            train_ids = train_ids[active_mask]
            train_attn = train_attn[active_mask]
            train_cmask = train_cmask[active_mask]
            train_adv = train_adv[active_mask]

        policy_model.eval()
        with torch.no_grad():
            old_logprobs = compute_completion_logprobs(
                policy_model,
                train_ids,
                train_attn,
                rollout.prompt_len,
                chunk_size=chunk_size,
                logprob_mode=logprob_mode,
            )
            if use_lora and has_dual_ref:
                policy_model.set_adapter("ref_stage1")
                ref_logprobs = compute_completion_logprobs(
                    policy_model,
                    train_ids,
                    train_attn,
                    rollout.prompt_len,
                    chunk_size=chunk_size,
                    logprob_mode=logprob_mode,
                )
                policy_model.set_adapter("default")
                for p in trainable_params:
                    p.requires_grad_(True)
            elif use_lora:
                with policy_model.disable_adapter():
                    ref_logprobs = compute_completion_logprobs(
                        policy_model,
                        train_ids,
                        train_attn,
                        rollout.prompt_len,
                        chunk_size=chunk_size,
                        logprob_mode=logprob_mode,
                    )
            else:
                assert ref_model is not None
                ref_logprobs = compute_completion_logprobs(
                    ref_model,
                    train_ids,
                    train_attn,
                    rollout.prompt_len,
                    chunk_size=chunk_size,
                    logprob_mode=logprob_mode,
                )

        policy_model.train()
        active_rows = train_ids.shape[0]
        actual_active_tokens = train_cmask.sum().clamp_min(1.0)
        if loss_norm_mode == "dr_grpo_fixed":
            global_token_denom = torch.tensor(
                float(max(active_rows, 1) * int(grpo_cfg["max_new_tokens"])),
                device=device,
                dtype=torch.float32,
            )
        else:
            global_token_denom = actual_active_tokens
        loss_val = 0.0
        kl_val = 0.0
        clip_frac_val = 0.0
        grad_norm = 0.0

        for _ep in range(ppo_epochs):
            optimizer.zero_grad(set_to_none=True)
            ep_loss = 0.0
            ep_kl_sum = 0.0
            ep_clip_sum = 0.0

            for start in range(0, active_rows, micro_bs):
                end = min(start + micro_bs, active_rows)
                cur_lp = compute_completion_logprobs(
                    policy_model,
                    train_ids[start:end],
                    train_attn[start:end],
                    rollout.prompt_len,
                    chunk_size=chunk_size,
                    logprob_mode=logprob_mode,
                )
                loss_fn = (
                    triton_grpo_asymmetric_loss_sum
                    if (use_triton_loss and HAS_TRITON and cur_lp.is_cuda)
                    else grpo_asymmetric_token_loss_sum
                )
                l_sum, kl_sum, c_sum = loss_fn(
                    cur_logprobs=cur_lp,
                    old_logprobs=old_logprobs[start:end],
                    ref_logprobs=ref_logprobs[start:end],
                    advantages=train_adv[start:end],
                    completion_mask=train_cmask[start:end],
                    clip_eps_low=clip_eps_low,
                    clip_eps_high=clip_eps_high,
                    kl_beta=kl_beta,
                )
                micro_loss = l_sum / global_token_denom
                micro_loss.backward()
                ep_loss += float(micro_loss.detach().item())
                ep_kl_sum += kl_sum
                ep_clip_sum += c_sum

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
            optimizer.step()
            loss_val = ep_loss
            kl_val = ep_kl_sum / float(actual_active_tokens.item())
            clip_frac_val = ep_clip_sum / float(actual_active_tokens.item())

        scheduler.step()
        dt = time.perf_counter() - t_step
        peak_mb, global_mb = current_gpu_mem_mb()
        total_rollout_seqs = max(batch_size * group_size, 1)

        rec = {
            "grpo/reward_mean": round(float(rewards.mean().item()), 4),
            "grpo/accuracy": round(acc_mean, 4),
            "grpo/format_valid": round(fmt_mean, 4),
            "grpo/genuine_cot_rate": round(gen_cot_mean, 4),
            "grpo/loss": round(loss_val, 5),
            "grpo/kl": round(kl_val, 4),
            "grpo/clip_frac": round(clip_frac_val, 4),
            "grpo/reward_std_in_group": round(mean_std, 4),
            "grpo/zero_adv_group_frac": round(zero_frac, 4),
            "grpo/response_len": round(rollout.num_generated_tokens / total_rollout_seqs, 2),
            "grpo/loop_trunc_frac": round(rollout.loop_truncated_count / total_rollout_seqs, 4),
            "grpo/kv_tokens_reused": rollout.kv_tokens_reused,
            "grpo/fork_entropy": rollout.mean_fork_entropy,
            "grpo/grad_norm": round(grad_norm, 4),
            "grpo/lr": scheduler.get_last_lr()[0],
            "perf/tok_per_s": round(rollout.num_generated_tokens / max(dt, 1e-6), 1),
            "perf/rollout_tok_per_s": round(rollout.num_generated_tokens / max(rollout.rollout_latency_s, 1e-6), 1),
            "perf/rollout_latency_s": rollout.rollout_latency_s,
            "perf/step_latency_s": round(dt, 3),
            "perf/peak_vram_mb": peak_mb,
            "perf/global_gpu_mb": global_mb,
        }
        tracker.log_metrics(rec, step=step, is_eval=False)

        if step % max(int(grpo_cfg.get("sample_log_every", 10)), 1) == 0 or step == num_steps:
            best_i = int(rewards.argmax().item())
            tracker.log_text_sample(
                "grpo/train_best_sample",
                prompts[best_i // group_size],
                rollout.completions[best_i],
                float(rewards[best_i].item()),
                step=step,
            )

        if step == 1 or step % max(int(grpo_cfg.get("log_every", 1)), 1) == 0 or step == num_steps:
            print(
                f"[GRPO Step {step:03d}/{num_steps}] "
                f"reward={rec['grpo/reward_mean']:.3f} | acc={acc_mean:.1%} | "
                f"loss={loss_val:.4f} | kl={kl_val:.3f} | clip={clip_frac_val:.1%} | "
                f"zero_grp={zero_frac:.0%} | len={rec['grpo/response_len']:.1f} | "
                f"tok/s={rec['perf/tok_per_s']:.0f} | vram={peak_mb:.0f}MB",
                flush=True,
            )

        if industrial and eval_every > 0 and test_problems and (step % eval_every == 0 or step == num_steps):
            ev = evaluate_reasoning_suite(
                policy_model, tokenizer, test_problems, eval_bs, eval_max_prompt, eval_max_new
            )
            tracker.log_metrics(ev["metrics"], step=step, is_eval=True)
            latest_samples = ev.get("samples", [])
            if latest_samples:
                s0 = latest_samples[0]
                tracker.log_text_sample(
                    "grpo/eval_sample", s0["prompt"], s0["completion"], 1.0 if s0.get("strict_correct") else 0.0, step
                )
            print(
                f"  >>> [GRPO Eval @ Step {step:03d}] overall_pass@1={ev['metrics']['eval/overall_pass_at_1']:.2%} "
                f"(gsm8k={ev['metrics'].get('eval/gsm8k_pass_at_1', 0.0):.2%}, "
                f"cd={ev['metrics'].get('eval/countdown_pass_at_1', 0.0):.2%}, "
                f"alg={ev['metrics'].get('eval/algebra_pass_at_1', 0.0):.2%})",
                flush=True,
            )
            if step < num_steps:
                torch.save(
                    {
                        "step": step,
                        "prob_cursor": prob_cursor,
                        "trainable_state": {
                            n: p.detach().cpu() for n, p in policy_model.named_parameters() if p.requires_grad
                        },
                        "optimizer_state": optimizer.state_dict(),
                        "scheduler_state": scheduler.state_dict(),
                        "train_history": tracker.history,
                        "eval_history": tracker.eval_history,
                        "latest_samples": latest_samples,
                    },
                    resume_ckpt,
                )

    if resume_ckpt.is_file():
        resume_ckpt.unlink()

    if use_lora and bool(cfg.get("output", {}).get("save_checkpoints", False)):
        ckpt_dir = out_dir / "checkpoints" / "grpo_final"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        if has_dual_ref:
            policy_model.save_pretrained(ckpt_dir, selected_adapters=["default"])
        else:
            policy_model.save_pretrained(ckpt_dir)
        print(f"Saved GRPO LoRA checkpoint to {ckpt_dir}", flush=True)

    out_file = tracker.save_and_close("grpo_metrics.json", extra={"final_eval_samples": latest_samples})
    print(f"Saved GRPO metrics to {out_file}", flush=True)
    return out_file


def main() -> None:
    parser = argparse.ArgumentParser(description="GRPO / DAPO Reasoning Post-Training.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--synthetic-tiny", action="store_true")
    parser.add_argument("--swanlab", action="store_true")
    parser.add_argument("--swanlab-project", type=str, default="RL-industrial-A100")
    parser.add_argument("--run-name", type=str, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    run_grpo(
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
