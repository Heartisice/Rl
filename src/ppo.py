"""RLHF-PPO with Critic Pre-Warmup, Clipped Value Loss, Adaptive KL & GAE (Tutorial & A100 Scale).

Industrial Stabilization Upgrades over Naive PPO:
1. **7-Module LoRA Actor + 2-Layer MLP Critic Head (`Linear -> SiLU -> Linear`)** with decoupled
   learning rates (`actor_lr` vs higher `critic_lr`) and zero-extra-VRAM Reference toggling
   (`with ac_model.actor.disable_adapter():`).
2. **Critic Pre-Warmup (`critic_warmup_steps`)**: Trains ONLY the Critic value head on real online
   rollouts for the first `N` steps before unlocking Actor updates, preventing an uncalibrated
   zero-initialized Critic from destabilizing the pretrained policy!
3. **PPO Clipped Value Loss + Adaptive KL Controller**: Clips Critic updates around `old_values`
   and dynamically adapts `kl_ctl` toward `target_kl` across micro-batched `ppo_epochs`.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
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
from src.tracker import (
    ExperimentTracker,
    build_cosine_warmup_scheduler,
    current_gpu_mem_mb,
    maybe_apply_lora,
)


class ActorCriticCausalLM(nn.Module):
    """Wraps a CausalLM (or PEFT LoRA CausalLM) with a 2-layer MLP Critic value head `V_phi(h_t)`."""

    def __init__(self, actor: nn.Module) -> None:
        super().__init__()
        self.actor = actor
        hidden_size = int(actor.config.hidden_size)
        mid_size = max(hidden_size // 4, 32)
        device = next(actor.parameters()).device

        # Keep Critic head in float32 for accurate value regression without bf16 quantization plateaus
        self.value_head = nn.Sequential(
            nn.Linear(hidden_size, mid_size),
            nn.SiLU(),
            nn.Linear(mid_size, 1, bias=False),
        ).to(device=device, dtype=torch.float32)
        nn.init.zeros_(self.value_head[-1].weight)

    def _unwrap_backbone(self) -> tuple[nn.Module, nn.Linear]:
        unwrapped = self.actor.get_base_model() if hasattr(self.actor, "get_base_model") else self.actor
        lm_head = unwrapped.get_output_embeddings()
        prefix = getattr(unwrapped, "base_model_prefix", "model")
        backbone = getattr(unwrapped, prefix)
        return backbone, lm_head

    def forward_logprobs_and_values_chunked(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        prompt_len: int,
        chunk_size: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(token_logprobs [B, C], state_values [B, C])` in memory-bounded micro-chunks."""
        total_rows, total_len = input_ids.shape
        comp_len = total_len - prompt_len
        step = total_rows if chunk_size <= 0 else chunk_size

        backbone, lm_head = self._unwrap_backbone()
        lp_chunks: list[torch.Tensor] = []
        val_chunks: list[torch.Tensor] = []

        for start in range(0, total_rows, step):
            end = min(start + step, total_rows)
            b_out = backbone(
                input_ids=input_ids[start:end],
                attention_mask=attention_mask[start:end],
                use_cache=False,
            )
            comp_hidden = b_out.last_hidden_state[:, prompt_len - 1 : total_len - 1, :]
            comp_logits = lm_head(comp_hidden)
            targets = input_ids[start:end, prompt_len:total_len]

            flat_nll = F.cross_entropy(
                comp_logits.reshape(-1, comp_logits.shape[-1]),
                targets.reshape(-1),
                reduction="none",
            )
            lp_chunks.append((-flat_nll.to(torch.float32)).view(end - start, comp_len))
            val_chunks.append(self.value_head(comp_hidden.to(torch.float32)).squeeze(-1))

        return torch.cat(lp_chunks, dim=0), torch.cat(val_chunks, dim=0)


def build_token_rewards_and_gae(
    old_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    old_values: torch.Tensor,
    task_rewards: torch.Tensor,
    completion_mask: torch.Tensor,
    kl_ctl: float = 0.05,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Build per-token KL-shaped rewards `r_t` and compute backward GAE `(advantages, returns, mean_kl)`."""
    batch_size, comp_len = old_logprobs.shape
    kl_per_token = old_logprobs - ref_logprobs
    token_rewards = -kl_ctl * kl_per_token * completion_mask

    lengths = completion_mask.sum(dim=1).to(torch.long).clamp_min(1)
    for b in range(batch_size):
        last_t = int(lengths[b].item()) - 1
        token_rewards[b, last_t] += task_rewards[b]

    advantages = torch.zeros_like(token_rewards)
    gae_running = torch.zeros((batch_size,), device=old_logprobs.device, dtype=torch.float32)
    masked_values = old_values * completion_mask

    for t in reversed(range(comp_len)):
        next_val = masked_values[:, t + 1] if (t + 1) < comp_len else torch.zeros_like(gae_running)
        mask_t = completion_mask[:, t]
        delta = (token_rewards[:, t] + gamma * next_val - masked_values[:, t]) * mask_t
        gae_running = (delta + gamma * gae_lambda * gae_running) * mask_t
        advantages[:, t] = gae_running

    returns = (advantages + masked_values) * completion_mask
    valid_count = completion_mask.sum().clamp_min(1.0)
    adv_mean = (advantages * completion_mask).sum() / valid_count
    adv_var = (((advantages - adv_mean) * completion_mask) ** 2).sum() / valid_count
    advantages = (advantages - adv_mean) / (torch.sqrt(adv_var) + 1e-8) * completion_mask

    mean_kl = float(((kl_per_token * completion_mask).sum() / valid_count).item())
    return advantages, returns, mean_kl


def run_ppo(
    cfg: dict[str, Any],
    steps_override: int | None = None,
    output_dir_override: str | None = None,
    synthetic_tiny: bool = False,
    enable_swanlab: bool = False,
    swanlab_project: str = "RL-industrial-A100",
    run_name: str | None = None,
) -> Path:
    ppo_cfg = cfg["ppo"]
    model_cfg = cfg["model"]
    industrial = bool(cfg.get("industrial", {}).get("enabled", False))

    num_steps = int(steps_override or ppo_cfg["num_steps"])
    batch_size = int(ppo_cfg["batch_size"])
    micro_bs = int(ppo_cfg.get("micro_batch_size", batch_size))
    ppo_epochs = int(ppo_cfg["ppo_epochs"])
    clip_eps = float(ppo_cfg["clip_eps"])
    vf_clip = float(ppo_cfg.get("vf_clip", 0.5))
    vf_coef = float(ppo_cfg["vf_coef"])
    kl_ctl = float(ppo_cfg["kl_ctl"])
    target_kl = float(ppo_cfg.get("target_kl", 0.15))
    adaptive_kl = bool(ppo_cfg.get("adaptive_kl", industrial))
    critic_warmup = int(ppo_cfg.get("critic_warmup_steps", 0))
    chunk_size = int(ppo_cfg.get("logprob_chunk_size", 4))
    eval_every = int(ppo_cfg.get("eval_every", 0))

    out_dir = Path(output_dir_override or cfg["output"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    base_actor, tokenizer, device = load_model_and_tokenizer(model_cfg, synthetic_tiny=synthetic_tiny)
    actor_model, use_lora = maybe_apply_lora(base_actor, cfg.get("lora"))

    if use_lora:
        ref_model = None
    else:
        ref_model = copy.deepcopy(actor_model).eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    ac_model = ActorCriticCausalLM(actor_model)
    actor_params = [p for p in ac_model.actor.parameters() if p.requires_grad]
    critic_params = [p for p in ac_model.value_head.parameters() if p.requires_grad]

    actor_lr = float(ppo_cfg["learning_rate"])
    critic_lr = float(ppo_cfg.get("critic_learning_rate", actor_lr * 5.0))
    optimizer = torch.optim.AdamW(
        [
            {"params": actor_params, "lr": actor_lr},
            {"params": critic_params, "lr": critic_lr},
        ],
        weight_decay=float(ppo_cfg.get("weight_decay", 0.01)),
    )
    scheduler = build_cosine_warmup_scheduler(
        optimizer,
        total_steps=num_steps,
        warmup_ratio=float(ppo_cfg.get("warmup_ratio", 0.08)),
    )

    train_problems = []
    test_problems = []
    if industrial:
        train_problems, test_problems = build_reasoning_splits(
            cfg["dataset"], cache_dir=model_cfg.get("cache_dir"), synthetic_tiny=synthetic_tiny
        )

    model_short = Path(str(model_cfg.get("model_name_or_path", "tiny"))).name
    exp_name = run_name or f"ppo-{model_short}"
    tracker = ExperimentTracker(
        project=swanlab_project,
        run_name=exp_name,
        config={"algo": "ppo", **cfg},
        output_dir=out_dir,
        enable_swanlab=enable_swanlab,
    )

    eval_cfg = cfg.get("evaluation", {})
    eval_bs = int(eval_cfg.get("eval_batch_size", 24))
    eval_max_new = int(eval_cfg.get("max_new_tokens", 320))
    eval_max_prompt = int(eval_cfg.get("max_prompt_len", 256))

    print(
        f"=== Running PPO ({num_steps} steps, B={batch_size}, ppo_epochs={ppo_epochs}, "
        f"critic_warmup={critic_warmup}, lora={use_lora}, device={device}) ===",
        flush=True,
    )

    latest_samples: list[dict[str, Any]] = []
    if industrial and eval_every > 0 and test_problems:
        cached_base = out_dir / "base_eval.json"
        if cached_base.is_file():
            import json as _json
            e0 = _json.loads(cached_base.read_text(encoding="utf-8"))
        else:
            e0 = evaluate_reasoning_suite(
                ac_model.actor, tokenizer, test_problems, eval_bs, eval_max_prompt, eval_max_new
            )
        latest_samples = e0.get("samples", [])
        tracker.log_metrics(e0["metrics"], step=0, is_eval=True)
        print(
            f"[PPO Eval @ Step 000 (Untrained Base)] strict_pass@1={e0['metrics']['eval/overall_pass_at_1']:.2%} "
            f"(lenient={e0['metrics'].get('eval/lenient_pass_at_1', 0.0):.2%})",
            flush=True,
        )

    prob_cursor = 0
    for step in range(1, num_steps + 1):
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

        rollout = sample_rollouts(
            ac_model.actor,
            tokenizer,
            prompts,
            max_prompt_len=int(ppo_cfg["max_prompt_len"]),
            max_new_tokens=int(ppo_cfg["max_new_tokens"]),
            temperature=float(ppo_cfg["temperature"]),
            group_size=1,
            gen_batch_size=int(ppo_cfg.get("gen_batch_size", 32)),
            stop_on_answer_tag=True,
        )

        if industrial:
            ver = score_reasoning_batch(cur_probs, rollout.completions, group_size=1)
            task_rewards = ver.rewards.to(device)
            acc_mean = float(ver.accuracies.mean().item())
            fmt_mean = float(ver.format_valid.mean().item())
        else:
            task_rewards = score_math_completions(toy_tasks, rollout.completions, group_size=1).to(device)
            acc_mean = float((task_rewards >= 1.0).to(torch.float32).mean().item())
            fmt_mean = float((task_rewards >= 0.1).to(torch.float32).mean().item())

        ac_model.eval()
        with torch.no_grad():
            old_logprobs, old_values = ac_model.forward_logprobs_and_values_chunked(
                rollout.input_ids, rollout.attention_mask, rollout.prompt_len, chunk_size=chunk_size
            )
            if use_lora:
                with ac_model.actor.disable_adapter():
                    ref_logprobs = compute_completion_logprobs(
                        ac_model.actor,
                        rollout.input_ids,
                        rollout.attention_mask,
                        rollout.prompt_len,
                        chunk_size=chunk_size,
                    )
            else:
                assert ref_model is not None
                ref_logprobs = compute_completion_logprobs(
                    ref_model,
                    rollout.input_ids,
                    rollout.attention_mask,
                    rollout.prompt_len,
                    chunk_size=chunk_size,
                )

            advantages, returns, mean_kl = build_token_rewards_and_gae(
                old_logprobs=old_logprobs,
                ref_logprobs=ref_logprobs,
                old_values=old_values,
                task_rewards=task_rewards,
                completion_mask=rollout.completion_mask,
                kl_ctl=kl_ctl,
                gamma=float(ppo_cfg["gamma"]),
                gae_lambda=float(ppo_cfg["gae_lambda"]),
            )

        in_critic_warmup = step <= critic_warmup
        ac_model.train()
        total_valid_tokens = rollout.completion_mask.sum().clamp_min(1.0)
        pg_loss_val = 0.0
        vf_loss_val = 0.0
        clip_frac_val = 0.0
        grad_norm = 0.0

        for _ep in range(ppo_epochs):
            optimizer.zero_grad(set_to_none=True)
            ep_pg = 0.0
            ep_vf = 0.0
            ep_clip_tokens = 0.0

            for start in range(0, batch_size, micro_bs):
                end = min(start + micro_bs, batch_size)
                m_mask = rollout.completion_mask[start:end]
                cur_lp, cur_v = ac_model.forward_logprobs_and_values_chunked(
                    rollout.input_ids[start:end],
                    rollout.attention_mask[start:end],
                    rollout.prompt_len,
                    chunk_size=chunk_size,
                )

                # Clipped Critic Value Loss
                v_old_m = old_values[start:end]
                ret_m = returns[start:end]
                v_clipped = v_old_m + torch.clamp(cur_v - v_old_m, -vf_clip, vf_clip)
                vf_losses = 0.5 * torch.maximum((cur_v - ret_m) ** 2, (v_clipped - ret_m) ** 2)
                vf_loss_m = (vf_losses * m_mask).sum() / total_valid_tokens

                if in_critic_warmup:
                    pg_loss_m = torch.zeros_like(vf_loss_m)
                else:
                    ratio = torch.exp(cur_lp - old_logprobs[start:end])
                    adv_m = advantages[start:end]
                    surr1 = ratio * adv_m
                    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_m
                    pg_loss_m = (-torch.minimum(surr1, surr2) * m_mask).sum() / total_valid_tokens
                    clipped_flag = ((ratio < 1.0 - clip_eps) | (ratio > 1.0 + clip_eps)).to(torch.float32)
                    ep_clip_tokens += float((clipped_flag * m_mask).sum().item())

                loss_m = pg_loss_m + vf_coef * vf_loss_m
                loss_m.backward()
                ep_pg += float(pg_loss_m.detach().item())
                ep_vf += float(vf_loss_m.detach().item())

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(ac_model.parameters(), 1.0).item()
            )
            optimizer.step()
            pg_loss_val = ep_pg
            vf_loss_val = ep_vf
            clip_frac_val = ep_clip_tokens / float(total_valid_tokens.item())

        scheduler.step()
        if adaptive_kl and not in_critic_warmup:
            if mean_kl > target_kl * 1.5:
                kl_ctl = min(kl_ctl * 1.25, 0.5)
            elif mean_kl < target_kl / 1.5:
                kl_ctl = max(kl_ctl / 1.25, 0.005)

        dt = time.perf_counter() - t_step
        peak_mb, global_mb = current_gpu_mem_mb()
        rec = {
            "ppo/reward_mean": round(float(task_rewards.mean().item()), 4),
            "ppo/accuracy": round(acc_mean, 4),
            "ppo/format_valid": round(fmt_mean, 4),
            "ppo/pg_loss": round(pg_loss_val, 5),
            "ppo/vf_loss": round(vf_loss_val, 5),
            "ppo/value_mean": round(float((old_values * rollout.completion_mask).sum().item() / total_valid_tokens.item()), 4),
            "ppo/kl": round(mean_kl, 4),
            "ppo/kl_ctl": round(kl_ctl, 4),
            "ppo/clip_frac": round(clip_frac_val, 4),
            "ppo/response_len": round(rollout.num_generated_tokens / batch_size, 2),
            "ppo/grad_norm": round(grad_norm, 4),
            "ppo/lr": scheduler.get_last_lr()[0],
            "perf/tok_per_s": round(rollout.num_generated_tokens / max(dt, 1e-6), 1),
            "perf/peak_vram_mb": peak_mb,
            "perf/global_gpu_mb": global_mb,
        }
        tracker.log_metrics(rec, step=step, is_eval=False)

        if step == 1 or step % max(int(ppo_cfg.get("log_every", 1)), 1) == 0 or step == num_steps:
            phase_tag = "WARMUP-CRITIC" if in_critic_warmup else "ACTOR-CRITIC"
            print(
                f"[PPO Step {step:03d}/{num_steps} ({phase_tag})] "
                f"reward={rec['ppo/reward_mean']:.3f} | acc={acc_mean:.1%} | "
                f"pg={pg_loss_val:.4f} | vf={vf_loss_val:.4f} | kl={mean_kl:.3f} | "
                f"len={rec['ppo/response_len']:.1f} | vram={peak_mb:.0f}MB",
                flush=True,
            )

        if industrial and eval_every > 0 and test_problems and (step % eval_every == 0 or step == num_steps):
            ev = evaluate_reasoning_suite(
                ac_model.actor, tokenizer, test_problems, eval_bs, eval_max_prompt, eval_max_new
            )
            tracker.log_metrics(ev["metrics"], step=step, is_eval=True)
            latest_samples = ev.get("samples", [])
            if latest_samples:
                s0 = latest_samples[0]
                tracker.log_text_sample(
                    "ppo/eval_sample", s0["prompt"], s0["completion"], 1.0 if s0.get("strict_correct") else 0.0, step
                )
            print(
                f"  >>> [PPO Eval @ Step {step:03d}] overall_pass@1={ev['metrics']['eval/overall_pass_at_1']:.2%} "
                f"(gsm8k={ev['metrics'].get('eval/gsm8k_pass_at_1', 0.0):.2%}, "
                f"cd={ev['metrics'].get('eval/countdown_pass_at_1', 0.0):.2%}, "
                f"alg={ev['metrics'].get('eval/algebra_pass_at_1', 0.0):.2%})",
                flush=True,
            )

    if use_lora and bool(cfg.get("output", {}).get("save_checkpoints", False)):
        ckpt_dir = out_dir / "checkpoints" / "ppo_final"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ac_model.actor.save_pretrained(ckpt_dir)
        torch.save(ac_model.value_head.state_dict(), ckpt_dir / "value_head.pt")
        print(f"Saved PPO Actor LoRA + Critic head checkpoint to {ckpt_dir}", flush=True)

    out_file = tracker.save_and_close("ppo_metrics.json", extra={"final_eval_samples": latest_samples})
    print(f"Saved PPO metrics to {out_file}", flush=True)
    return out_file


def main() -> None:
    parser = argparse.ArgumentParser(description="RLHF-PPO (Actor-Critic + GAE) Trainer.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--synthetic-tiny", action="store_true")
    parser.add_argument("--swanlab", action="store_true")
    parser.add_argument("--swanlab-project", type=str, default="RL-industrial-A100")
    parser.add_argument("--run-name", type=str, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    run_ppo(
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
