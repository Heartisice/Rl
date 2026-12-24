"""Foundational GRPO (Group Relative Policy Optimization) from Scratch in PyTorch.

Compare Directly Against `src/ppo.py`:
- PPO needed a **Critic Value Head `V_phi(s_t)`** and **backward GAE recursion** to estimate a baseline.
- GRPO (Shao et al., 2024 DeepSeekMath / DeepSeek-R1) **deletes the Critic completely**!
  Instead, for each prompt `x`, GRPO samples a group of `G` responses `{y_1, ..., y_G}` and uses
  the group's mean & standard deviation as the baseline:

      A_i = (r_i - mean(r_1..r_G)) / (std(r_1..r_G) + eps)

  Every token `t` in response `y_i` receives trajectory advantage `A_i`, regularized directly in
  the loss by the unbiased non-negative Schulman k3 KL estimator:
      KL_k3 = exp(log pi_ref - log pi_theta) - (log pi_ref - log pi_theta) - 1
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch
import yaml

from src.common import (
    compute_completion_logprobs,
    get_toy_math_tasks,
    load_model_and_tokenizer,
    sample_rollouts,
    score_math_completions,
)


def compute_grpo_advantages(rewards: torch.Tensor, group_size: int, eps: float = 1e-6) -> torch.Tensor:
    """Group-relative z-score advantage: `(r_i - mu_G) / (sigma_G + eps)`."""
    assert rewards.ndim == 1 and rewards.numel() % group_size == 0
    grouped = rewards.view(-1, group_size).to(torch.float32)
    mean = grouped.mean(dim=1, keepdim=True)
    std = grouped.std(dim=1, unbiased=False, keepdim=True)
    return ((grouped - mean) / (std + eps)).reshape(-1)


def grpo_clipped_kl_loss(
    cur_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    completion_mask: torch.Tensor,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
) -> tuple[torch.Tensor, float]:
    """GRPO clipped surrogate objective + per-token k3 KL penalty."""
    adv_2d = advantages.unsqueeze(-1)
    ratio = torch.exp(cur_logprobs - old_logprobs)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    pg_loss = -torch.minimum(ratio * adv_2d, clipped_ratio * adv_2d)

    log_diff = ref_logprobs - cur_logprobs
    kl_k3 = torch.exp(log_diff) - log_diff - 1.0

    denom = completion_mask.sum().clamp_min(1.0)
    total_loss = ((pg_loss + kl_beta * kl_k3) * completion_mask).sum() / denom
    mean_kl = float(((kl_k3 * completion_mask).sum() / denom).detach().item())
    return total_loss, mean_kl


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal GRPO training tutorial on a small CausalLM.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--synthetic-tiny", action="store_true", help="Use tiny 2-layer model for instant CPU test.")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    grpo_cfg = cfg["grpo"]
    num_steps = int(args.steps or grpo_cfg["num_steps"])
    batch_size = int(grpo_cfg["batch_size"])
    group_size = int(grpo_cfg["group_size"])
    ppo_epochs = int(grpo_cfg["ppo_epochs"])
    clip_eps = float(grpo_cfg["clip_eps"])
    kl_beta = float(grpo_cfg["kl_beta"])
    out_dir = Path(args.output_dir or cfg["output"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    policy_model, tokenizer, device = load_model_and_tokenizer(
        cfg["model"], synthetic_tiny=args.synthetic_tiny
    )
    ref_model = copy.deepcopy(policy_model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(policy_model.parameters(), lr=float(grpo_cfg["learning_rate"]))
    history: list[dict[str, float]] = []

    print(
        f"=== Running GRPO ({num_steps} steps, B={batch_size}, G={group_size}, device={device}) ==="
    )
    for step in range(num_steps):
        tasks = get_toy_math_tasks(batch_size=batch_size, step_idx=step)
        prompts = [t.prompt for t in tasks]

        # 1. Group Rollout: sample G completions for each of the B prompts -> [B * G, P + C]
        rollout = sample_rollouts(
            policy_model,
            tokenizer,
            prompts,
            max_prompt_len=int(grpo_cfg["max_prompt_len"]),
            max_new_tokens=int(grpo_cfg["max_new_tokens"]),
            temperature=float(grpo_cfg["temperature"]),
            group_size=group_size,
        )
        rewards = score_math_completions(tasks, rollout.completions, group_size=group_size).to(device)
        advantages = compute_grpo_advantages(rewards, group_size=group_size)

        # 2. Old & Reference Token Log-Probabilities (No Critic Value Model needed!)
        with torch.no_grad():
            old_logprobs = compute_completion_logprobs(
                policy_model, rollout.input_ids, rollout.attention_mask, rollout.prompt_len
            )
            ref_logprobs = compute_completion_logprobs(
                ref_model, rollout.input_ids, rollout.attention_mask, rollout.prompt_len
            )

        # 3. Multi-Epoch Clipped Surrogate + k3 KL Update
        policy_model.train()
        loss_val = 0.0
        kl_val = 0.0
        for _ in range(ppo_epochs):
            cur_logprobs = compute_completion_logprobs(
                policy_model, rollout.input_ids, rollout.attention_mask, rollout.prompt_len
            )
            loss, kl_val = grpo_clipped_kl_loss(
                cur_logprobs=cur_logprobs,
                old_logprobs=old_logprobs,
                ref_logprobs=ref_logprobs,
                advantages=advantages,
                completion_mask=rollout.completion_mask,
                clip_eps=clip_eps,
                kl_beta=kl_beta,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy_model.parameters(), 1.0)
            optimizer.step()
            loss_val = float(loss.detach().item())

        rec = {
            "step": float(step + 1),
            "loss": loss_val,
            "kl": kl_val,
            "reward_mean": float(rewards.mean().item()),
        }
        history.append(rec)
        print(
            f"[GRPO Step {step + 1:02d}/{num_steps}] "
            f"reward={rec['reward_mean']:.3f} | loss={loss_val:.4f} | kl={kl_val:.4f}"
        )

    out_file = out_dir / "grpo_metrics.json"
    out_file.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Saved GRPO metrics to {out_file}")


if __name__ == "__main__":
    main()
