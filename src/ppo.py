"""Foundational RLHF-PPO (Actor + Critic Value Head + GAE) from Scratch in PyTorch.

Core Idea (Schulman et al., 2017; Ouyang et al., 2022 InstructGPT):
PPO performs online RL with **four components**:
1. **Actor (`pi_theta`)**: Generates token actions `a_t` and updates via Clipped Surrogate Loss.
2. **Reference (`pi_ref`)**: Frozen initial policy providing per-token KL penalty `-kl_ctl * (log pi_old - log pi_ref)`.
3. **Reward (`R(x, y)`)**: Scores the completed answer and injects scalar reward at the final generated token `t_end`.
4. **Critic (`V_phi(s_t)`)**: Scalar value head on hidden states estimating expected future return from token `t`,
   enabling **GAE (Generalized Advantage Estimation)** backward recursion:
       delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)
       A_t     = delta_t + gamma * lambda * A_{t+1}
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from src.common import (
    get_toy_math_tasks,
    load_model_and_tokenizer,
    sample_rollouts,
    score_math_completions,
)


class ActorCriticCausalLM(nn.Module):
    """Wraps a CausalLM Actor with a lightweight scalar Critic head `V_phi(h_t)`."""

    def __init__(self, actor: nn.Module) -> None:
        super().__init__()
        self.actor = actor
        hidden_size = int(actor.config.hidden_size)
        dtype = next(actor.parameters()).dtype
        device = next(actor.parameters()).device
        self.value_head = nn.Linear(hidden_size, 1, bias=False).to(device=device, dtype=dtype)
        nn.init.zeros_(self.value_head.weight)

    def forward_logprobs_and_values(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        prompt_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(token_logprobs [B, C], state_values [B, C])` on the completion slice."""
        total_len = input_ids.shape[1]
        out = self.actor(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        # State s_t at position `prompt_len - 1 + k` predicts action token `prompt_len + k`
        comp_logits = out.logits[:, prompt_len - 1 : total_len - 1, :].to(torch.float32)
        comp_hidden = out.hidden_states[-1][:, prompt_len - 1 : total_len - 1, :]
        targets = input_ids[:, prompt_len:total_len]

        logprobs = F.log_softmax(comp_logits, dim=-1).gather(
            dim=-1, index=targets.unsqueeze(-1)
        ).squeeze(-1)
        values = self.value_head(comp_hidden).squeeze(-1).to(torch.float32)
        return logprobs, values


def build_token_rewards_and_gae(
    old_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    old_values: torch.Tensor,
    task_rewards: torch.Tensor,
    completion_mask: torch.Tensor,
    kl_ctl: float = 0.05,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build per-token KL-shaped rewards `r_t` and run backward GAE for `(advantages, returns)`."""
    batch_size, comp_len = old_logprobs.shape

    # 1. Per-token KL penalty reward: -kl_ctl * (log pi_old - log pi_ref)
    kl_per_token = old_logprobs - ref_logprobs
    token_rewards = -kl_ctl * kl_per_token * completion_mask

    # 2. Add terminal verifiable task reward R(x, y) at the last valid completion token of each row
    lengths = completion_mask.sum(dim=1).to(torch.long).clamp_min(1)
    for b in range(batch_size):
        last_t = int(lengths[b].item()) - 1
        token_rewards[b, last_t] += task_rewards[b]

    # 3. Backward GAE recursion across token steps t = C-1 ... 0
    advantages = torch.zeros_like(token_rewards)
    gae_running = torch.zeros((batch_size,), device=old_logprobs.device, dtype=torch.float32)
    masked_values = old_values * completion_mask

    for t in reversed(range(comp_len)):
        next_val = masked_values[:, t + 1] if (t + 1) < comp_len else torch.zeros_like(gae_running)
        mask_t = completion_mask[:, t]
        delta = (token_rewards[:, t] + gamma * next_val - masked_values[:, t]) * mask_t
        gae_running = (delta + gamma * gae_lambda * gae_running) * mask_t
        advantages[:, t] = gae_running

    returns = advantages + masked_values

    # Masked advantage whitening stabilizes PPO updates across reward scales
    valid_count = completion_mask.sum().clamp_min(1.0)
    adv_mean = (advantages * completion_mask).sum() / valid_count
    adv_var = (((advantages - adv_mean) * completion_mask) ** 2).sum() / valid_count
    advantages = (advantages - adv_mean) / (torch.sqrt(adv_var) + 1e-8) * completion_mask
    return advantages, returns


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal RLHF-PPO (Actor-Critic + GAE) tutorial.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--synthetic-tiny", action="store_true", help="Use tiny 2-layer model for instant CPU test.")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    ppo_cfg = cfg["ppo"]
    num_steps = int(args.steps or ppo_cfg["num_steps"])
    batch_size = int(ppo_cfg["batch_size"])
    ppo_epochs = int(ppo_cfg["ppo_epochs"])
    clip_eps = float(ppo_cfg["clip_eps"])
    vf_coef = float(ppo_cfg["vf_coef"])
    out_dir = Path(args.output_dir or cfg["output"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    base_actor, tokenizer, device = load_model_and_tokenizer(
        cfg["model"], synthetic_tiny=args.synthetic_tiny
    )
    ref_model = copy.deepcopy(base_actor).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    ac_model = ActorCriticCausalLM(base_actor)
    optimizer = torch.optim.AdamW(ac_model.parameters(), lr=float(ppo_cfg["learning_rate"]))
    history: list[dict[str, float]] = []

    print(f"=== Running PPO ({num_steps} steps, ppo_epochs={ppo_epochs}, device={device}) ===")
    for step in range(num_steps):
        tasks = get_toy_math_tasks(batch_size=batch_size, step_idx=step)
        prompts = [t.prompt for t in tasks]

        # Stage 1: Online Rollout
        rollout = sample_rollouts(
            ac_model.actor,
            tokenizer,
            prompts,
            max_prompt_len=int(ppo_cfg["max_prompt_len"]),
            max_new_tokens=int(ppo_cfg["max_new_tokens"]),
            temperature=float(ppo_cfg["temperature"]),
            group_size=1,
        )
        task_rewards = score_math_completions(tasks, rollout.completions, group_size=1).to(device)

        # Stage 2: Old Logprobs, Old Critic Values, and Reference Logprobs
        with torch.no_grad():
            old_logprobs, old_values = ac_model.forward_logprobs_and_values(
                rollout.input_ids, rollout.attention_mask, rollout.prompt_len
            )
            ref_logits = ref_model(
                input_ids=rollout.input_ids, attention_mask=rollout.attention_mask, use_cache=False
            ).logits[:, rollout.prompt_len - 1 : -1, :].to(torch.float32)
            targets = rollout.input_ids[:, rollout.prompt_len:]
            ref_logprobs = F.log_softmax(ref_logits, dim=-1).gather(
                dim=-1, index=targets.unsqueeze(-1)
            ).squeeze(-1)

            advantages, returns = build_token_rewards_and_gae(
                old_logprobs=old_logprobs,
                ref_logprobs=ref_logprobs,
                old_values=old_values,
                task_rewards=task_rewards,
                completion_mask=rollout.completion_mask,
                kl_ctl=float(ppo_cfg["kl_ctl"]),
                gamma=float(ppo_cfg["gamma"]),
                gae_lambda=float(ppo_cfg["gae_lambda"]),
            )

        # Stage 3: Multi-Epoch Clipped Policy + Critic Value Optimization
        ac_model.train()
        denom = rollout.completion_mask.sum().clamp_min(1.0)
        pg_loss_val = 0.0
        vf_loss_val = 0.0
        for _ in range(ppo_epochs):
            cur_logprobs, cur_values = ac_model.forward_logprobs_and_values(
                rollout.input_ids, rollout.attention_mask, rollout.prompt_len
            )
            ratio = torch.exp(cur_logprobs - old_logprobs)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
            pg_loss = (-torch.minimum(surr1, surr2) * rollout.completion_mask).sum() / denom

            vf_loss = (0.5 * ((cur_values - returns) ** 2) * rollout.completion_mask).sum() / denom
            loss = pg_loss + vf_coef * vf_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ac_model.parameters(), 1.0)
            optimizer.step()
            pg_loss_val = float(pg_loss.detach().item())
            vf_loss_val = float(vf_loss.detach().item())

        rec = {
            "step": float(step + 1),
            "pg_loss": pg_loss_val,
            "vf_loss": vf_loss_val,
            "reward_mean": float(task_rewards.mean().item()),
        }
        history.append(rec)
        print(
            f"[PPO Step {step + 1:02d}/{num_steps}] "
            f"reward={rec['reward_mean']:.3f} | pg_loss={pg_loss_val:.4f} | vf_loss={vf_loss_val:.4f}"
        )

    out_file = out_dir / "ppo_metrics.json"
    out_file.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Saved PPO metrics to {out_file}")


if __name__ == "__main__":
    main()
