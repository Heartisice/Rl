"""Foundational DPO (Direct Preference Optimization) from Scratch in PyTorch.

Core Idea (Rafailov et al., 2023):
Instead of training a separate Reward Model + running online PPO rollouts, DPO reparameterizes
the KL-constrained RL objective directly in terms of the optimal policy `pi_theta` and frozen
reference policy `pi_ref` over offline preference pairs `(x, y_chosen, y_rejected)`:

    r_hat(x, y) = beta * (log pi_theta(y | x) - log pi_ref(y | x))
    L_DPO(theta) = -E[ log sigmoid( r_hat(x, y_chosen) - r_hat(x, y_rejected) ) ]

Watch `reward_margin = r_hat(chosen) - r_hat(rejected)` and `pref_acc` climb as training progresses!
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from src.common import (
    PreferenceExample,
    get_toy_preference_dataset,
    load_model_and_tokenizer,
)


def encode_prompt_and_response(
    tokenizer,
    examples: list[PreferenceExample],
    use_chosen: bool,
    max_seq_len: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tokenize `(prompt + response)` with right-padding and build a `response_mask` (`1` on response tokens)."""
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

        full = (p_ids + r_ids)[:max_seq_len]
        p_len = min(len(p_ids), len(full) - 1)
        # Response mask aligns with shifted targets `full[1:]`: indices `>= p_len - 1` correspond to `r_ids`
        target_mask = [0.0] * max(p_len - 1, 0) + [1.0] * (len(full) - 1 - max(p_len - 1, 0))
        input_rows.append(full)
        mask_rows.append(target_mask)

    max_l = max(len(r) for r in input_rows)
    ids_t = torch.full((len(input_rows), max_l), pad_id, dtype=torch.long, device=device)
    attn_t = torch.zeros((len(input_rows), max_l), dtype=torch.long, device=device)
    resp_mask_t = torch.zeros((len(input_rows), max_l - 1), dtype=torch.float32, device=device)

    for i, (row, rmask) in enumerate(zip(input_rows, mask_rows)):
        ids_t[i, : len(row)] = torch.tensor(row, dtype=torch.long, device=device)
        attn_t[i, : len(row)] = 1
        resp_mask_t[i, : len(rmask)] = torch.tensor(rmask, dtype=torch.float32, device=device)

    return ids_t, attn_t, resp_mask_t


def sequence_sum_logprobs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    response_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute summed response log-probability `log pi(y | x) = sum_{t in y} log pi(y_t | x, y_{<t})`."""
    logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
    shifted_logits = logits[:, :-1, :].to(torch.float32)
    shifted_targets = input_ids[:, 1:]

    token_logps = F.log_softmax(shifted_logits, dim=-1).gather(
        dim=-1, index=shifted_targets.unsqueeze(-1)
    ).squeeze(-1)
    return (token_logps * response_mask).sum(dim=-1)


def dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.1,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Closed-form DPO loss and implicit reward diagnostics."""
    chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps)
    rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps)
    margins = chosen_rewards - rejected_rewards

    loss = -F.logsigmoid(margins).mean()
    pref_acc = float((margins > 0.0).to(torch.float32).mean().item())
    return loss, {
        "loss": float(loss.detach().item()),
        "chosen_reward": float(chosen_rewards.detach().mean().item()),
        "rejected_reward": float(rejected_rewards.detach().mean().item()),
        "reward_margin": float(margins.detach().mean().item()),
        "pref_accuracy": pref_acc,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal DPO training tutorial on a small CausalLM.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--synthetic-tiny", action="store_true", help="Use tiny 2-layer model for instant CPU test.")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    dpo_cfg = cfg["dpo"]
    num_steps = int(args.steps or dpo_cfg["num_steps"])
    batch_size = int(dpo_cfg["batch_size"])
    beta = float(dpo_cfg["beta"])
    max_seq_len = int(dpo_cfg["max_seq_len"])
    out_dir = Path(args.output_dir or cfg["output"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    policy_model, tokenizer, device = load_model_and_tokenizer(
        cfg["model"], synthetic_tiny=args.synthetic_tiny
    )
    ref_model = copy.deepcopy(policy_model).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(policy_model.parameters(), lr=float(dpo_cfg["learning_rate"]))
    dataset = get_toy_preference_dataset()
    history: list[dict[str, float]] = []

    print(f"=== Running DPO ({num_steps} steps, beta={beta}, device={device}) ===")
    policy_model.train()
    for step in range(num_steps):
        batch = [dataset[(step * batch_size + i) % len(dataset)] for i in range(batch_size)]
        c_ids, c_attn, c_mask = encode_prompt_and_response(
            tokenizer, batch, use_chosen=True, max_seq_len=max_seq_len, device=device
        )
        r_ids, r_attn, r_mask = encode_prompt_and_response(
            tokenizer, batch, use_chosen=False, max_seq_len=max_seq_len, device=device
        )

        with torch.no_grad():
            ref_c_lp = sequence_sum_logprobs(ref_model, c_ids, c_attn, c_mask)
            ref_r_lp = sequence_sum_logprobs(ref_model, r_ids, r_attn, r_mask)

        pol_c_lp = sequence_sum_logprobs(policy_model, c_ids, c_attn, c_mask)
        pol_r_lp = sequence_sum_logprobs(policy_model, r_ids, r_attn, r_mask)

        loss, metrics = dpo_loss(pol_c_lp, pol_r_lp, ref_c_lp, ref_r_lp, beta=beta)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy_model.parameters(), 1.0)
        optimizer.step()

        metrics["step"] = float(step + 1)
        history.append(metrics)
        print(
            f"[DPO Step {step + 1:02d}/{num_steps}] "
            f"loss={metrics['loss']:.4f} | margin={metrics['reward_margin']:+.4f} | "
            f"pref_acc={metrics['pref_accuracy']:.1%}"
        )

    out_file = out_dir / "dpo_metrics.json"
    out_file.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Saved DPO metrics to {out_file}")


if __name__ == "__main__":
    main()
