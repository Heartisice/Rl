"""Batched Held-Out Test Benchmark Evaluator (`Pass@1` across GSM8K, Countdown, and Algebra)."""

from __future__ import annotations

from collections import defaultdict
import time
from typing import Any

import torch
from transformers import PreTrainedModel

from src.datasets_industrial import ReasoningProblem, score_reasoning_batch
from src.tracker import build_answer_stopping_criteria


@torch.no_grad()
def evaluate_reasoning_suite(
    model: PreTrainedModel,
    tokenizer: Any,
    test_problems: list[ReasoningProblem],
    eval_batch_size: int = 16,
    max_prompt_len: int = 256,
    max_new_tokens: int = 320,
) -> dict[str, Any]:
    """Run deterministic greedy (`Pass@1`) evaluation over the held-out multi-domain test set."""
    assert test_problems, "test_problems must be non-empty"
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    prev_side = getattr(tokenizer, "padding_side", "left")
    tokenizer.padding_side = "left"

    all_completions: list[str] = []
    total_gen_tokens = 0

    for start in range(0, len(test_problems), eval_batch_size):
        batch_probs = test_problems[start : start + eval_batch_size]
        prompts = [p.prompt for p in batch_probs]
        enc = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_prompt_len,
        ).to(device)
        p_len = enc["input_ids"].shape[1]
        stop_crit = build_answer_stopping_criteria(tokenizer, prompt_len=p_len)

        seqs = model.generate(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            stopping_criteria=stop_crit,
            use_cache=True,
        )
        comp_ids = seqs[:, p_len:]
        valid_toks = int((comp_ids != tokenizer.pad_token_id).sum().item())
        total_gen_tokens += max(valid_toks, comp_ids.shape[0])
        texts = tokenizer.batch_decode(comp_ids, skip_special_tokens=True)
        # Trim any text trailing after the first `</answer>` tag for clean evaluation
        trimmed = [
            (t.split("</answer>", 1)[0] + "</answer>") if "</answer>" in t else t for t in texts
        ]
        all_completions.extend(trimmed)

    tokenizer.padding_side = prev_side
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0

    outcome = score_reasoning_batch(test_problems, all_completions, group_size=1)
    domain_correct: dict[str, list[float]] = defaultdict(list)
    for prob, acc_val in zip(test_problems, outcome.accuracies.tolist()):
        domain_correct[prob.domain].append(float(acc_val))

    overall_acc = float(outcome.accuracies.mean().item())
    format_rate = float(outcome.format_valid.mean().item())
    mean_reward = float(outcome.rewards.mean().item())

    scalar_metrics: dict[str, float] = {
        "eval/overall_pass_at_1": round(overall_acc, 4),
        "eval/format_compliance": round(format_rate, 4),
        "eval/reward_mean": round(mean_reward, 4),
        "eval/mean_response_tokens": round(total_gen_tokens / len(test_problems), 2),
        "eval/tok_per_s": round(total_gen_tokens / max(elapsed_s, 1e-6), 1),
    }
    for dom, vals in sorted(domain_correct.items()):
        scalar_metrics[f"eval/{dom}_pass_at_1"] = round(sum(vals) / len(vals), 4)

    samples: list[dict[str, Any]] = []
    for idx in range(min(6, len(test_problems))):
        p = test_problems[idx]
        samples.append(
            {
                "problem_id": p.problem_id,
                "domain": p.domain,
                "target": p.target_value,
                "correct": bool(outcome.accuracies[idx].item() > 0.5),
                "prompt": p.prompt,
                "completion": all_completions[idx],
            }
        )

    if was_training:
        model.train()
    return {
        "metrics": scalar_metrics,
        "elapsed_s": round(elapsed_s, 2),
        "samples": samples,
    }
