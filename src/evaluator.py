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
        # Trim any text trailing after `</answer>` or hallucinated `\nUser:` next-turn continuation
        trimmed = []
        for t in texts:
            cut = t.split("\nUser:", 1)[0]
            if "</answer>" in cut:
                cut = cut.split("</answer>", 1)[0] + "</answer>"
            trimmed.append(cut)
        all_completions.extend(trimmed)
        done_n = min(start + eval_batch_size, len(test_problems))
        if done_n == len(test_problems) or ((start // eval_batch_size) + 1) % 2 == 0:
            print(f"    [Eval] {done_n}/{len(test_problems)} held-out test problems scored...", flush=True)

    tokenizer.padding_side = prev_side
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0

    outcome = score_reasoning_batch(test_problems, all_completions, group_size=1)
    domain_correct: dict[str, list[float]] = defaultdict(list)
    for prob, acc_val in zip(test_problems, outcome.accuracies.tolist()):
        domain_correct[prob.domain].append(float(acc_val))

    overall_acc = float(outcome.accuracies.mean().item())
    lenient_acc = float(outcome.lenient_accuracies.mean().item())
    format_rate = float(outcome.format_valid.mean().item())
    genuine_cot_rate = (
        float(outcome.genuine_cot.mean().item()) if outcome.genuine_cot is not None else 0.0
    )
    mean_reward = float(outcome.rewards.mean().item())

    scalar_metrics: dict[str, float] = {
        "eval/overall_pass_at_1": round(overall_acc, 4),
        "eval/lenient_pass_at_1": round(lenient_acc, 4),
        "eval/format_compliance": round(format_rate, 4),
        "eval/genuine_cot_rate": round(genuine_cot_rate, 4),
        "eval/reward_mean": round(mean_reward, 4),
        "eval/mean_response_tokens": round(total_gen_tokens / len(test_problems), 2),
        "eval/tok_per_s": round(total_gen_tokens / max(elapsed_s, 1e-6), 1),
    }
    for dom, vals in sorted(domain_correct.items()):
        scalar_metrics[f"eval/{dom}_pass_at_1"] = round(sum(vals) / len(vals), 4)

    # Pick up to 2 representative unseen test problems from each domain for side-by-side Before/After comparison
    samples: list[dict[str, Any]] = []
    per_domain_count: dict[str, int] = defaultdict(int)
    for idx, p in enumerate(test_problems):
        if per_domain_count[p.domain] < 2:
            per_domain_count[p.domain] += 1
            samples.append(
                {
                    "problem_id": p.problem_id,
                    "domain": p.domain,
                    "target": p.target_value,
                    "gold_answer_str": p.gold_answer_str,
                    "strict_correct": bool(outcome.accuracies[idx].item() > 0.5),
                    "lenient_correct": bool(outcome.lenient_accuracies[idx].item() > 0.5),
                    "format_valid": bool(outcome.format_valid[idx].item() > 0.5),
                    "genuine_cot": bool(
                        outcome.genuine_cot[idx].item() > 0.5 if outcome.genuine_cot is not None else False
                    ),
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
