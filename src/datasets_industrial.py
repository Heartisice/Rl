"""Industrial-grade multi-domain RLVR & Preference Dataset Suite (GSM8K + Countdown + Algebra).

Builds reproducible, difficulty-graded training and held-out test benchmarks combining:
1. `gsm8k`: Real human-written multi-step grade-school math word problems (`openai/gsm8k`),
   parsing `#### <number>` ground-truth answers and transforming gold step-by-step solutions
   into `<think>...</think><answer>...</answer>` Chain-of-Thought format.
2. `countdown`: 4-number target arithmetic puzzles (generalized 24-point game) verified via an
   exception-free recursive-descent expression parser (no `eval()`, no `try/except`).
3. `algebra`: Multi-step symbolic linear equations, quadratic expansions, and modular arithmetic
   with exact analytical step-by-step solutions.

Also constructs rich paired DPO preference datasets `(prompt, chosen, rejected)` pairing verified
step-by-step reasoning chains against realistic negative failure modes (calculation slips, operator
flips, unverified direct guesses, and truncated/looping reasoning).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import importlib.util
import math
import random
import re
from typing import Any

import torch

_ANSWER_SPAN_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_THINK_SPAN_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_NUMERIC_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")
_GSM8K_GOLD_RE = re.compile(r"####\s*([-+]?[\d,]+(?:\.\d+)?)")
_GSM8K_CALC_ANNOTATION_RE = re.compile(r"<<[^<>]*>>")
_ARITH_CHARS_RE = re.compile(r"^[\d\s+\-*/()]+$")
_ARITH_TOK_RE = re.compile(r"\d+|[+\-*/()]")

SYSTEM_REASONING_PREFIX = (
    "A conversation between User and Assistant. The user asks a mathematical problem, and the "
    "Assistant solves it. The Assistant first thinks step by step about the reasoning process "
    "inside <think>...</think> and then provides ONLY the final answer inside <answer>...</answer>, "
    "for example: <think> Step 1: ... </think>\n<answer>42</answer>\n\n"
)


@dataclass
class ReasoningProblem:
    problem_id: str
    domain: str                    # "gsm8k" | "countdown" | "algebra"
    difficulty: int                # 1 (easy), 2 (medium), 3 (hard)
    prompt: str
    target_value: float
    countdown_numbers: tuple[int, ...] = ()
    gold_cot: str = ""
    gold_answer_str: str = ""


@dataclass
class PreferencePair:
    pair_id: str
    domain: str
    prompt: str
    chosen: str
    rejected: str


@dataclass
class VerificationOutcome:
    rewards: torch.Tensor          # [N] shaped training reward
    accuracies: torch.Tensor       # [N] strict 0.0 / 1.0 exact correctness inside <answer>...</answer>
    format_valid: torch.Tensor     # [N] 1.0 if both <think> and <answer> tags are well-formed
    lenient_accuracies: torch.Tensor  # [N] 1.0 if right answer appears even without <answer> tags
    genuine_cot: torch.Tensor | None = None  # [N] 1.0 if non-hacked grounded multi-step CoT inside <think>


class _SafeArithmeticEvaluator:
    """Exception-free recursive-descent arithmetic parser over `+`, `-`, `*`, `/`, and `()`."""

    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.pos = 0
        self.ok = True
        self.used_ints: list[int] = []

    def peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def consume(self) -> str:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def parse_expr(self) -> float:
        val = self.parse_term()
        while self.ok and self.peek() in {"+", "-"}:
            op = self.consume()
            rhs = self.parse_term()
            val = (val + rhs) if op == "+" else (val - rhs)
        return val

    def parse_term(self) -> float:
        val = self.parse_factor()
        while self.ok and self.peek() in {"*", "/"}:
            op = self.consume()
            rhs = self.parse_factor()
            if op == "*":
                val *= rhs
            else:
                if abs(rhs) < 1e-12:
                    self.ok = False
                    return 0.0
                val /= rhs
        return val

    def parse_factor(self) -> float:
        tok = self.peek()
        if tok is None:
            self.ok = False
            return 0.0
        if tok == "-":
            self.consume()
            return -self.parse_factor()
        if tok == "+":
            self.consume()
            return self.parse_factor()
        if tok == "(":
            self.consume()
            val = self.parse_expr()
            if self.peek() != ")":
                self.ok = False
                return 0.0
            self.consume()
            return val
        if tok.isdigit():
            self.consume()
            num = int(tok)
            self.used_ints.append(num)
            return float(num)
        self.ok = False
        return 0.0


def eval_safe_expr(expr: str) -> tuple[bool, float, list[int]]:
    """Evaluate arithmetic expression string safely without `eval()` or `try/except`."""
    cleaned = expr.strip()
    if "=" in cleaned:
        cleaned = cleaned.split("=", 1)[0].strip()
    if not cleaned or not _ARITH_CHARS_RE.fullmatch(cleaned):
        return False, 0.0, []
    tokens = _ARITH_TOK_RE.findall(cleaned)
    if not tokens:
        return False, 0.0, []
    parser = _SafeArithmeticEvaluator(tokens)
    val = parser.parse_expr()
    if not parser.ok or parser.pos != len(tokens) or not parser.used_ints:
        return False, 0.0, []
    return True, val, parser.used_ints


def _format_problem_prompt(question_body: str) -> str:
    return f"{SYSTEM_REASONING_PREFIX}User: {question_body}\nAssistant: "


def generate_countdown_suite(
    count: int,
    seed: int,
    num_operands: int = 4,
) -> list[ReasoningProblem]:
    """Generate solvable 3-number (bridge) or 4-number Countdown problems with analytical gold expressions."""
    assert num_operands in {3, 4}, f"num_operands must be 3 or 4, got {num_operands}"
    rng = random.Random(seed)
    ops = ("+", "-", "*")
    out: list[ReasoningProblem] = []

    while len(out) < count:
        if num_operands == 3:
            nums = [rng.randint(2, 20) for _ in range(3)]
            op1, op2 = rng.choice(ops), rng.choice(ops)
            s1 = (nums[0] + nums[1]) if op1 == "+" else ((nums[0] - nums[1]) if op1 == "-" else (nums[0] * nums[1]))
            s2 = (s1 + nums[2]) if op2 == "+" else ((s1 - nums[2]) if op2 == "-" else (s1 * nums[2]))
            if 12 <= s2 <= 160:
                expr_str = f"({nums[0]} {op1} {nums[1]}) {op2} {nums[2]}"
                cot = (
                    f"We need to reach {s2} using {nums}.\n"
                    f"Step 1: {nums[0]} {op1} {nums[1]} = {s1}.\n"
                    f"Step 2: {s1} {op2} {nums[2]} = {s2}, which matches the target!"
                )
                shuffled = nums[:]
                rng.shuffle(shuffled)
                question = (
                    f"Using each of the three numbers {shuffled} exactly once with +, -, *, / and "
                    f"parentheses, form an arithmetic expression equal to {s2}. Output ONLY the "
                    "arithmetic expression inside <answer>...</answer>."
                )
                out.append(
                    ReasoningProblem(
                        problem_id=f"cd3_{seed}_{len(out)}",
                        domain="countdown",
                        difficulty=1,
                        prompt=_format_problem_prompt(question),
                        target_value=float(s2),
                        countdown_numbers=tuple(shuffled),
                        gold_cot=cot,
                        gold_answer_str=expr_str,
                    )
                )
            continue

        nums = [rng.randint(2, 24) for _ in range(4)]
        op1, op2, op3 = rng.choice(ops), rng.choice(ops), rng.choice(ops)

        # Evaluate `((n0 op1 n1) op2 n2) op3 n3` and track step-by-step derivation
        s1 = (nums[0] + nums[1]) if op1 == "+" else ((nums[0] - nums[1]) if op1 == "-" else (nums[0] * nums[1]))
        s2 = (s1 + nums[2]) if op2 == "+" else ((s1 - nums[2]) if op2 == "-" else (s1 * nums[2]))
        s3 = (s2 + nums[3]) if op3 == "+" else ((s2 - nums[3]) if op3 == "-" else (s2 * nums[3]))

        if 15 <= s3 <= 240:
            expr_str = f"(({nums[0]} {op1} {nums[1]}) {op2} {nums[2]}) {op3} {nums[3]}"
            cot = (
                f"We need to reach {s3} using {nums}.\n"
                f"Step 1: {nums[0]} {op1} {nums[1]} = {s1}.\n"
                f"Step 2: {s1} {op2} {nums[2]} = {s2}.\n"
                f"Step 3: {s2} {op3} {nums[3]} = {s3}, which matches the target!"
            )
            shuffled = nums[:]
            rng.shuffle(shuffled)
            diff = 2 if s3 <= 100 else 3
            question = (
                f"Using each of the four numbers {shuffled} exactly once with +, -, *, / and "
                f"parentheses, form an arithmetic expression equal to {s3}. Output ONLY the "
                "arithmetic expression inside <answer>...</answer>."
            )
            out.append(
                ReasoningProblem(
                    problem_id=f"cd_{seed}_{len(out)}",
                    domain="countdown",
                    difficulty=diff,
                    prompt=_format_problem_prompt(question),
                    target_value=float(s3),
                    countdown_numbers=tuple(shuffled),
                    gold_cot=cot,
                    gold_answer_str=expr_str,
                )
            )
    return out


def generate_algebra_suite(count: int, seed: int) -> list[ReasoningProblem]:
    """Generate 3 families of multi-step algebraic & linear-equation word problems."""
    rng = random.Random(seed)
    out: list[ReasoningProblem] = []

    for idx in range(count):
        family = idx % 3
        if family == 0:
            # Difficulty 1: Difference-of-squares + affine offset
            a = rng.randint(8, 35)
            b = rng.randint(a + 3, 55)
            c = rng.randint(11, 60)
            s_plus = a + b
            s_minus = b - a
            prod = s_plus * s_minus
            ans = prod + c
            q = f"Evaluate the algebraic expression ({a} + {b}) * ({b} - {a}) + {c}."
            cot = (
                f"Step 1: Compute the first sum: {a} + {b} = {s_plus}.\n"
                f"Step 2: Compute the difference: {b} - {a} = {s_minus}.\n"
                f"Step 3: Multiply them: {s_plus} * {s_minus} = {prod}.\n"
                f"Step 4: Add {c}: {prod} + {c} = {ans}."
            )
            diff = 1
        elif family == 1:
            # Difficulty 2: Linear equation solving `k * x + b = m * x + d`
            x_val = rng.randint(-15, 28)
            m = rng.randint(2, 7)
            k = m + rng.randint(2, 6)
            b = rng.randint(-30, 40)
            d = (k - m) * x_val + b
            q = f"Solve for the integer x in the linear equation: {k}x + ({b}) = {m}x + ({d})."
            cot = (
                f"Step 1: Subtract {m}x from both sides: ({k} - {m})x + ({b}) = {d} => {k - m}x + ({b}) = {d}.\n"
                f"Step 2: Subtract ({b}) from both sides: {k - m}x = {d} - ({b}) = {d - b}.\n"
                f"Step 3: Divide by {k - m}: x = {d - b} / {k - m} = {x_val}."
            )
            ans = x_val
            diff = 2
        else:
            # Difficulty 3: Multi-rate sequence / arithmetic progression sum + multiplier
            n_terms = rng.randint(5, 12)
            first = rng.randint(3, 15)
            step_d = rng.randint(2, 7)
            last = first + (n_terms - 1) * step_d
            seq_sum = n_terms * (first + last) // 2
            mult = rng.randint(2, 5)
            offset = rng.randint(10, 45)
            ans = seq_sum * mult - offset
            q = (
                f"An arithmetic sequence has {n_terms} terms starting at {first} with common "
                f"difference {step_d}. Find {mult} times the sum of all {n_terms} terms, minus {offset}."
            )
            cot = (
                f"Step 1: Find the {n_terms}-th term: {first} + ({n_terms} - 1) * {step_d} = {last}.\n"
                f"Step 2: Sum of the sequence: {n_terms} * ({first} + {last}) / 2 = {seq_sum}.\n"
                f"Step 3: Multiply by {mult} and subtract {offset}: {seq_sum} * {mult} - {offset} = {ans}."
            )
            diff = 3

        out.append(
            ReasoningProblem(
                problem_id=f"alg_{seed}_{idx}",
                domain="algebra",
                difficulty=diff,
                prompt=_format_problem_prompt(q),
                target_value=float(ans),
                gold_cot=cot,
                gold_answer_str=str(ans),
            )
        )
    return out


def load_gsm8k_problems(
    split: str,
    max_items: int,
    seed: int,
    cache_dir: str | None = None,
) -> list[ReasoningProblem]:
    """Load real `openai/gsm8k` problems and parse `#### <number>` ground-truth answers."""
    if max_items <= 0 or importlib.util.find_spec("datasets") is None:
        return []
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split=split, cache_dir=cache_dir)
    indices = list(range(len(ds)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    problems: list[ReasoningProblem] = []
    for raw_i in indices:
        if len(problems) >= max_items:
            break
        row = ds[raw_i]
        q_text = str(row["question"]).strip()
        a_text = str(row["answer"]).strip()
        gold_match = _GSM8K_GOLD_RE.search(a_text)
        if gold_match is None:
            continue
        num_str = gold_match.group(1).replace(",", "")
        if not _NUMERIC_RE.fullmatch(num_str):
            continue
        target_val = float(num_str)

        reasoning_part = a_text.split("####", 1)[0].strip()
        clean_cot = _GSM8K_CALC_ANNOTATION_RE.sub("", reasoning_part)
        n_lines = max(len([ln for ln in clean_cot.splitlines() if ln.strip()]), 1)
        diff = 1 if n_lines <= 2 else (2 if n_lines <= 4 else 3)
        ans_clean = str(int(target_val)) if abs(target_val - round(target_val)) < 1e-6 else num_str

        problems.append(
            ReasoningProblem(
                problem_id=f"gsm8k_{split}_{raw_i}",
                domain="gsm8k",
                difficulty=diff,
                prompt=_format_problem_prompt(q_text),
                target_value=target_val,
                gold_cot=clean_cot,
                gold_answer_str=ans_clean,
            )
        )
    return problems


def build_reasoning_splits(
    ds_cfg: dict[str, Any],
    cache_dir: str | None = None,
    synthetic_tiny: bool = False,
) -> tuple[list[ReasoningProblem], list[ReasoningProblem]]:
    """Construct curriculum-ordered `(train_problems, test_problems)` across GSM8K, Countdown, Algebra."""
    seed = int(ds_cfg.get("seed", 42))
    if synthetic_tiny:
        train_p = generate_algebra_suite(24, seed=seed) + generate_countdown_suite(12, seed=seed + 1)
        test_p = generate_algebra_suite(8, seed=seed + 100) + generate_countdown_suite(4, seed=seed + 200)
        return train_p, test_p

    n_gsm_train = int(ds_cfg.get("gsm8k_train_count", 1200))
    n_cd_train = int(ds_cfg.get("countdown_train_count", 600))
    n_alg_train = int(ds_cfg.get("algebra_train_count", 600))

    n_gsm_test = int(ds_cfg.get("gsm8k_test_count", 120))
    n_cd_test = int(ds_cfg.get("countdown_test_count", 60))
    n_alg_test = int(ds_cfg.get("algebra_test_count", 60))

    gsm_train = load_gsm8k_problems("train", n_gsm_train, seed=seed, cache_dir=cache_dir)
    gsm_test = load_gsm8k_problems("test", n_gsm_test, seed=seed + 7, cache_dir=cache_dir)

    cd_bridge_ratio = float(ds_cfg.get("countdown_bridge_ratio", 0.0))
    n_cd_3num = int(round(n_cd_train * min(max(cd_bridge_ratio, 0.0), 0.75)))
    n_cd_4num = max(n_cd_train - n_cd_3num, 0)
    cd_train = (
        generate_countdown_suite(n_cd_3num, seed=seed + 303, num_operands=3) if n_cd_3num > 0 else []
    ) + generate_countdown_suite(n_cd_4num, seed=seed + 101, num_operands=4)
    # Held-out test Countdown suite ALWAYS stays 100% 4-number (seed + 9001) for strict cross-round parity!
    cd_test = generate_countdown_suite(n_cd_test, seed=seed + 9001, num_operands=4)

    alg_train = generate_algebra_suite(n_alg_train, seed=seed + 202)
    alg_test = generate_algebra_suite(n_alg_test, seed=seed + 9501)

    all_train = gsm_train + cd_train + alg_train
    rng = random.Random(seed)
    rng.shuffle(all_train)

    if bool(ds_cfg.get("curriculum_order", True)):
        # 3-stage curriculum: easy/medium problems early, interleaved full mix in the second half
        cutoff = len(all_train) // 2
        first_half = sorted(all_train[:cutoff], key=lambda p: p.difficulty)
        second_half = all_train[cutoff:]
        all_train = first_half + second_half

    all_test = gsm_test + cd_test + alg_test
    return all_train, all_test


def build_dpo_preference_splits(
    train_problems: list[ReasoningProblem],
    val_count: int = 200,
    seed: int = 42,
) -> tuple[list[PreferencePair], list[PreferencePair]]:
    """Construct `(train_pairs, val_pairs)` pairing gold `<think>...<answer>` chains vs realistic corruptions."""
    rng = random.Random(seed)
    all_pairs: list[PreferencePair] = []

    for idx, prob in enumerate(train_problems):
        chosen = f"<think>\n{prob.gold_cot}\n</think>\n<answer>{prob.gold_answer_str}</answer>"
        mode = idx % 4

        if prob.domain == "countdown" and len(prob.countdown_numbers) >= 3:
            nums_cd = list(prob.countdown_numbers)
            wrong_expr = " + ".join(str(x) for x in nums_cd)
            if abs(sum(nums_cd) - prob.target_value) < 1e-5:
                wrong_expr = f"({nums_cd[0]} * {nums_cd[1]}) - {nums_cd[2]}"
            if mode == 0:
                rejected = (
                    f"<think>\nLet me try adding the numbers directly: {wrong_expr}.\n</think>\n"
                    f"<answer>{wrong_expr}</answer>"
                )
            elif mode == 1:
                bad_reuse = f"({nums_cd[0]} * {nums_cd[0]}) + {nums_cd[1]} + {nums_cd[2]}"
                rejected = (
                    f"<think>\nMultiply {nums_cd[0]} by itself and add {nums_cd[1]}, {nums_cd[2]}.\n</think>\n"
                    f"<answer>{bad_reuse}</answer>"
                )
            elif mode == 2:
                rejected = f"I think the expression is roughly {wrong_expr} without checking."
            else:
                rejected = (
                    f"<think>\n{prob.gold_cot[:48]}... wait I am stuck.\n</think>\n"
                    f"<answer>{nums_cd[0]} + {nums_cd[1]}</answer>"
                )
        else:
            delta = rng.choice([-15, -7, -3, 4, 9, 18])
            wrong_num = int(round(prob.target_value)) + delta
            cot_lines = [ln for ln in prob.gold_cot.splitlines() if ln.strip()]
            prefix_cot = "\n".join(cot_lines[:-1]) if len(cot_lines) > 1 else "Let us compute step by step."

            if mode == 0:
                # Plausible CoT with final-step arithmetic slip
                rejected = (
                    f"<think>\n{prefix_cot}\nCombining the last step gives {wrong_num}.\n</think>\n"
                    f"<answer>{wrong_num}</answer>"
                )
            elif mode == 1:
                # Unverified guess lacking structured <think>/<answer> format
                rejected = f"The answer is probably {wrong_num}."
            elif mode == 2:
                # Sign / factor error with verbose repetitive tail
                rejected = (
                    f"<think>\n{prefix_cot}\nWait, multiplying instead of adding gives {wrong_num}. "
                    f"Yes, {wrong_num}, definitely {wrong_num}.\n</think>\n<answer>{wrong_num}</answer>"
                )
            else:
                # Correct reasoning but malformed missing <answer> tag
                rejected = f"<think>\n{prob.gold_cot}\n</think>\nFinal result = {wrong_num}"

        all_pairs.append(
            PreferencePair(
                pair_id=f"pref_{prob.problem_id}",
                domain=prob.domain,
                prompt=prob.prompt,
                chosen=chosen,
                rejected=rejected,
            )
        )

    rng.shuffle(all_pairs)
    actual_val = min(val_count, max(len(all_pairs) // 8, 1))
    val_pairs = all_pairs[:actual_val]
    tr_pairs = all_pairs[actual_val:]
    return tr_pairs, val_pairs


def _check_lenient_correctness(prob: ReasoningProblem, completion: str) -> bool:
    """Fair fallback check for untrained Base models that write answers without `<answer>` tags."""
    first_turn = completion.split("\nUser:", 1)[0]
    if prob.domain == "countdown":
        candidates = [ln.strip() for ln in first_turn.splitlines() if ln.strip()]
        for cand in reversed(candidates[-4:]):
            rhs = cand.split(":", 1)[-1].strip() if ":" in cand else cand
            valid, val, used_ints = eval_safe_expr(rhs)
            if valid and Counter(used_ints) == Counter(prob.countdown_numbers) and abs(val - prob.target_value) < 1e-5:
                return True
        return False

    nums = _NUMERIC_RE.findall(first_turn.replace(",", ""))
    if not nums:
        return False
    return abs(float(nums[-1]) - prob.target_value) < 1e-4


def is_genuine_cot_response(
    prob: ReasoningProblem,
    first_turn: str,
    think_match: re.Match[str] | None,
    has_ans: bool,
) -> tuple[bool, int]:
    """Detect genuine problem-grounded reasoning inside `<think>` vs. format Reward Hacking.

    Rejects:
    1. Solving math outside `<think>` and appending `<think> Step 1: ... </think>` right before `<answer>`.
    2. Verbatim placeholder copying (`"Step 1: ..."` or bare `"..."` with <2 computed numbers).
    3. Disconnected filler inside `<think>` that references none of the prompt's numbers.
    Returns `(is_genuine, leaked_prefix_chars)`.
    """
    if think_match is None or not has_ans:
        return False, len(first_turn.strip())
    prefix_before_think = first_turn[: think_match.start()].strip()
    leaked_chars = len(prefix_before_think)
    if leaked_chars > 14:
        return False, leaked_chars
    if think_match.end() > first_turn.rfind("<answer>"):
        return False, leaked_chars

    think_body = think_match.group(1).strip()
    if len(think_body) < 28 or "Step 1: ..." in think_body:
        return False, leaked_chars
    if not any(op in think_body for op in ("=", "+", "-", "*", "/", "\n")):
        return False, leaked_chars

    question_part = prob.prompt.split("User:", 1)[-1]
    prompt_nums = set(_NUMERIC_RE.findall(question_part.replace(",", "")))
    think_nums = _NUMERIC_RE.findall(think_body.replace(",", ""))
    if len(think_nums) < 2:
        return False, leaked_chars
    if prompt_nums and not (prompt_nums & set(think_nums)):
        return False, leaked_chars
    return True, leaked_chars


def verify_single_response_detailed(
    prob: ReasoningProblem,
    completion: str,
    reward_mode: str = "standard",
) -> tuple[float, bool, bool, bool, bool]:
    """Return `(shaped_reward, strict_correct, format_valid, lenient_correct, genuine_cot)`."""
    first_turn = completion.split("\nUser:", 1)[0]
    think_match = _THINK_SPAN_RE.search(first_turn)
    ans_matches = _ANSWER_SPAN_RE.findall(first_turn)

    think_body = think_match.group(1).strip() if think_match is not None else ""
    has_think = len(think_body) >= 8
    has_ans = len(ans_matches) >= 1
    format_ok = has_think and has_ans
    genuine_cot, leaked_chars = is_genuine_cot_response(prob, first_turn, think_match, has_ans)

    # 1. Compute strict_correct & lenient_correct identically regardless of training reward_mode
    strict_correct = False
    lenient_correct = False
    ans_body = ans_matches[-1].strip() if has_ans else ""

    if prob.domain == "countdown":
        if has_ans:
            valid, val, used_ints = eval_safe_expr(ans_body)
            if valid and Counter(used_ints) == Counter(prob.countdown_numbers) and abs(val - prob.target_value) < 1e-5:
                strict_correct = True
                lenient_correct = True
        if not strict_correct:
            lenient_correct = _check_lenient_correctness(prob, first_turn)
    else:
        if has_ans:
            nums = _NUMERIC_RE.findall(ans_body.replace(",", ""))
            if nums and abs(float(nums[-1]) - prob.target_value) < 1e-4:
                strict_correct = True
                lenient_correct = True
        if not strict_correct:
            lenient_correct = _check_lenient_correctness(prob, first_turn)

    # 2. Compute training reward according to `reward_mode`
    if reward_mode == "sparse_binary":
        return (1.0 if strict_correct else 0.0), strict_correct, format_ok, lenient_correct, genuine_cot

    if reward_mode == "anti_hack":
        reward = 0.0
        if genuine_cot:
            reward += 0.25
        elif has_think and leaked_chars > 14:
            # Explicitly penalize solving outside <think> and pasting a dummy <think> tag at the end
            reward -= 0.12
        elif think_match is not None and leaked_chars <= 14 and len(think_body) >= 24 and "Step 1: ..." not in think_body:
            reward += 0.10

        if not has_ans:
            if lenient_correct:
                return reward + 0.12, False, False, True, False
            return reward, False, False, False, False

        if len(ans_matches) == 1 and len(ans_body) <= 48:
            reward += 0.10
        elif len(ans_matches) > 1:
            reward -= 0.08

        if prob.domain == "countdown":
            if strict_correct:
                return reward + 1.0, True, format_ok, True, genuine_cot
            has_eq_sign = "=" in ans_body
            cand_expr = ans_body.split("=", 1)[0].strip() if has_eq_sign else ans_body
            eq_penalty = 0.65 if has_eq_sign else 1.0
            valid_c, val_c, used_c = eval_safe_expr(cand_expr)
            if valid_c and used_c:
                allowed = Counter(prob.countdown_numbers)
                used_cnt = Counter(used_c)
                if used_cnt == allowed:
                    prox = 0.28 * math.exp(-abs(val_c - prob.target_value) / 16.0)
                    exact_lhs = 0.35 if abs(val_c - prob.target_value) < 1e-5 else 0.0
                    reward += eq_penalty * (0.20 + prox + exact_lhs)
                elif all(used_cnt[k] <= allowed[k] for k in used_cnt):
                    overlap = sum(used_cnt.values()) / max(len(prob.countdown_numbers), 1)
                    prox = 0.12 * math.exp(-abs(val_c - prob.target_value) / 24.0)
                    reward += eq_penalty * (0.10 * overlap + prox)
            return reward, False, format_ok, lenient_correct, genuine_cot

        if strict_correct:
            return reward + 1.0, True, format_ok, True, genuine_cot
        if lenient_correct:
            return reward + 0.10, False, format_ok, True, genuine_cot
        return reward, False, format_ok, False, genuine_cot

    if reward_mode == "dense_shaped":
        reward = 0.0
        # Reward genuine multi-step scratchpad inside <think>...</think> preceding <answer>
        if len(think_body) >= 24 and has_ans and first_turn.find("</think>") < first_turn.rfind("<answer>"):
            reward += 0.22
            if "=" in think_body or "\n" in think_body:
                reward += 0.06
        elif has_think:
            reward += 0.08

        if not has_ans:
            if lenient_correct:
                return reward + 0.18, False, False, True, genuine_cot
            return reward, False, False, False, genuine_cot

        reward += 0.10
        if len(ans_matches) > 1:
            reward -= 0.06

        if prob.domain == "countdown":
            if strict_correct:
                return reward + 1.0, True, format_ok, True, genuine_cot
            has_eq_sign = "=" in ans_body
            cand_expr = ans_body.split("=", 1)[0].strip() if has_eq_sign else ans_body
            eq_penalty = 0.65 if has_eq_sign else 1.0
            valid_c, val_c, used_c = eval_safe_expr(cand_expr)
            if valid_c and used_c:
                allowed = Counter(prob.countdown_numbers)
                used_cnt = Counter(used_c)
                if used_cnt == allowed:
                    prox = 0.38 * math.exp(-abs(val_c - prob.target_value) / 18.0)
                    exact_lhs = 0.45 if abs(val_c - prob.target_value) < 1e-5 else 0.0
                    reward += eq_penalty * (0.24 + prox + exact_lhs)
                elif all(used_cnt[k] <= allowed[k] for k in used_cnt):
                    overlap = sum(used_cnt.values()) / max(len(prob.countdown_numbers), 1)
                    prox = 0.16 * math.exp(-abs(val_c - prob.target_value) / 25.0)
                    reward += eq_penalty * (0.10 * overlap + prox)
            return reward, False, format_ok, lenient_correct, genuine_cot

        if strict_correct:
            return reward + 1.0, True, format_ok, True, genuine_cot
        if lenient_correct:
            return reward + 0.20, False, format_ok, True, genuine_cot
        return reward, False, format_ok, False, genuine_cot

    # Default `reward_mode == "standard"` (exact match with baseline run)
    reward = 0.0
    if has_think:
        reward += 0.08
    if not has_ans:
        if lenient_correct:
            return reward + 0.15, False, False, True, genuine_cot
        digit_bonus = 0.005 * min(sum(ch.isdigit() for ch in first_turn), 4)
        return reward + digit_bonus, False, False, False, genuine_cot

    reward += 0.12
    if len(ans_matches) > 1:
        reward -= 0.05

    if prob.domain == "countdown":
        valid, val, used_ints = eval_safe_expr(ans_body)
        if valid:
            reward += 0.10
            if Counter(used_ints) == Counter(prob.countdown_numbers):
                reward += 0.20
                if strict_correct:
                    return reward + 1.0, True, format_ok, True, genuine_cot
                dist = abs(val - prob.target_value)
                if dist <= 10.0:
                    reward += 0.10 * (1.0 - dist / 10.0)
        return reward, False, format_ok, lenient_correct, genuine_cot

    if strict_correct:
        return reward + 1.0, True, format_ok, True, genuine_cot
    return reward, False, format_ok, lenient_correct, genuine_cot


def verify_single_response(
    prob: ReasoningProblem,
    completion: str,
    reward_mode: str = "standard",
) -> tuple[float, bool, bool, bool]:
    """Backwards-compatible 4-tuple wrapper `(shaped_reward, strict_correct, format_valid, lenient_correct)`."""
    r, exact, fmt, len_ok, _ = verify_single_response_detailed(prob, completion, reward_mode=reward_mode)
    return r, exact, fmt, len_ok


def score_reasoning_batch(
    problems: list[ReasoningProblem],
    completions: list[str],
    group_size: int = 1,
    reward_mode: str = "standard",
) -> VerificationOutcome:
    """Batch verifier returning shaped rewards, strict `<answer>` accuracy, format rate, lenient acc & genuine CoT."""
    assert len(completions) == len(problems) * group_size, (
        f"Expected {len(problems) * group_size} completions, got {len(completions)}"
    )
    assert reward_mode in {"standard", "sparse_binary", "dense_shaped", "anti_hack"}, (
        f"Unknown reward_mode: {reward_mode}"
    )
    rewards: list[float] = []
    accs: list[float] = []
    formats: list[float] = []
    lenients: list[float] = []
    genuines: list[float] = []

    for idx, comp in enumerate(completions):
        prob = problems[idx // group_size]
        r, exact, fmt, len_ok, gen_ok = verify_single_response_detailed(
            prob, comp, reward_mode=reward_mode
        )
        rewards.append(r)
        accs.append(1.0 if exact else 0.0)
        formats.append(1.0 if fmt else 0.0)
        lenients.append(1.0 if len_ok else 0.0)
        genuines.append(1.0 if gen_ok else 0.0)

    return VerificationOutcome(
        rewards=torch.tensor(rewards, dtype=torch.float32),
        accuracies=torch.tensor(accs, dtype=torch.float32),
        format_valid=torch.tensor(formats, dtype=torch.float32),
        lenient_accuracies=torch.tensor(lenients, dtype=torch.float32),
        genuine_cot=torch.tensor(genuines, dtype=torch.float32),
    )
