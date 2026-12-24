"""Shared small-model loader, log-probability utilities, and built-in toy alignment datasets."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

import torch
import torch.nn.functional as F
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BatchEncoding,
    PreTrainedModel,
    Qwen2Config,
    Qwen2ForCausalLM,
)

_ANS_RE = re.compile(r"<answer>\s*([-+]?\d+)\s*</answer>")


@dataclass
class PreferenceExample:
    prompt: str
    chosen: str
    rejected: str


@dataclass
class MathPromptTask:
    prompt: str
    answer: int


@dataclass
class RolloutSamples:
    input_ids: torch.Tensor        # [N, P + C]
    attention_mask: torch.Tensor   # [N, P + C]
    completion_mask: torch.Tensor  # [N, C] (1.0 on valid generated tokens, 0.0 after EOS/pad)
    prompt_len: int
    completions: list[str]


class TinyByteTokenizer:
    """Zero-download byte-level tokenizer for instant local `--synthetic-tiny` CPU debugging."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.padding_side = "left"

    def encode_single(self, text: str, max_length: int) -> list[int]:
        return [(ord(ch) % (self.vocab_size - 4)) + 4 for ch in text[:max_length]]

    def __call__(
        self,
        texts: list[str],
        return_tensors: str = "pt",
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 128,
    ) -> BatchEncoding:
        assert return_tensors == "pt"
        rows = [self.encode_single(t, max_length) for t in texts]
        max_l = max((len(r) for r in rows), default=1)
        ids = torch.full((len(texts), max_l), self.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(texts), max_l), dtype=torch.long)
        for i, row in enumerate(rows):
            if self.padding_side == "left":
                start = max_l - len(row)
                ids[i, start:] = torch.tensor(row, dtype=torch.long)
                mask[i, start:] = 1
            else:
                ids[i, : len(row)] = torch.tensor(row, dtype=torch.long)
                mask[i, : len(row)] = 1
        return BatchEncoding({"input_ids": ids, "attention_mask": mask})

    def batch_decode(self, token_ids: torch.Tensor | list[list[int]], skip_special_tokens: bool = True) -> list[str]:
        rows = token_ids.tolist() if isinstance(token_ids, torch.Tensor) else token_ids
        texts: list[str] = []
        for row in rows:
            chars = [
                chr(32 + ((tid - 4) % 95))
                for tid in row
                if (not skip_special_tokens or tid >= 4)
            ]
            texts.append("".join(chars))
        return texts


def resolve_device_and_dtype(dtype_name: str = "bf16") -> tuple[str, torch.dtype]:
    """Select CUDA/CPU device and safe training dtype (uses bf16 on Ampere+/Ada, fp32 on T4/CPU)."""
    if not torch.cuda.is_available():
        return "cpu", torch.float32
    if dtype_name in {"bf16", "bfloat16"} and torch.cuda.is_bf16_supported():
        return "cuda", torch.bfloat16
    return "cuda", torch.float32


def load_model_and_tokenizer(
    model_cfg: dict[str, Any],
    synthetic_tiny: bool = False,
) -> tuple[PreTrainedModel, Any, str]:
    """Load `Qwen/Qwen2.5-0.5B-Instruct` (or a tiny 2-layer Qwen2 model when `synthetic_tiny=True`)."""
    device, dtype = resolve_device_and_dtype(str(model_cfg.get("dtype", "bf16")))
    if synthetic_tiny:
        torch.manual_seed(42)
        cfg = Qwen2Config(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=512,
        )
        model = Qwen2ForCausalLM(cfg).to(device=device, dtype=dtype)
        return model, TinyByteTokenizer(vocab_size=256), device

    model_name = str(model_cfg.get("model_name_or_path", "Qwen/Qwen2.5-0.5B-Instruct"))
    cache_dir = model_cfg.get("cache_dir")
    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        cache_dir=cache_dir,
        torch_dtype=dtype,
    ).to(device)
    return model, tokenizer, device


def compute_completion_logprobs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_len: int,
) -> torch.Tensor:
    """Compute per-token log-probabilities `log pi(a_t | s_t)` of shape `[N, C]` for completions.

    Key Autoregressive Alignment:
    Position `t - 1` of `logits` predicts token `input_ids[:, t]`.
    Therefore `logits[:, prompt_len - 1 : total_len - 1, :]` aligns 1-to-1 with
    completion target tokens `input_ids[:, prompt_len : total_len]`.
    """
    total_len = input_ids.shape[1]
    assert total_len > prompt_len, f"total_len ({total_len}) must exceed prompt_len ({prompt_len})"

    logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
    comp_logits = logits[:, prompt_len - 1 : total_len - 1, :].to(torch.float32)
    targets = input_ids[:, prompt_len:total_len]

    log_probs_all = F.log_softmax(comp_logits, dim=-1)
    token_logprobs = log_probs_all.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    return token_logprobs


@torch.no_grad()
def sample_rollouts(
    model: PreTrainedModel,
    tokenizer: Any,
    prompts: list[str],
    max_prompt_len: int = 128,
    max_new_tokens: int = 64,
    temperature: float = 0.8,
    group_size: int = 1,
) -> RolloutSamples:
    """Generate `group_size` completions per prompt and build clean `[N, C]` completion masks."""
    assert prompts and group_size >= 1
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device

    prev_side = getattr(tokenizer, "padding_side", "left")
    tokenizer.padding_side = "left"
    enc = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_prompt_len,
    ).to(device)
    tokenizer.padding_side = prev_side

    prompt_ids = enc["input_ids"].repeat_interleave(group_size, dim=0)
    prompt_mask = enc["attention_mask"].repeat_interleave(group_size, dim=0)
    prompt_len = prompt_ids.shape[1]

    sequences = model.generate(
        input_ids=prompt_ids,
        attention_mask=prompt_mask,
        max_new_tokens=max_new_tokens,
        do_sample=temperature > 0.0,
        temperature=temperature,
        top_p=0.95,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
    )
    comp_ids = sequences[:, prompt_len:]

    # Mask valid tokens up to (and including) the first EOS token
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    if eos_id is not None and eos_id != pad_id:
        is_eos = (comp_ids == eos_id).to(torch.long)
        # Tokens strictly before first EOS have cumsum == 0; first EOS itself is also valid
        before_or_at_eos = (is_eos.cumsum(dim=1) - is_eos) == 0
        not_pad = comp_ids != pad_id
        comp_mask = (before_or_at_eos & not_pad).to(torch.float32)
    else:
        comp_mask = (comp_ids != pad_id).to(torch.float32)

    # Guarantee at least 1 valid token per row to avoid 0/0 division in degenerate cases
    empty_rows = comp_mask.sum(dim=1) == 0
    if bool(empty_rows.any().item()):
        comp_mask[empty_rows, 0] = 1.0

    full_mask = torch.cat([prompt_mask, comp_mask.to(prompt_mask.dtype)], dim=1)
    completions = tokenizer.batch_decode(comp_ids, skip_special_tokens=True)

    if was_training:
        model.train()
    return RolloutSamples(
        input_ids=sequences,
        attention_mask=full_mask,
        completion_mask=comp_mask,
        prompt_len=prompt_len,
        completions=completions,
    )


def get_toy_preference_dataset() -> list[PreferenceExample]:
    """Built-in preference pairs `(prompt, chosen, rejected)` teaching concise `<answer>` reasoning."""
    raw_items = [
        ("Compute 12 + 15.", "Step 1: 12 + 15 = 27. <answer>27</answer>", "I think maybe 26 or 28??"),
        ("Compute 9 * 6.", "Step 1: 9 * 6 = 54. <answer>54</answer>", "9 times 6 is 45."),
        ("Compute 30 - 14.", "Step 1: 30 - 14 = 16. <answer>16</answer>", "Let me guess, 24!"),
        ("Compute 7 * 8.", "Step 1: 7 * 8 = 56. <answer>56</answer>", "7 + 8 = 15 so 15."),
        ("Compute 25 + 37.", "Step 1: 25 + 37 = 62. <answer>62</answer>", "Um, around 52 probably."),
        ("Compute 48 / 6.", "Step 1: 48 / 6 = 8. <answer>8</answer>", "48 divided by 6 is 9."),
        ("Compute 14 + 29.", "Step 1: 14 + 29 = 43. <answer>43</answer>", "No idea, maybe 33."),
        ("Compute 11 * 5.", "Step 1: 11 * 5 = 55. <answer>55</answer>", "11 * 5 = 505."),
    ]
    return [
        PreferenceExample(
            prompt=f"Solve concisely and wrap final integer in <answer>...</answer>: {q}\nAnswer: ",
            chosen=w,
            rejected=l,
        )
        for q, w, l in raw_items
    ]


def get_toy_math_tasks(batch_size: int, step_idx: int) -> list[MathPromptTask]:
    """Deterministic arithmetic RL tasks for PPO & GRPO online training."""
    tasks: list[MathPromptTask] = []
    for i in range(batch_size):
        k = step_idx * batch_size + i
        a = 5 + (k * 3) % 17
        b = 4 + (k * 5) % 13
        ans = a + b
        prompt = (
            "Calculate the sum step by step and put the final integer inside "
            f"<answer>...</answer>: What is {a} + {b}?\nAnswer: "
        )
        tasks.append(MathPromptTask(prompt=prompt, answer=ans))
    return tasks


def score_math_completions(tasks: list[MathPromptTask], completions: list[str], group_size: int = 1) -> torch.Tensor:
    """Rule-based verifiable reward: format/digit shaping + `+1.0` for exact integer answer."""
    assert len(completions) == len(tasks) * group_size
    rewards: list[float] = []
    for idx, text in enumerate(completions):
        target = tasks[idx // group_size].answer
        # Small digit-presence shaping ensures non-zero reward variance even on untrained tiny models
        digit_count = sum(ch.isdigit() for ch in text)
        score = 0.01 * min(digit_count, 5)
        if "<answer>" in text and "</answer>" in text:
            score += 0.1
        match = _ANS_RE.search(text)
        if match is not None:
            score += 0.1
            if int(match.group(1)) == target:
                score += 1.0
        rewards.append(score)
    return torch.tensor(rewards, dtype=torch.float32)
