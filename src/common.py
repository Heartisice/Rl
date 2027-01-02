"""Shared CausalLM loader, chunked log-probability utilities, batched rollout, and toy datasets."""

from __future__ import annotations

from dataclasses import dataclass
import re
import time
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

from src.fused_ops import extract_causal_backbone_and_head, fused_linear_logprobs
from src.tracker import build_answer_stopping_criteria, detect_ngram_loop_cutoff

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
    completion_mask: torch.Tensor  # [N, C] (1.0 on valid generated tokens up to </answer>/EOS/loop)
    prompt_len: int
    completions: list[str]
    num_generated_tokens: int
    rollout_latency_s: float = 0.0
    loop_truncated_count: int = 0
    kv_tokens_reused: int = 0
    mean_fork_entropy: float = 0.0


class TinyByteTokenizer:
    """Zero-download byte-level tokenizer for instant local `--synthetic-tiny` CPU debugging."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.padding_side = "left"

    def encode_single(self, text: str, max_length: int) -> list[int]:
        return [(ord(ch) % (self.vocab_size - 4)) + 4 for ch in text[:max_length]]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self.encode_single(text, 512)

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

    def batch_decode(
        self, token_ids: torch.Tensor | list[list[int]], skip_special_tokens: bool = True
    ) -> list[str]:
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
    """Select CUDA/CPU device and safe training dtype (bf16 on Ampere+/Ada, fp32 on T4/CPU)."""
    if not torch.cuda.is_available():
        return "cpu", torch.float32
    if dtype_name in {"bf16", "bfloat16"} and torch.cuda.is_bf16_supported():
        return "cuda", torch.bfloat16
    if dtype_name in {"fp16", "float16"}:
        return "cuda", torch.float16
    return "cuda", torch.float32


def load_model_and_tokenizer(
    model_cfg: dict[str, Any],
    synthetic_tiny: bool = False,
) -> tuple[PreTrainedModel, Any, str]:
    """Load target CausalLM (`Qwen2.5-3B-Instruct` on A100 or `0.5B` / tiny 2-layer for tutorials)."""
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

    attn_impl = str(model_cfg.get("attn_implementation", "sdpa"))
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        cache_dir=cache_dir,
        torch_dtype=dtype,
        attn_implementation=attn_impl,
    ).to(device)
    return model, tokenizer, device


def compute_completion_logprobs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_len: int,
    chunk_size: int = 0,
    logprob_mode: str = "chunked_ce",
    tile_tokens: int = 256,
) -> torch.Tensor:
    """Compute per-token completion logprobs `log pi(a_t | s_t)` (`[N, C]`) across 3 memory modes.

    - `chunked_ce`: Micro-chunked `model(...).logits` + `-F.cross_entropy`.
    - `fused_tiled` / `fused_triton`: Unwraps `(backbone, lm_head)`, slices ONLY completion hidden
      states `[chunk, C, D]` (skipping prompt `lm_head` projection), and runs tiled online-softmax
      gather (`Triton` kernel on CUDA when `fused_triton`, saving >2 GB peak logits VRAM).
    """
    assert logprob_mode in {"chunked_ce", "fused_tiled", "fused_triton"}, (
        f"Unknown logprob_mode: {logprob_mode}"
    )
    total_rows, total_len = input_ids.shape
    comp_len = total_len - prompt_len
    assert comp_len > 0, f"total_len ({total_len}) must exceed prompt_len ({prompt_len})"

    step = total_rows if chunk_size <= 0 else chunk_size
    out_chunks: list[torch.Tensor] = []

    if logprob_mode in {"fused_tiled", "fused_triton"}:
        backbone, lm_head = extract_causal_backbone_and_head(model)
        use_triton = logprob_mode == "fused_triton"
        for start in range(0, total_rows, step):
            end = min(start + step, total_rows)
            b_out = backbone(
                input_ids=input_ids[start:end],
                attention_mask=attention_mask[start:end],
                use_cache=False,
            )
            comp_hidden = b_out.last_hidden_state[:, prompt_len - 1 : total_len - 1, :]
            targets = input_ids[start:end, prompt_len:total_len]
            lp_chunk = fused_linear_logprobs(
                comp_hidden,
                lm_head.weight,
                targets,
                bias=lm_head.bias,
                tile_tokens=tile_tokens,
                use_triton=use_triton,
            )
            out_chunks.append(lp_chunk)
        return torch.cat(out_chunks, dim=0)

    for start in range(0, total_rows, step):
        end = min(start + step, total_rows)
        logits = model(
            input_ids=input_ids[start:end],
            attention_mask=attention_mask[start:end],
            use_cache=False,
        ).logits
        comp_logits = logits[:, prompt_len - 1 : total_len - 1, :]
        targets = input_ids[start:end, prompt_len:total_len]
        flat_nll = F.cross_entropy(
            comp_logits.reshape(-1, comp_logits.shape[-1]),
            targets.reshape(-1),
            reduction="none",
        )
        out_chunks.append((-flat_nll.to(torch.float32)).view(end - start, comp_len))
    return torch.cat(out_chunks, dim=0)


def _find_subseq_end(seq: list[int], sub: list[int]) -> int | None:
    """Return end index (inclusive + 1) of first occurrence of `sub` inside `seq`, or `None`."""
    if not sub or len(seq) < len(sub):
        return None
    limit = len(seq) - len(sub)
    for i in range(limit + 1):
        if seq[i : i + len(sub)] == sub:
            return i + len(sub)
    return None


@torch.no_grad()
def sample_rollouts(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: list[str],
    max_prompt_len: int = 128,
    max_new_tokens: int = 64,
    temperature: float = 0.8,
    top_p: float = 0.95,
    group_size: int = 1,
    gen_batch_size: int = 32,
    stop_on_answer_tag: bool = True,
    stop_on_loop: bool = False,
) -> RolloutSamples:
    """Generate `group_size` completions per prompt in GPU-friendly sub-batches with `</answer>` & n-gram loop early stop."""
    assert prompts and group_size >= 1
    t_roll0 = time.perf_counter()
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
    total_n, prompt_len = prompt_ids.shape
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id

    close_tag_ids: list[int] = []
    if stop_on_answer_tag:
        close_tag_ids = (
            tokenizer.encode_single("</answer>", 16)
            if hasattr(tokenizer, "encode_single")
            else tokenizer.encode("</answer>", add_special_tokens=False)
        )

    sub_seqs: list[torch.Tensor] = []
    max_comp_len = 1
    for start in range(0, total_n, max(gen_batch_size, 1)):
        end = min(start + max(gen_batch_size, 1), total_n)
        stop_crit = (
            build_answer_stopping_criteria(tokenizer, prompt_len=prompt_len, stop_on_loop=stop_on_loop)
            if (stop_on_answer_tag or stop_on_loop)
            else None
        )
        out_seq = model.generate(
            input_ids=prompt_ids[start:end],
            attention_mask=prompt_mask[start:end],
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0.0,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
            stopping_criteria=stop_crit,
            use_cache=True,
        )
        comp_part = out_seq[:, prompt_len:]
        max_comp_len = max(max_comp_len, comp_part.shape[1])
        sub_seqs.append(comp_part)

    # Right-pad variable-length sub-batch completions to `max_comp_len` and mask strictly after </answer> or EOS
    comp_ids = torch.full((total_n, max_comp_len), pad_id, dtype=torch.long, device=device)
    comp_mask = torch.zeros((total_n, max_comp_len), dtype=torch.float32, device=device)

    row_cursor = 0
    loop_trunc_cnt = 0
    for part in sub_seqs:
        rows_k, len_k = part.shape
        comp_ids[row_cursor : row_cursor + rows_k, :len_k] = part
        for local_i in range(rows_k):
            row_list = part[local_i].tolist()
            valid_len = len_k
            if eos_id is not None and eos_id != pad_id and eos_id in row_list:
                valid_len = min(valid_len, row_list.index(eos_id) + 1)
            if close_tag_ids:
                tag_end = _find_subseq_end(row_list[:valid_len], close_tag_ids)
                if tag_end is not None:
                    valid_len = min(valid_len, tag_end)
            if stop_on_loop:
                loop_cut = detect_ngram_loop_cutoff(row_list[:valid_len])
                if loop_cut is not None and loop_cut < valid_len:
                    valid_len = loop_cut
                    loop_trunc_cnt += 1
            # Strip trailing pad tokens if eos_id == pad_id
            while valid_len > 1 and row_list[valid_len - 1] == pad_id:
                valid_len -= 1
            valid_len = max(valid_len, 1)
            comp_mask[row_cursor + local_i, :valid_len] = 1.0
            if valid_len < len_k:
                comp_ids[row_cursor + local_i, valid_len:len_k] = pad_id
        row_cursor += rows_k

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    rollout_dt = time.perf_counter() - t_roll0

    full_ids = torch.cat([prompt_ids, comp_ids], dim=1)
    full_mask = torch.cat([prompt_mask, comp_mask.to(prompt_mask.dtype)], dim=1)
    completions = tokenizer.batch_decode(comp_ids, skip_special_tokens=True)
    completions = [
        (t.split("</answer>", 1)[0] + "</answer>") if "</answer>" in t else t for t in completions
    ]
    num_gen_tokens = int(comp_mask.sum().item())

    if was_training:
        model.train()
    return RolloutSamples(
        input_ids=full_ids,
        attention_mask=full_mask,
        completion_mask=comp_mask,
        prompt_len=prompt_len,
        completions=completions,
        num_generated_tokens=num_gen_tokens,
        rollout_latency_s=round(rollout_dt, 3),
        loop_truncated_count=loop_trunc_cnt,
    )


def get_toy_preference_dataset() -> list[PreferenceExample]:
    """Built-in preference pairs `(prompt, chosen, rejected)` for fast tutorial runs."""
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
    """Deterministic arithmetic RL tasks for fast tutorial PPO & GRPO runs."""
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


def score_math_completions(
    tasks: list[MathPromptTask], completions: list[str], group_size: int = 1
) -> torch.Tensor:
    """Rule-based verifiable reward for tutorial arithmetic tasks."""
    assert len(completions) == len(tasks) * group_size
    rewards: list[float] = []
    for idx, text in enumerate(completions):
        target = tasks[idx // group_size].answer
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
