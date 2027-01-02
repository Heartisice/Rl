"""LR schedules, LoRA helpers, `</answer>` stopping criteria, and SwanLab/JSON experiment tracker."""

from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from transformers import StoppingCriteria, StoppingCriteriaList


def detect_ngram_loop_cutoff(
    token_ids: list[int],
    ngram_size: int = 5,
    max_repeats: int = 3,
    tail_window: int = 40,
) -> int | None:
    """Return earliest cutoff token index if `token_ids` enters a repetitive n-gram degeneration loop."""
    n = len(token_ids)
    if n < ngram_size * max_repeats:
        return None
    start_scan = max(0, n - tail_window)
    counts: dict[tuple[int, ...], int] = {}
    for pos in range(start_scan, n - ngram_size + 1):
        gram = tuple(token_ids[pos : pos + ngram_size])
        c = counts.get(gram, 0) + 1
        counts[gram] = c
        if c >= max_repeats:
            return pos + ngram_size
    return None


class AnswerTagStoppingCriteria(StoppingCriteria):
    """Stop batched generation early once every sequence has emitted `</answer>`, `\nUser:`, `eos`, or an n-gram loop."""

    def __init__(
        self,
        prompt_len: int,
        stop_seqs: list[list[int]],
        eos_token_id: int | None,
        stop_on_loop: bool = False,
    ) -> None:
        super().__init__()
        self.prompt_len = prompt_len
        self.stop_seqs = [s for s in stop_seqs if s]
        self.eos_token_id = eos_token_id
        self.stop_on_loop = stop_on_loop

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        gen_len = input_ids.shape[1] - self.prompt_len
        if gen_len < 2:
            return False

        for row in input_ids:
            gen_slice = row[self.prompt_len :].tolist()
            if self.eos_token_id is not None and self.eos_token_id in gen_slice:
                continue
            if any(self._contains_subseq(gen_slice, seq) for seq in self.stop_seqs):
                continue
            if self.stop_on_loop and detect_ngram_loop_cutoff(gen_slice) is not None:
                continue
            return False
        return True

    @staticmethod
    def _contains_subseq(seq: list[int], sub: list[int]) -> bool:
        limit = len(seq) - len(sub)
        for i in range(max(limit + 1, 0)):
            if seq[i : i + len(sub)] == sub:
                return True
        return False


def build_answer_stopping_criteria(
    tokenizer: Any,
    prompt_len: int,
    stop_on_loop: bool = False,
) -> StoppingCriteriaList | None:
    """Create a `StoppingCriteriaList` halting generation once `</answer>`, `\nUser:`, or an n-gram loop is emitted."""
    stop_strings = ("</answer>", "\nUser:")
    stop_seqs: list[list[int]] = []
    for s in stop_strings:
        if hasattr(tokenizer, "encode_single"):
            ids = tokenizer.encode_single(s, 16)
        elif hasattr(tokenizer, "encode"):
            ids = tokenizer.encode(s, add_special_tokens=False)
        else:
            ids = []
        if ids:
            stop_seqs.append(ids)
    if not stop_seqs and not stop_on_loop:
        return None
    return StoppingCriteriaList(
        [
            AnswerTagStoppingCriteria(
                prompt_len,
                stop_seqs,
                getattr(tokenizer, "eos_token_id", None),
                stop_on_loop=stop_on_loop,
            )
        ]
    )


def build_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float = 0.08,
    min_lr_ratio: float = 0.10,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup followed by cosine decay down to `min_lr_ratio * base_lr`."""
    warmup_steps = max(int(round(total_steps * warmup_ratio)), 1) if total_steps > 1 else 0

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step + 1) / float(max(warmup_steps, 1))
        progress = float(current_step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def maybe_apply_lora(
    model: nn.Module,
    lora_cfg: dict[str, Any] | None,
    init_adapter_path: str | Path | None = None,
    relay_mode: str = "merge",
) -> tuple[nn.Module, bool]:
    """Wrap CausalLM with 7-module PEFT LoRA; supports both `merge` and lossless `dual_adapter` Stage-1 relay."""
    if not lora_cfg or not bool(lora_cfg.get("enabled", False)):
        return model, False
    assert importlib.util.find_spec("peft") is not None, (
        "LoRA is enabled in config but `peft` is not installed (`pip install peft`)."
    )
    assert relay_mode in {"merge", "dual_adapter"}, f"Unknown relay_mode: {relay_mode}"
    from peft import LoraConfig, PeftModel, get_peft_model

    use_grad_ckpt = bool(lora_cfg.get("gradient_checkpointing", False))

    if init_adapter_path is not None and relay_mode == "dual_adapter":
        adapter_dir = Path(init_adapter_path)
        assert adapter_dir.is_dir(), f"Stage-1 init_lora_path directory does not exist: {adapter_dir}"
        if use_grad_ckpt and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
        print(
            f"[LoRA Lossless Dual-Adapter Relay] Loading trainable FP32 'default' + frozen 'ref_stage1' from {adapter_dir} (0% BF16 merge loss!)...",
            flush=True,
        )
        wrapped = PeftModel.from_pretrained(
            model, str(adapter_dir), adapter_name="default", is_trainable=True
        )
        wrapped.load_adapter(str(adapter_dir), adapter_name="ref_stage1", is_trainable=False)
        wrapped.set_adapter("default")
        for name, param in wrapped.named_parameters():
            if ".default." in name:
                param.requires_grad_(True)
            elif ".ref_stage1." in name:
                param.requires_grad_(False)
        setattr(wrapped, "_has_dual_ref_adapter", True)
        trainable = sum(p.numel() for p in wrapped.parameters() if p.requires_grad)
        total = sum(p.numel() for p in wrapped.parameters())
        print(
            f"[LoRA Dual-Adapter] Trainable parameters ('default'): {trainable:,} / {total:,} ({100.0 * trainable / total:.2f}%)",
            flush=True,
        )
        return wrapped, True

    if init_adapter_path is not None:
        adapter_dir = Path(init_adapter_path)
        assert adapter_dir.is_dir(), f"Stage-1 init_lora_path directory does not exist: {adapter_dir}"
        print(
            f"[LoRA Relay] Merging Stage-1 Cold-Start adapter from {adapter_dir} into backbone (zero-extra-VRAM ref)...",
            flush=True,
        )
        merged_peft = PeftModel.from_pretrained(model, str(adapter_dir))
        model = merged_peft.merge_and_unload()
        model.__dict__.pop("peft_config", None)
        if hasattr(model, "_hf_peft_config_loaded"):
            setattr(model, "_hf_peft_config_loaded", False)

    if use_grad_ckpt and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    peft_config = LoraConfig(
        r=int(lora_cfg.get("r", 32)),
        lora_alpha=int(lora_cfg.get("alpha", 64)),
        lora_dropout=float(lora_cfg.get("dropout", 0.05)),
        target_modules=list(
            lora_cfg.get(
                "target_modules",
                ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            )
        ),
        task_type="CAUSAL_LM",
    )
    wrapped = get_peft_model(model, peft_config)
    setattr(wrapped, "_has_dual_ref_adapter", False)
    trainable = sum(p.numel() for p in wrapped.parameters() if p.requires_grad)
    total = sum(p.numel() for p in wrapped.parameters())
    print(
        f"[LoRA] Trainable parameters: {trainable:,} / {total:,} ({100.0 * trainable / total:.2f}%)",
        flush=True,
    )
    return wrapped, True


def current_gpu_mem_mb() -> tuple[float, float]:
    """Return `(pytorch_peak_mb, global_device_used_mb)`."""
    if not torch.cuda.is_available():
        return 0.0, 0.0
    peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    free_b, total_b = torch.cuda.mem_get_info()
    used_mb = (total_b - free_b) / (1024.0 * 1024.0)
    return round(peak_mb, 1), round(used_mb, 1)


class ExperimentTracker:
    """Unified metrics & sample logger supporting SwanLab (`cloud` or `local` syncable) + JSON."""

    def __init__(
        self,
        project: str,
        run_name: str,
        config: dict[str, Any],
        output_dir: Path,
        enable_swanlab: bool = True,
        swanlog_dir: Path | None = None,
    ) -> None:
        self.project = project
        self.run_name = run_name
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.history: list[dict[str, Any]] = []
        self.eval_history: list[dict[str, Any]] = []

        self._swanlab = None
        self._run = None
        self.swanlab_mode = "disabled"
        self.dashboard_url: str | None = None

        has_pkg = importlib.util.find_spec("swanlab") is not None
        api_key = os.environ.get("SWANLAB_API_KEY", "").strip()
        if enable_swanlab and has_pkg:
            import swanlab

            self._swanlab = swanlab
            logdir = str((swanlog_dir or (output_dir / "swanlog")).resolve())
            if api_key:
                swanlab.login(api_key=api_key)
                self.swanlab_mode = "cloud"
                self._run = swanlab.init(
                    project=project,
                    experiment_name=run_name,
                    config=config,
                    logdir=logdir,
                    mode="cloud",
                    public=True,
                )
                self.dashboard_url = getattr(self._run, "url", None)
                print(
                    f"[SwanLab Cloud] Live run={run_name} | URL: {self.dashboard_url}",
                    flush=True,
                )
            else:
                self.swanlab_mode = "local"
                self._run = swanlab.init(
                    project=project,
                    experiment_name=run_name,
                    config=config,
                    logdir=logdir,
                    mode="local",
                )
                print(
                    f"[SwanLab Local] Recording full run logs at {logdir} (ready for `swanlab sync`)",
                    flush=True,
                )

    def log_metrics(self, metrics: dict[str, float], step: int, is_eval: bool = False) -> None:
        rec = {"step": step, **metrics}
        if is_eval:
            self.eval_history.append(rec)
        else:
            self.history.append(rec)
        if self._run is not None and self._swanlab is not None:
            self._swanlab.log(metrics, step=step)

    def log_text_sample(self, key: str, prompt: str, completion: str, reward: float, step: int) -> None:
        if self._run is not None and self._swanlab is not None and hasattr(self._swanlab, "Text"):
            preview = f"[Reward={reward:.2f}]\nPROMPT: {prompt[-260:]}\n---\nRESPONSE: {completion[:600]}"
            self._swanlab.log({key: self._swanlab.Text(preview)}, step=step)

    def save_and_close(self, filename: str, extra: dict[str, Any] | None = None) -> Path:
        payload: dict[str, Any] = {
            "run_name": self.run_name,
            "swanlab_mode": self.swanlab_mode,
            "dashboard_url": self.dashboard_url,
            "train_history": self.history,
            "eval_history": self.eval_history,
        }
        if extra:
            payload.update(extra)
        out_file = self.output_dir / filename
        out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        if self._run is not None:
            self._run.finish()
        return out_file
