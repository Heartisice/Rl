"""Stage-Checkpointed Industrial Benchmark Campaign Runner & Before-vs-After Report Compiler.

Executes individual stages (`base_eval`, `dpo`, `ppo`, `grpo`, `report`) or `all` on a pure
pretrained Base model (`Qwen/Qwen2.5-3B`), recording both quantitative `Pass@1` gains (strict
`<answer>` + lenient extracted-number baseline) and side-by-side Before-vs-After qualitative
reasoning outputs across unseen GSM8K, Countdown, and Multi-Step Algebra problems.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import torch
import yaml

from src.common import load_model_and_tokenizer
from src.datasets_industrial import build_reasoning_splits
from src.dpo import run_dpo
from src.evaluator import evaluate_reasoning_suite
from src.grpo import run_grpo
from src.ppo import run_ppo


def run_base_eval(cfg: dict[str, Any], out_dir: Path, synthetic_tiny: bool = False) -> Path:
    """Evaluate untrained pure Base model zero-shot `Pass@1` BEFORE any post-training."""
    model_cfg = cfg["model"]
    eval_cfg = cfg.get("evaluation", {})
    _, test_problems = build_reasoning_splits(
        cfg["dataset"], cache_dir=model_cfg.get("cache_dir"), synthetic_tiny=synthetic_tiny
    )
    model, tokenizer, device = load_model_and_tokenizer(model_cfg, synthetic_tiny=synthetic_tiny)
    print(
        f"=== Running Pre-Training Zero-Shot Base Evaluation ({len(test_problems)} unseen test problems, device={device}) ===",
        flush=True,
    )
    res = evaluate_reasoning_suite(
        model,
        tokenizer,
        test_problems,
        eval_batch_size=int(eval_cfg.get("eval_batch_size", 32)),
        max_prompt_len=int(eval_cfg.get("max_prompt_len", 224)),
        max_new_tokens=int(eval_cfg.get("max_new_tokens", 256)),
    )
    m = res["metrics"]
    print(
        f"[Untrained Base Model] strict_pass@1={m['eval/overall_pass_at_1']:.2%} | "
        f"lenient_pass@1={m.get('eval/lenient_pass_at_1', 0.0):.2%} | "
        f"gsm8k={m.get('eval/gsm8k_pass_at_1', 0.0):.2%} | "
        f"countdown={m.get('eval/countdown_pass_at_1', 0.0):.2%} | "
        f"algebra={m.get('eval/algebra_pass_at_1', 0.0):.2%} | "
        f"format={m['eval/format_compliance']:.2%}",
        flush=True,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "base_eval.json"
    out_file.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_file


def compile_markdown_report(cfg: dict[str, Any], out_dir: Path, report_path: Path) -> Path:
    """Compile Before-vs-After quantitative tables, progression curves, and qualitative reasoning showcase."""
    base_data = json.loads((out_dir / "base_eval.json").read_text(encoding="utf-8")) if (out_dir / "base_eval.json").exists() else {}
    dpo_data = json.loads((out_dir / "dpo_metrics.json").read_text(encoding="utf-8")) if (out_dir / "dpo_metrics.json").exists() else {}
    ppo_data = json.loads((out_dir / "ppo_metrics.json").read_text(encoding="utf-8")) if (out_dir / "ppo_metrics.json").exists() else {}
    grpo_data = json.loads((out_dir / "grpo_metrics.json").read_text(encoding="utf-8")) if (out_dir / "grpo_metrics.json").exists() else {}

    def latest_eval(bundle: dict[str, Any]) -> dict[str, float]:
        ev_list = bundle.get("eval_history", [])
        return ev_list[-1] if ev_list else {}

    def best_eval(bundle: dict[str, Any]) -> dict[str, float]:
        ev_list = bundle.get("eval_history", [])
        if not ev_list:
            return {}
        return max(ev_list, key=lambda r: float(r.get("eval/overall_pass_at_1", 0.0)))

    b_m = base_data.get("metrics", {})
    base_strict = float(b_m.get("eval/overall_pass_at_1", 0.0))
    d_last, d_best = latest_eval(dpo_data), best_eval(dpo_data)
    p_last, p_best = latest_eval(ppo_data), best_eval(ppo_data)
    g_last, g_best = latest_eval(grpo_data), best_eval(grpo_data)

    model_name = cfg["model"]["model_name_or_path"]
    gpu_label = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    lines = [
        f"# Pure Base Model Post-Training Benchmark Report (`{model_name}` on `{gpu_label}`)",
        "",
        f"> **Before vs. After Experimental Design (DeepSeek-R1-Zero Paradigm)**: Executed on **`{gpu_label}`** starting from the **unmodified pretrained Base model `{model_name}`** (zero prior SFT/RLHF), comparing **Untrained Base (Step 0)** against **DPO+RPO**, **Curriculum PPO**, and **GRPO/DAPO** on the exact same **240 unseen test problems** (`120 GSM8K` + `60 Countdown` + `60 Multi-Step Algebra`).",
        "",
        "## 1. Before-vs-After Held-Out Test Benchmark (`Pass@1` on 240 Unseen Problems)",
        "",
        "| Stage / Method | Strict `<answer>` `Pass@1` ($\\Delta$ vs Base) | Lenient `Pass@1` | `GSM8K` | `Countdown` | `Algebra` | `<think>+<answer>` Format |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    if b_m:
        lines.append(
            f"| **Before Training: Base Zero-Shot** (`{Path(model_name).name}`) | "
            f"`{base_strict:.2%}` (Baseline) | "
            f"`{b_m.get('eval/lenient_pass_at_1', 0.0):.2%}` | "
            f"{b_m.get('eval/gsm8k_pass_at_1', 0.0):.2%} | "
            f"{b_m.get('eval/countdown_pass_at_1', 0.0):.2%} | "
            f"{b_m.get('eval/algebra_pass_at_1', 0.0):.2%} | "
            f"{b_m.get('eval/format_compliance', 0.0):.2%} |"
        )

    for label, last_m, best_m in (
        ("**After DPO + RPO-SFT** (Offline Pairs)", d_last, d_best),
        ("**After Curriculum PPO** (MLP Critic + Warmup + GAE)", p_last, p_best),
        ("**After GRPO / DAPO** (Group Rollout + Clip-Higher)", g_last, g_best),
    ):
        if last_m:
            cur_s = float(last_m.get("eval/overall_pass_at_1", 0.0))
            peak_s = float(best_m.get("eval/overall_pass_at_1", 0.0))
            delta = cur_s - base_strict
            lines.append(
                f"| {label} | "
                f"**{cur_s:.2%}** (`{delta:+.2%}`, Peak `{peak_s:.2%}`) | "
                f"`{last_m.get('eval/lenient_pass_at_1', 0.0):.2%}` | "
                f"{last_m.get('eval/gsm8k_pass_at_1', 0.0):.2%} | "
                f"{last_m.get('eval/countdown_pass_at_1', 0.0):.2%} | "
                f"{last_m.get('eval/algebra_pass_at_1', 0.0):.2%} | "
                f"{last_m.get('eval/format_compliance', 0.0):.2%} |"
            )

    lines.extend(["", "## 2. Step-by-Step Test `Pass@1` Progression (From Step 0 Base to Final)", ""])
    for name, bundle in (("DPO", dpo_data), ("PPO", ppo_data), ("GRPO", grpo_data)):
        ev_hist = bundle.get("eval_history", [])
        if ev_hist:
            pts = " $\\rightarrow$ ".join(
                f"Step {int(r['step'])}: `{r.get('eval/overall_pass_at_1', 0.0):.2%}`" for r in ev_hist
            )
            lines.append(f"- **{name}**: {pts}")

    lines.extend(["", "## 3. SwanLab Telemetry & Hardware Utilization", ""])
    for name, bundle in (("DPO", dpo_data), ("PPO", ppo_data), ("GRPO", grpo_data)):
        if bundle:
            url = bundle.get("dashboard_url") or f"(Local swanlog archive ready for `swanlab sync`: mode={bundle.get('swanlab_mode')})"
            n_steps = len(bundle.get("train_history", []))
            peak_vram = max(
                (float(x.get("perf/peak_vram_mb", 0.0)) for x in bundle.get("train_history", [])),
                default=0.0,
            )
            lines.append(
                f"- **{name}** (`{bundle.get('run_name')}`): `{n_steps}` steps | "
                f"Peak PyTorch VRAM = `{peak_vram:.0f} MB` | SwanLab: {url}"
            )

    # Section 4: Side-by-Side Qualitative Before-vs-After Reasoning Showcase
    base_samples = {s["problem_id"]: s for s in base_data.get("samples", [])}
    dpo_samples = {s["problem_id"]: s for s in dpo_data.get("final_eval_samples", [])}
    ppo_samples = {s["problem_id"]: s for s in ppo_data.get("final_eval_samples", [])}
    grpo_samples = {s["problem_id"]: s for s in grpo_data.get("final_eval_samples", [])}

    if base_samples:
        lines.extend(["", "## 4. Qualitative Before-vs-After Reasoning Showcase (Same Unseen Test Problems)", ""])
        shown_domains: set[str] = set()
        for pid, b_s in base_samples.items():
            dom = b_s["domain"]
            if dom in shown_domains:
                continue
            shown_domains.add(dom)
            q_short = b_s["prompt"].split("User:", 1)[-1].split("Assistant:", 1)[0].strip()
            lines.append(f"### Domain: `{dom.upper()}` (`{pid}`, Ground Truth = `{b_s.get('gold_answer_str', b_s['target'])}`)")
            lines.append(f"- **Question**: {q_short}")
            for stage_title, s_map in (
                ("Before Training (Pure Base)", base_samples),
                ("After DPO", dpo_samples),
                ("After PPO", ppo_samples),
                ("After GRPO", grpo_samples),
            ):
                if pid in s_map:
                    item = s_map[pid]
                    badge = "PASS" if item.get("strict_correct") else ("LENIENT-ONLY" if item.get("lenient_correct") else "FAIL")
                    snippet = str(item.get("completion", "")).replace("\n", " ")[:320]
                    lines.append(f"- **{stage_title}** [`{badge}`]: `{snippet}`")
            lines.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Compiled Before-vs-After benchmark report at {report_path}", flush=True)
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run industrial Pure-Base RL benchmark campaign.")
    parser.add_argument("--config", type=str, default="configs/industrial_a100.yaml")
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["base_eval", "dpo", "ppo", "grpo", "report", "all"],
    )
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--report-path", type=str, default="docs/A100_INDUSTRIAL_REPORT.md")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--synthetic-tiny", action="store_true")
    parser.add_argument("--swanlab", action="store_true")
    parser.add_argument("--run-tag", type=str, default="base3b")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out_dir = Path(args.output_dir or cfg["output"]["output_dir"])
    project = str(cfg.get("industrial", {}).get("swanlab_project", "RL-Industrial-Base-3B"))

    if args.stage in {"base_eval", "all"}:
        run_base_eval(cfg, out_dir=out_dir, synthetic_tiny=args.synthetic_tiny)

    if args.stage in {"dpo", "all"}:
        run_dpo(
            cfg,
            steps_override=args.steps,
            output_dir_override=str(out_dir),
            synthetic_tiny=args.synthetic_tiny,
            enable_swanlab=args.swanlab,
            swanlab_project=project,
            run_name=f"dpo-rpo-{args.run_tag}",
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if args.stage in {"ppo", "all"}:
        run_ppo(
            cfg,
            steps_override=args.steps,
            output_dir_override=str(out_dir),
            synthetic_tiny=args.synthetic_tiny,
            enable_swanlab=args.swanlab,
            swanlab_project=project,
            run_name=f"ppo-curriculum-{args.run_tag}",
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if args.stage in {"grpo", "all"}:
        run_grpo(
            cfg,
            steps_override=args.steps,
            output_dir_override=str(out_dir),
            synthetic_tiny=args.synthetic_tiny,
            enable_swanlab=args.swanlab,
            swanlab_project=project,
            run_name=f"grpo-dapo-{args.run_tag}",
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if args.stage in {"report", "all"}:
        compile_markdown_report(cfg, out_dir=out_dir, report_path=Path(args.report_path))


if __name__ == "__main__":
    main()
