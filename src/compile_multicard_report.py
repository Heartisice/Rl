"""Compile Multi-Card Parallel GRPO Ablation & Two-Stage R1 Relay Benchmark Report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def compile_multicard_markdown(
    summary_paths: list[Path],
    output_path: Path,
    swanlab_urls: dict[str, str] | None = None,
) -> Path:
    bundles = [json.loads(p.read_text(encoding="utf-8")) for p in summary_paths]
    bundles.sort(key=lambda b: str(b.get("exp_id", "")))
    assert bundles, "At least one exp_summary.json is required"

    first = bundles[0]
    model_name = first.get("model_name", "Qwen/Qwen2.5-1.5B")
    gpu_set = sorted({str(b.get("gpu_name", "GPU")) for b in bundles})
    gpu_desc = ", ".join(gpu_set)
    base_metrics = first.get("base_eval", {}).get("metrics", {})
    base_strict = float(base_metrics.get("eval/overall_pass_at_1", 0.0))

    lines = [
        f"# Pure-Base GRPO Ablation, Rollout Infra & Two-Stage R1 Study (`{model_name}`)",
        "",
        f"> **Controlled 4-Experiment RL & Infra Matrix**: Executed across **4 dedicated Google Colab `{gpu_desc}` GPU sessions** starting from the **unmodified pretrained Base model `{model_name}`** on **2,400 multi-domain training problems** and evaluated on the exact same **240 unseen test problems** (`120 GSM8K` + `60 Countdown` + `60 Multi-Step Algebra`).",
        f"> - **SwanLab Unified Study Dashboard**: https://swanlab.cn/@Heartisice/RL-MultiCard-GRPO-Study",
        "",
        "## 1. Main Quantitative Ablation & Two-Stage R1 Relay Table (240 Unseen Problems)",
        "",
        "| Card / Experiment Variant | Strict `Pass@1` ($\\Delta$ vs Base) | Peak `Pass@1` | Lenient `Pass@1` | `GSM8K` | `Countdown` | `Algebra` | `<think>+<answer>` Format |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    if base_metrics:
        lines.append(
            f"| **Step 0: Untrained Pure Base** (`{Path(model_name).name}`) | "
            f"`{base_strict:.2%}` (Baseline) | `{base_strict:.2%}` | "
            f"`{base_metrics.get('eval/lenient_pass_at_1', 0.0):.2%}` | "
            f"{base_metrics.get('eval/gsm8k_pass_at_1', 0.0):.2%} | "
            f"{base_metrics.get('eval/countdown_pass_at_1', 0.0):.2%} | "
            f"{base_metrics.get('eval/algebra_pass_at_1', 0.0):.2%} | "
            f"{base_metrics.get('eval/format_compliance', 0.0):.2%} |"
        )

    for b in bundles:
        cs_m = b.get("coldstart_eval", {}).get("metrics", {})
        if cs_m:
            cs_s = float(cs_m.get("eval/overall_pass_at_1", 0.0))
            lines.append(
                f"| ↳ *{b['exp_id']} Stage-1 Cold-Start Checkpoint* (80-step CoT DPO-SFT) | "
                f"`{cs_s:.2%}` (`{cs_s - base_strict:+.2%}`) | `{cs_s:.2%}` | "
                f"`{cs_m.get('eval/lenient_pass_at_1', 0.0):.2%}` | "
                f"{cs_m.get('eval/gsm8k_pass_at_1', 0.0):.2%} | "
                f"{cs_m.get('eval/countdown_pass_at_1', 0.0):.2%} | "
                f"{cs_m.get('eval/algebra_pass_at_1', 0.0):.2%} | "
                f"{cs_m.get('eval/format_compliance', 0.0):.2%} |"
            )

        ev_hist = b.get("grpo_metrics", {}).get("eval_history", [])
        if ev_hist:
            last_m = ev_hist[-1]
            best_m = max(ev_hist, key=lambda r: float(r.get("eval/overall_pass_at_1", 0.0)))
            cur_s = float(last_m.get("eval/overall_pass_at_1", 0.0))
            peak_s = float(best_m.get("eval/overall_pass_at_1", 0.0))
            lines.append(
                f"| **{b['exp_title']}** | "
                f"**{cur_s:.2%}** (`{cur_s - base_strict:+.2%}`) | **`{peak_s:.2%}`** | "
                f"`{last_m.get('eval/lenient_pass_at_1', 0.0):.2%}` | "
                f"{last_m.get('eval/gsm8k_pass_at_1', 0.0):.2%} | "
                f"{last_m.get('eval/countdown_pass_at_1', 0.0):.2%} | "
                f"{last_m.get('eval/algebra_pass_at_1', 0.0):.2%} | "
                f"{last_m.get('eval/format_compliance', 0.0):.2%} |"
            )

    lines.extend(
        [
            "",
            "## 2. Rollout Infra Efficiency & Response-Length Bias Analysis",
            "",
            "| Card / Variant | Loss Normalization | Loop Early-Stop | Mean Train Response Len | Loop-Pruned Seqs | Rollout `tok/s` | Mean Step Time | Total Wall Time | Peak VRAM |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for b in bundles:
        gcfg = b.get("grpo_config", {})
        th = b.get("grpo_metrics", {}).get("train_history", [])
        mean_len = _mean([float(x.get("grpo/response_len", 0.0)) for x in th])
        mean_loop = _mean([float(x.get("grpo/loop_trunc_frac", 0.0)) for x in th])
        mean_rtok = _mean([float(x.get("perf/rollout_tok_per_s", x.get("perf/tok_per_s", 0.0))) for x in th])
        mean_step_s = _mean([float(x.get("perf/step_latency_s", 0.0)) for x in th])
        peak_vram = max((float(x.get("perf/peak_vram_mb", 0.0)) for x in th), default=0.0)
        lines.append(
            f"| `{b['exp_id']}` | `{gcfg.get('loss_norm_mode', 'token_mean')}` | "
            f"`{bool(gcfg.get('stop_on_loop', False))}` | `{mean_len:.1f} tok` | "
            f"`{mean_loop:.2%}` | `{mean_rtok:.1f}` | `{mean_step_s:.1f}s` | "
            f"`{b.get('total_elapsed_min', 0.0):.1f} min` | `{peak_vram:.0f} MB` |"
        )

    lines.extend(["", "## 3. Step-by-Step Test `Pass@1` & Format Emergence Progression", ""])
    for b in bundles:
        ev_hist = b.get("grpo_metrics", {}).get("eval_history", [])
        if ev_hist:
            pts = " $\\rightarrow$ ".join(
                f"Step {int(r['step'])}: `{r.get('eval/overall_pass_at_1', 0.0):.2%}` (fmt `{r.get('eval/format_compliance', 0.0):.1%}`)"
                for r in ev_hist
            )
            url_note = ""
            if swanlab_urls and b["exp_id"] in swanlab_urls:
                url_note = f" — [SwanLab Curve]({swanlab_urls[b['exp_id']]})"
            lines.append(f"- **`{b['exp_id']}`**{url_note}: {pts}")

    # Section 4: Side-by-side qualitative outputs across all 4 parallel experiments on the same unseen problems
    base_samples = {s["problem_id"]: s for s in first.get("base_eval", {}).get("samples", [])}
    exp_sample_maps: list[tuple[str, dict[str, Any]]] = [
        (b["exp_id"], {s["problem_id"]: s for s in b.get("grpo_metrics", {}).get("final_eval_samples", [])})
        for b in bundles
    ]

    if base_samples:
        lines.extend(["", "## 4. Side-by-Side Qualitative Reasoning Comparison Across All 4 Cards", ""])
        shown_domains: set[str] = set()
        for pid, b_s in base_samples.items():
            dom = b_s["domain"]
            if dom in shown_domains:
                continue
            shown_domains.add(dom)
            q_short = b_s["prompt"].split("User:", 1)[-1].split("Assistant:", 1)[0].strip()
            lines.append(f"### Domain: `{dom.upper()}` (`{pid}`, Ground Truth = `{b_s.get('gold_answer_str', b_s['target'])}`)")
            lines.append(f"- **Question**: {q_short}")
            base_badge = "PASS" if b_s.get("strict_correct") else ("LENIENT-ONLY" if b_s.get("lenient_correct") else "FAIL")
            base_snip = str(b_s.get("completion", "")).replace("\n", " ")[:280]
            lines.append(f"- **Untrained Pure Base** [`{base_badge}`]: `{base_snip}`")
            for exp_id, smap in exp_sample_maps:
                if pid in smap:
                    item = smap[pid]
                    badge = "PASS" if item.get("strict_correct") else ("LENIENT-ONLY" if item.get("lenient_correct") else "FAIL")
                    snip = str(item.get("completion", "")).replace("\n", " ")[:320]
                    lines.append(f"- **`{exp_id}`** [`{badge}`]: `{snip}`")
            lines.append("")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Compiled multi-card research report at {output_path}", flush=True)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile 4-experiment RL & Infra ablation report.")
    parser.add_argument("--summaries", nargs="+", required=True, help="Paths to exp_summary.json files")
    parser.add_argument("--output", type=str, default="docs/MULTICARD_RESEARCH_REPORT.md")
    parser.add_argument("--swanlab-map", type=str, default="", help="Optional JSON string mapping exp_id -> URL")
    args = parser.parse_args()
    urls = json.loads(args.swanlab_map) if args.swanlab_map else None
    compile_multicard_markdown([Path(p) for p in args.summaries], Path(args.output), swanlab_urls=urls)


if __name__ == "__main__":
    main()
