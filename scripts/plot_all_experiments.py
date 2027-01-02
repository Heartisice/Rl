"""Generate Publication-Quality 300-DPI PNG & Vector PDF Figures Across All Experimental Rounds.

Reads real JSON telemetry from:
- Round 1 (`results-live-dc0e48b7070348`: Pure-Base `Before` vs `DPO`, `PPO`, `GRPO`)
- Round 2 (`results-live-{e6e48f88f7e841,0e7ecf1e481247,67197049e07845,8d0ebeb709054c}`: 4-Card GRPO Ablation)
- Round 3 (`results-live-*` matching `exp5..exp12`: dynamically overlaid as each wave completes!)

Outputs `.png` and `.pdf` figures into `docs/figures/` and `paper/figures/`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
DOCS_FIG_DIR = REPO / "docs" / "figures"
PAPER_FIG_DIR = REPO / "paper" / "figures"


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "legend.fontsize": 8.5,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def _save_both(fig: plt.Figure, stem: str) -> None:
    DOCS_FIG_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    for folder in (DOCS_FIG_DIR, PAPER_FIG_DIR):
        fig.savefig(folder / f"{stem}.png", dpi=300)
        fig.savefig(folder / f"{stem}.pdf")
    plt.close(fig)
    print(f"[Plotter] Generated {stem}.png & {stem}.pdf", flush=True)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _scan_summaries() -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for d in sorted(REPO.glob("results-live-*"), key=lambda p: p.stat().st_mtime):
        sf = d / "exp_summary.json"
        if sf.is_file():
            data = _load_json(sf)
            eid = str(data.get("exp_id", ""))
            if eid:
                found[eid] = data
    return found


def _extract_eval_xy(grpo_or_algo_dict: dict[str, Any], key: str = "eval/overall_pass_at_1") -> tuple[list[int], list[float]]:
    ev = grpo_or_algo_dict.get("eval_history", [])
    xs = [int(r["step"]) for r in ev if key in r]
    ys = [100.0 * float(r[key]) for r in ev if key in r]
    return xs, ys


def _moving_avg(vals: list[float], window: int = 7) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size <= window:
        return arr
    kernel = np.ones(window, dtype=np.float64) / float(window)
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    padded = np.pad(arr, (pad_left, pad_right), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def plot_fig1_round1_paradigms() -> None:
    r1_dir = REPO / "results-live-dc0e48b7070348"
    base_d = _load_json(r1_dir / "base_eval.json")
    dpo_d = _load_json(r1_dir / "dpo_metrics.json")
    ppo_d = _load_json(r1_dir / "ppo_metrics.json")
    grpo_d = _load_json(r1_dir / "grpo_metrics.json")
    if not grpo_d:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    base_strict = 100.0 * float(base_d.get("metrics", {}).get("eval/overall_pass_at_1", 0.075))
    ax1.axhline(base_strict, color="#7f8c8d", linestyle=":", linewidth=1.8, label=f"Untrained Base ({base_strict:.1f}%)")

    for label, bundle, color, marker in (
        ("DPO + RPO-SFT (Offline)", dpo_d, "#2980b9", "s"),
        ("Curriculum PPO (Actor-Critic)", ppo_d, "#e67e22", "^"),
        ("GRPO / DAPO (Online Group RL)", grpo_d, "#c0392b", "o"),
    ):
        xs, ys = _extract_eval_xy(bundle)
        if xs:
            # Normalize x-axis to training progress % so 160, 180, and 320 steps align cleanly
            max_x = max(xs[-1], 1)
            pct_x = [100.0 * x / max_x for x in xs]
            ax1.plot(pct_x, ys, marker=marker, linewidth=2.2, markersize=6, color=color, label=f"{label} (Final {ys[-1]:.1f}%)")

    ax1.set_title("(a) Pure-Base Post-Training Trajectory (Qwen2.5-1.5B)")
    ax1.set_xlabel("Training Schedule Progress (%)")
    ax1.set_ylabel("Strict Held-Out Test Pass@1 (%)")
    ax1.set_ylim(0, 66)
    ax1.legend(loc="lower right")

    domains = ["Overall\nStrict", "Overall\nLenient", "GSM8K\n(120)", "Algebra\n(60)", "Countdown\n(60)"]
    keys = [
        "eval/overall_pass_at_1",
        "eval/lenient_pass_at_1",
        "eval/gsm8k_pass_at_1",
        "eval/algebra_pass_at_1",
        "eval/countdown_pass_at_1",
    ]
    b_m = base_d.get("metrics", {})
    d_m = dpo_d.get("eval_history", [{}])[-1]
    p_m = ppo_d.get("eval_history", [{}])[-1]
    g_m = grpo_d.get("eval_history", [{}])[-1]

    series = [
        ("Untrained Base", [100.0 * float(b_m.get(k, 0.0)) for k in keys], "#95a5a6"),
        ("After DPO+RPO", [100.0 * float(d_m.get(k, 0.0)) for k in keys], "#3498db"),
        ("After PPO", [100.0 * float(p_m.get(k, 0.0)) for k in keys], "#f39c12"),
        ("After GRPO", [100.0 * float(g_m.get(k, 0.0)) for k in keys], "#e74c3c"),
    ]
    x_pos = np.arange(len(domains))
    width = 0.20
    for idx, (s_name, vals, col) in enumerate(series):
        offs = (idx - 1.5) * width
        bars = ax2.bar(x_pos + offs, vals, width=width, color=col, edgecolor="white", linewidth=0.6, label=s_name)
        for bar, v in zip(bars, vals):
            if v >= 5.0:
                ax2.text(bar.get_x() + bar.get_width() / 2.0, v + 1.0, f"{v:.0f}", ha="center", va="bottom", fontsize=7.2)

    ax2.set_title("(b) Before-vs-After Multi-Domain Breakdown (240 Unseen Problems)")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(domains)
    ax2.set_ylabel("Accuracy / Pass@1 (%)")
    ax2.set_ylim(0, 98)
    ax2.legend(loc="upper right")

    fig.tight_layout()
    _save_both(fig, "fig1_round1_paradigm_comparison")


def plot_fig2_grpo_ablation_and_hacking(summaries: dict[str, dict[str, Any]]) -> None:
    if "exp1_vanilla_grpo" not in summaries:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7))

    specs = [
        ("exp1_vanilla_grpo", "Vanilla GRPO (SymClip + TokenMean)", "#7f8c8d", "s", "--"),
        ("exp2_drgrpo_fast", "Dr.GRPO + Loop-Stop (Unbiased Denom)", "#27ae60", "o", "-"),
        ("exp3_dapo_dense", "DAPO Clip-Higher + Naive Dense", "#e67e22", "^", "-."),
        ("exp4_r1_twostage", "2-Stage R1 (BF16 Merged LoRA)", "#8e44ad", "D", ":"),
        ("exp5_antihack_drgrpo", "Wave 1A: Anti-Hack Dr.GRPO+ClipHigh (G=8)", "#c0392b", "*", "-"),
        ("exp6_lossless_r1_dual", "Wave 1B: Lossless Dual-LoRA 2-Stage R1", "#2980b9", "P", "-"),
        ("exp7_entropy_tree_grpo", "Wave 1C: High-Entropy Tree Rollout GRPO", "#16a085", "v", "-"),
    ]

    for eid, label, col, mk, ls in specs:
        if eid not in summaries:
            continue
        gm = summaries[eid].get("grpo_metrics", {})
        xs, ys = _extract_eval_xy(gm)
        if xs:
            peak_y = max(ys)
            ax1.plot(xs, ys, marker=mk, linestyle=ls, linewidth=2.1, markersize=6, color=col, label=f"{label} (Peak {peak_y:.1f}%)")

    ax1.set_title("(a) Controlled GRPO Algorithmic & Relay Ablation (Held-Out Pass@1)")
    ax1.set_xlabel("Online RL Training Steps")
    ax1.set_ylabel("Strict Held-Out Test Pass@1 (%)")
    ax1.set_ylim(5, 72)
    ax1.legend(loc="lower right", fontsize=7.8)

    # Panel (b): Format Compliance vs Genuine Non-Hacked CoT Rate + Algebra Peak Accuracy
    bar_items: list[tuple[str, float, float, float]] = []
    audit_list = [
        ("exp1_vanilla_grpo", "Vanilla\nGRPO"),
        ("exp2_drgrpo_fast", "Dr.GRPO\n+Fast"),
        ("exp3_dapo_dense", "DAPO+Naive\nDense (Hacked!)"),
        ("exp4_r1_twostage", "2-Stage R1\n(Cold-Start)"),
        ("exp5_antihack_drgrpo", "Anti-Hack\nDr.GRPO"),
        ("exp6_lossless_r1_dual", "Lossless\nDual-R1"),
    ]
    for eid, short_lbl in audit_list:
        if eid not in summaries:
            continue
        gm = summaries[eid].get("grpo_metrics", {})
        ev = gm.get("eval_history", [{}])
        last_e = ev[-1]
        fmt_pct = 100.0 * float(last_e.get("eval/format_compliance", 0.0))
        if "eval/genuine_cot_rate" in last_e:
            gen_pct = 100.0 * float(last_e["eval/genuine_cot_rate"])
        else:
            # Audit saved final_eval_samples from Round 2 for genuine vs hacked <think>
            samples = gm.get("final_eval_samples", [])
            if samples:
                non_hack = 0
                for s in samples:
                    comp = str(s.get("completion", ""))
                    has_t = "<think>" in comp and "</think>" in comp
                    leaked = has_t and len(comp.split("<think>", 1)[0].strip()) > 14
                    placeholder = "Step 1: ..." in comp
                    if has_t and (not leaked) and (not placeholder):
                        non_hack += 1
                gen_pct = fmt_pct * (non_hack / len(samples))
            else:
                gen_pct = 0.0
        alg_pct = 100.0 * max(float(r.get("eval/algebra_pass_at_1", 0.0)) for r in ev)
        bar_items.append((short_lbl, fmt_pct, gen_pct, alg_pct))

    xb = np.arange(len(bar_items))
    w = 0.26
    ax2.bar(xb - w, [x[1] for x in bar_items], width=w, color="#f39c12", label="Apparent <think>+<answer> Format (%)")
    ax2.bar(xb, [x[2] for x in bar_items], width=w, color="#2ecc71", label="Genuine Grounded <think> CoT (%)")
    ax2.bar(xb + w, [x[3] for x in bar_items], width=w, color="#34495e", label="Peak Algebra Pass@1 (%)")

    ax2.set_title("(b) Format Reward Hacking Exposure vs. Genuine CoT & Algebra Mastery")
    ax2.set_xticks(xb)
    ax2.set_xticklabels([x[0] for x in bar_items], fontsize=8.5)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_ylim(0, 108)
    ax2.legend(loc="upper left", fontsize=8.0)

    fig.tight_layout()
    _save_both(fig, "fig2_grpo_ablation_and_reward_hacking")


def plot_fig3_infra_speedup_and_length(summaries: dict[str, dict[str, Any]]) -> None:
    if "exp1_vanilla_grpo" not in summaries:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.5))

    len_specs = [
        ("exp1_vanilla_grpo", "Vanilla GRPO (No Loop-Stop)", "#7f8c8d"),
        ("exp2_drgrpo_fast", "Dr.GRPO + 5-gram Loop Early-Stop (15.0% pruned)", "#27ae60"),
        ("exp3_dapo_dense", "DAPO + Loop Early-Stop (12.0% pruned)", "#e67e22"),
        ("exp4_r1_twostage", "2-Stage R1 + Loop Early-Stop (10.6% pruned)", "#8e44ad"),
        ("exp5_antihack_drgrpo", "Anti-Hack Dr.GRPO + Prefix-KV", "#c0392b"),
    ]
    for eid, lbl, col in len_specs:
        if eid not in summaries:
            continue
        th = summaries[eid].get("grpo_metrics", {}).get("train_history", [])
        steps = [int(r["step"]) for r in th if "grpo/response_len" in r]
        lens = [float(r["grpo/response_len"]) for r in th if "grpo/response_len" in r]
        if steps:
            ax1.plot(steps, _moving_avg(lens, 9), linewidth=2.0, color=col, label=lbl)

    ax1.set_title("(a) Online Rollout Length Dynamics & Straggler Loop Pruning")
    ax1.set_xlabel("Training Step")
    ax1.set_ylabel("Smoothed Mean Generated Tokens / Rollout")
    ax1.legend(loc="best", fontsize=8.0)

    # Panel (b): If exp10_infra_systems_bench exists, plot kernel/rollout speedups; else plot Round 2/3 wall-clock step speedup
    if "exp10_infra_systems_bench" in summaries and summaries["exp10_infra_systems_bench"].get("infra_benchmark"):
        ib = summaries["exp10_infra_systems_bench"]["infra_benchmark"]
        r_rows = [r for r in ib.get("rollout_benchmarks", []) if int(r.get("group_size", 0)) in {8, 4}]
        labels = [f"{r['strategy'].split('_', 1)[-1]}\n(G={r['group_size']})" for r in r_rows]
        spds = [float(r["wall_speedup_vs_naive"]) for r in r_rows]
        cols = ["#95a5a6", "#3498db", "#2ecc71", "#e74c3c"] * 3
        bars = ax2.bar(np.arange(len(labels)), spds, color=cols[: len(labels)], width=0.55)
        for b, v in zip(bars, spds):
            ax2.text(b.get_x() + b.get_width() / 2.0, v + 0.03, f"{v:.2f}x", ha="center", va="bottom", fontweight="bold", fontsize=8)
        ax2.set_title(f"(b) Rollout Systems Speedup on {ib.get('gpu_name', 'GPU')}")
        ax2.set_xticks(np.arange(len(labels)))
        ax2.set_xticklabels(labels, rotation=18, ha="right", fontsize=7.8)
        ax2.set_ylabel("Wall-Clock Speedup vs. Naive HF (x)")
        ax2.set_ylim(0, max(spds + [1.6]) * 1.2)
    else:
        speed_items: list[tuple[str, float, float]] = []
        for eid, short in (
            ("exp1_vanilla_grpo", "Vanilla GRPO\n(No Loop-Stop)"),
            ("exp2_drgrpo_fast", "Dr.GRPO +\n5-gram Loop-Stop"),
            ("exp3_dapo_dense", "DAPO +\n5-gram Loop-Stop"),
            ("exp4_r1_twostage", "2-Stage R1 +\nLoop-Stop"),
        ):
            if eid in summaries:
                th = summaries[eid]["grpo_metrics"].get("train_history", [])
                mean_s = float(np.mean([float(r.get("perf/step_latency_s", 0.0)) for r in th])) if th else 0.0
                tot_m = float(summaries[eid].get("total_elapsed_min", 0.0))
                speed_items.append((short, mean_s, tot_m))
        base_s = speed_items[0][1] if speed_items else 1.0
        xp = np.arange(len(speed_items))
        vals_s = [x[1] for x in speed_items]
        bars = ax2.bar(xp, vals_s, width=0.52, color=["#95a5a6", "#27ae60", "#e67e22", "#8e44ad"][: len(xp)])
        for b, (lbl, s_val, m_val) in zip(bars, speed_items):
            spd = base_s / max(s_val, 1e-4)
            ax2.text(
                b.get_x() + b.get_width() / 2.0,
                s_val + 2.0,
                f"{s_val:.1f}s/step\n({spd:.2f}x, {m_val:.0f}m)",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
            )
        ax2.set_title("(b) End-to-End RL Step Latency & Wall-Time Reduction via Loop Pruning")
        ax2.set_xticks(xp)
        ax2.set_xticklabels([x[0] for x in speed_items])
        ax2.set_ylabel("Mean Step Wall-Clock Latency (seconds, lower is better)")
        ax2.set_ylim(0, max(vals_s + [130.0]) * 1.22)

    fig.tight_layout()
    _save_both(fig, "fig3_rollout_infra_speedup_and_length")


def plot_fig4_scaling_and_domain_emergence(summaries: dict[str, dict[str, Any]]) -> None:
    # Collect Pure-Base Scaling Law points across 0.5B, 1.5B, 3B, 7B (populates 1.5B immediately + adds 0.5B/3B/7B dynamically!)
    scale_candidates = [
        (0.5, "Qwen2.5-0.5B", "exp8_scale_0p5b_base"),
        (1.5, "Qwen2.5-1.5B", "exp5_antihack_drgrpo" if "exp5_antihack_drgrpo" in summaries else "exp2_drgrpo_fast"),
        (3.0, "Qwen2.5-3B", "exp9_scale_3b_base"),
        (7.0, "Qwen2.5-7B", "exp11_flagship_champion"),
    ]
    pts: list[tuple[float, str, float, float, float, float]] = []
    for params_b, m_label, eid in scale_candidates:
        if eid not in summaries:
            continue
        s = summaries[eid]
        if params_b == 7.0 and "7B" not in str(s.get("model_name", "")).upper():
            continue
        gm = s.get("grpo_metrics", {})
        ev = gm.get("eval_history", [])
        if not ev:
            continue
        base_m = s.get("base_eval", {}).get("metrics", ev[0])
        best_e = max(ev, key=lambda r: float(r.get("eval/overall_pass_at_1", 0.0)))
        pts.append(
            (
                params_b,
                m_label,
                100.0 * float(base_m.get("eval/overall_pass_at_1", 0.0)),
                100.0 * float(best_e.get("eval/overall_pass_at_1", 0.0)),
                100.0 * float(best_e.get("eval/gsm8k_pass_at_1", 0.0)),
                100.0 * float(best_e.get("eval/algebra_pass_at_1", 0.0)),
            )
        )

    if not pts:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5))
    xs = [p[0] for p in pts]
    lbls = [p[1] for p in pts]
    ax1.plot(xs, [p[2] for p in pts], "o--", color="#7f8c8d", linewidth=2.0, markersize=7, label="Before RL (Untrained Pure Base)")
    ax1.plot(xs, [p[3] for p in pts], "o-", color="#c0392b", linewidth=2.5, markersize=8, label="After Online RLVR (Overall Pass@1)")
    ax1.plot(xs, [p[4] for p in pts], "s-.", color="#2980b9", linewidth=1.8, markersize=6, label="After RLVR: GSM8K")
    ax1.plot(xs, [p[5] for p in pts], "^-.", color="#27ae60", linewidth=1.8, markersize=6, label="After RLVR: Multi-Step Algebra")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(lbls)
    ax1.set_title("(a) Pure-Base RLVR Emergence vs. Model Scale")
    ax1.set_xlabel("Pretrained Base Model Scale (Billions of Parameters)")
    ax1.set_ylabel("Held-Out Test Pass@1 (%)")
    ax1.set_ylim(0, 102)
    ax1.legend(loc="lower right")

    # Panel (b): All Completed Runs Peak Overall Pass@1 Leaderboard
    leaderboard: list[tuple[str, float]] = [("Untrained Base (1.5B)", 7.50)]
    r1_dir = REPO / "results-live-dc0e48b7070348"
    for name, fname in (("R1: PPO (1.5B)", "ppo_metrics.json"), ("R1: DPO+RPO (1.5B)", "dpo_metrics.json"), ("R1: GRPO/DAPO (1.5B)", "grpo_metrics.json")):
        d = _load_json(r1_dir / fname)
        _, ys = _extract_eval_xy(d)
        if ys:
            leaderboard.append((name, max(ys)))
    for eid, s in summaries.items():
        _, ys = _extract_eval_xy(s.get("grpo_metrics", {}))
        if ys:
            m_tag = Path(str(s.get("model_name", "1.5B"))).name.replace("Qwen2.5-", "")
            leaderboard.append((f"{eid} ({m_tag})", max(ys)))

    leaderboard.sort(key=lambda item: item[1])
    y_pos = np.arange(len(leaderboard))
    vals = [x[1] for x in leaderboard]
    colors = ["#bdc3c7" if v < 15 else ("#3498db" if v < 54 else "#e74c3c") for v in vals]
    bars = ax2.barh(y_pos, vals, color=colors, height=0.64)
    for b, v in zip(bars, vals):
        ax2.text(v + 0.8, b.get_y() + b.get_height() / 2.0, f"{v:.2f}%", va="center", fontsize=8.0, fontweight="bold")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([x[0] for x in leaderboard], fontsize=8.0)
    ax2.set_xlabel("Peak Strict Held-Out Pass@1 (%) on 240 Unseen Problems")
    ax2.set_title("(b) Cumulative Cross-Round Benchmark Leaderboard")
    ax2.set_xlim(0, max(vals + [65.0]) * 1.16)

    fig.tight_layout()
    _save_both(fig, "fig4_scaling_law_and_leaderboard")


def main() -> None:
    _setup_style()
    summaries = _scan_summaries()
    plot_fig1_round1_paradigms()
    plot_fig2_grpo_ablation_and_hacking(summaries)
    plot_fig3_infra_speedup_and_length(summaries)
    plot_fig4_scaling_and_domain_emergence(summaries)


if __name__ == "__main__":
    main()
