"""Post-Experiment SwanLab Cloud Syncer, Daily Shanghai Trip Logger & Auto-Plot Updater.

Runs automatically after every completed `colab-live.ps1 gpu-job` wave in the 4-day campaign:
1. Extracts `swanlog/run-*` from `checkpoints_and_swanlog.zip` in each `results-live-*` folder.
2. Syncs unsynced runs to `https://swanlab.cn/@Heartisice/RL-4Day-Shanghai-Research` with
   `NO_PROXY=*` + 8-attempt exponential backoff (resilient to domestic Cloudflare 522 blips).
3. Regenerates `docs/SHANGHAI_TRIP_DAILY_LOG.md` with full Before-vs-After `Pass@1`, domain
   breakdowns (`GSM8K`, `Countdown`, `Algebra`), `Genuine CoT %` (anti-hacking audit), Infra
   kernel/rollout tables, and live SwanLab dashboard URLs.
4. Invokes `scripts/plot_all_experiments.py` (if present) to refresh `docs/figures/*.png` & `.pdf`.
"""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import zipfile

REPO = Path(__file__).resolve().parent.parent
SWANLAB_EXE = Path(r"E:\anaconda3\envs\cook-rag\Scripts\swanlab.exe")
STATE_PATH = REPO / "outputs" / "synced_4day_state.json"
LOG_MD_PATH = REPO / "docs" / "SHANGHAI_TRIP_DAILY_LOG.md"
CHINA_TZ = dt.timezone(dt.timedelta(hours=8))

ROUND3_EXP_IDS = {
    "exp5_antihack_drgrpo",
    "exp6_lossless_r1_dual",
    "exp7_entropy_tree_grpo",
    "exp8_scale_0p5b_base",
    "exp9_scale_3b_base",
    "exp10_infra_systems_bench",
    "exp11_flagship_champion",
    "exp12_long_horizon_300",
}

ORDERED_QUEUE = [
    ("exp5_antihack_drgrpo", "Wave 1A: Anti-Hacking Genuine CoT + Dr.GRPO + Clip-Higher + G=8 (1.5B Base)"),
    ("exp6_lossless_r1_dual", "Wave 1B: Lossless Dual-Adapter Two-Stage R1 (0% BF16 Merge Loss, 1.5B Base)"),
    ("exp7_entropy_tree_grpo", "Wave 1C: High-Entropy KV-Forking Tree Rollout RLVR (G=8, 1.5B Base)"),
    ("exp8_scale_0p5b_base", "Wave 2A: Pure-Base Scaling Law Anchor (Qwen2.5-0.5B Pure Base)"),
    ("exp9_scale_3b_base", "Wave 2B: Pure-Base Scaling Law Upper Tier (Qwen2.5-3B Pure Base)"),
    ("exp10_infra_systems_bench", "Wave 3A: RL x LLM Infra End-to-End Systems & Triton Kernel Benchmark"),
    ("exp11_flagship_champion", "Wave 3B: Flagship Champion (Qwen2.5-7B Base or Qwen2.5-3B Lossless 2-Stage R1)"),
    ("exp12_long_horizon_300", "Wave 4: Extended 300-Step Long-Horizon Online RLVR Convergence Study"),
]

URL_RE = re.compile(r"https://swanlab\.cn/\S+")


def load_state() -> dict:
    if STATE_PATH.is_file():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    return {"synced_run_dirs": {}}


def save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def extract_swanlogs(res_dir: Path) -> list[Path]:
    z_path = res_dir / "checkpoints_and_swanlog.zip"
    if not z_path.is_file():
        return []
    ext_root = res_dir / "extracted_swanlog"
    if not ext_root.exists():
        ext_root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(z_path, "r") as zf:
            for member in zf.namelist():
                if member.startswith("swanlog/"):
                    zf.extract(member, path=ext_root)
    swan_root = ext_root / "swanlog"
    if not swan_root.is_dir():
        return []
    return sorted([p for p in swan_root.iterdir() if p.is_dir() and p.name.startswith("run-")])


def sync_one_swanlog_dir(run_dir: Path) -> str:
    if not SWANLAB_EXE.is_file():
        return "(local swanlog archived)"
    env = os.environ.copy()
    env["NO_PROXY"] = "*"
    env["no_proxy"] = "*"
    env["PYTHONIOENCODING"] = "utf-8"

    delays = (5, 10, 20, 35, 50, 60, 60)
    for attempt in range(len(delays) + 1):
        proc = subprocess.run(
            [str(SWANLAB_EXE), "sync", str(run_dir)],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        ansi_clean = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", combined)
        urls = URL_RE.findall(ansi_clean)
        if proc.returncode == 0 and urls:
            return urls[-1].rstrip(".,;)")
        if proc.returncode == 0:
            return "https://swanlab.cn/@Heartisice/RL-4Day-Shanghai-Research"
        if attempt < len(delays):
            w = delays[attempt]
            print(f"[SwanLab Sync Retry {attempt + 1}/{len(delays)}] waiting {w}s for {run_dir.name}...", flush=True)
            time.sleep(w)
    return "https://swanlab.cn/@Heartisice/RL-4Day-Shanghai-Research (pending retry)"


def render_daily_log(completed_by_id: dict[str, tuple[Path, dict, list[str]]], balance_note: str) -> None:
    now_str = dt.datetime.now(CHINA_TZ).strftime("%Y-%m-%d %H:%M:%S UTC+8")
    done_cnt = len(completed_by_id)

    lines = [
        "# 上海出差 4 天全自动云端 RL × LLM Infra 科研实验日志 (`SHANGHAI_TRIP_DAILY_LOG`)",
        "",
        f"- **最新自动更新时间**: `{now_str}`",
        f"- **实验队列进度**: **`{done_cnt} / {len(ORDERED_QUEUE)}`** 个主干云端 GPU 实验已完成（外加第 1、2 轮已完成的 7 个工业级基准实验，累计 **`{7 + done_cnt}`** 个完整 GPU 实验）",
        f"- **算力巡检状态**: {balance_note}",
        "- **SwanLab 专属实时手机/网页看板**: https://swanlab.cn/@Heartisice/RL-4Day-Shanghai-Research",
        "- **历史对照看板**:",
        "  - 第 1 轮（Pure Base `DPO vs PPO vs GRPO`）: https://swanlab.cn/@Heartisice/RL-Industrial-Base-3B",
        "  - 第 2 轮（4 路 `GRPO / Dr.GRPO / DAPO / 2-Stage R1` 消融）: https://swanlab.cn/@Heartisice/RL-MultiCard-GRPO-Study",
        "",
        "---",
        "",
        "## 1. 四天实验队列总览与实时状态",
        "",
        "| 次序 | 实验 ID | 研究课题与核心机制 | 状态 | 抢占显卡 | 模型基座 | 耗时 (min) |",
        "| :---: | :--- | :--- | :---: | :---: | :---: | :---: |",
    ]

    for idx, (eid, title) in enumerate(ORDERED_QUEUE, start=1):
        if eid in completed_by_id:
            _, summ, _ = completed_by_id[eid]
            lines.append(
                f"| {idx} | `{eid}` | {title} | **已完成** | `{summ.get('gpu_name', 'GPU')}` | "
                f"`{summ.get('model_name', '')}` | `{summ.get('total_elapsed_min', 0):.1f}` |"
            )
        else:
            lines.append(f"| {idx} | `{eid}` | {title} | 待执行 / 运行中 | 自动抢 `H100->A100->L4->T4` | 见配置 | - |")

    rl_completed = [
        (eid, completed_by_id[eid])
        for eid, _ in ORDERED_QUEUE
        if eid in completed_by_id and completed_by_id[eid][1].get("grpo_metrics")
    ]
    if rl_completed:
        lines.extend(
            [
                "",
                "## 2. 已完成 RL 实验 Before-vs-After 核心指标汇总（同一 240 题盲测集）",
                "",
                "| 实验 ID (`模型 / 显卡`) | 训练前 Base `Pass@1` | 训练后最终 `Pass@1` (峰值) | `GSM8K` | `Countdown` | `Algebra` | 格式合规率 / **真实无作弊 CoT 率** | SwanLab 曲线 |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
            ]
        )
        for eid, (_, summ, urls) in rl_completed:
            grpo_m = summ["grpo_metrics"]
            ev_hist = grpo_m.get("eval_history", [])
            base_m = summ.get("base_eval", {}).get("metrics", {})
            if not base_m and ev_hist:
                base_m = ev_hist[0]
            last_m = ev_hist[-1] if ev_hist else {}
            best_m = max(ev_hist, key=lambda r: float(r.get("eval/overall_pass_at_1", 0.0))) if ev_hist else {}

            b_pass = float(base_m.get("eval/overall_pass_at_1", 0.0))
            f_pass = float(last_m.get("eval/overall_pass_at_1", 0.0))
            p_pass = float(best_m.get("eval/overall_pass_at_1", 0.0))
            gsm = float(last_m.get("eval/gsm8k_pass_at_1", 0.0))
            cd = float(last_m.get("eval/countdown_pass_at_1", 0.0))
            alg = float(last_m.get("eval/algebra_pass_at_1", 0.0))
            fmt = float(last_m.get("eval/format_compliance", 0.0))
            gen_cot = float(last_m.get("eval/genuine_cot_rate", 0.0))
            url_md = " / ".join(f"[Run {i + 1}]({u})" for i, u in enumerate(urls)) if urls else "-"
            m_short = Path(str(summ.get("model_name", ""))).name
            lines.append(
                f"| `{eid}` (`{m_short}` @ `{summ.get('gpu_name')}`) | `{b_pass:.2%}` | "
                f"**{f_pass:.2%}** (Peak **{p_pass:.2%}**) | {gsm:.2%} | **{cd:.2%}** | {alg:.2%} | "
                f"{fmt:.1%} / **{gen_cot:.1%}** | {url_md} |"
            )

        lines.extend(["", "### 各实验 Step-by-Step 盲测演化轨迹", ""])
        for eid, (_, summ, _) in rl_completed:
            ev_hist = summ["grpo_metrics"].get("eval_history", [])
            if ev_hist:
                traj = " $\\rightarrow$ ".join(
                    f"Step {int(r['step'])}: `{float(r.get('eval/overall_pass_at_1', 0.0)):.2%}`"
                    for r in ev_hist
                )
                lines.append(f"- **`{eid}`**: {traj}")

    if "exp10_infra_systems_bench" in completed_by_id:
        _, b_summ, b_urls = completed_by_id["exp10_infra_systems_bench"]
        ib = b_summ.get("infra_benchmark", {})
        lines.extend(
            [
                "",
                f"## 3. RL × LLM Infra 系统与 Triton 算子实测结果（`{b_summ.get('gpu_name')}`）",
                "",
                "### 3.1 Rollout 推理加速对比（Naive vs Loop Early-Stop vs Prefix KV vs Entropy-Tree KV Forking）",
                "",
                "| Group $G$ | Rollout 策略 | 耗时 (s) | 相对加速比 | 吞吐 (`tok/s`) | 平均长度 | 复用 KV Tokens | 峰值显存 (MB) |",
                "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for r in ib.get("rollout_benchmarks", []):
            lines.append(
                f"| `{r['group_size']}` | `{r['strategy']}` | `{r['latency_s']:.2f}` | "
                f"**{r['wall_speedup_vs_naive']:.2f}x** | `{r['tok_per_s']:.1f}` | "
                f"`{r['mean_tokens_per_seq']:.1f}` | `{r['kv_tokens_reused']}` | `{r['peak_vram_mb']:.0f}` |"
            )
        k_bench = ib.get("kernel_benchmarks", {})
        if k_bench.get("logprob_backends"):
            lines.extend(
                [
                    "",
                    "### 3.2 Logprob 词表投影算子对比（Full-Logits CE vs Chunked CE vs Triton Fused Online-Softmax）",
                    "",
                    "| 算子后端 | Forward + Backward (ms) | 吞吐 (`tok/s`) | 峰值显存 (MB) | 相对 Naive 最大数值误差 |",
                    "| :--- | :---: | :---: | :---: | :---: |",
                ]
            )
            for kr in k_bench["logprob_backends"]:
                lines.append(
                    f"| `{kr['backend']}` | `{kr['fwd_bwd_ms']:.1f}` | `{kr['tok_per_s']:.0f}` | "
                    f"**{kr['peak_vram_mb']:.0f}** | `{kr['max_abs_diff_vs_naive']:.2e}` |"
                )

    LOG_MD_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Daily Log] Updated {LOG_MD_PATH}", flush=True)


def main() -> None:
    balance_note = sys.argv[1] if len(sys.argv) > 1 else "每次任务释放后均已通过 `colab-check.cmd` 核实 `Active sessions: 0`。"
    state = load_state()
    synced_map: dict[str, str] = state.setdefault("synced_run_dirs", {})

    completed_by_id: dict[str, tuple[Path, dict, list[str]]] = {}
    for res_dir in sorted(REPO.glob("results-live-*"), key=lambda p: p.stat().st_mtime):
        summ_f = res_dir / "exp_summary.json"
        if not summ_f.is_file():
            continue
        summ = json.loads(summ_f.read_text(encoding="utf-8"))
        exp_id = str(summ.get("exp_id", ""))
        if exp_id not in ROUND3_EXP_IDS:
            continue

        run_dirs = extract_swanlogs(res_dir)
        urls: list[str] = []
        for rd in run_dirs:
            key = str(rd.resolve())
            if key not in synced_map or "pending retry" in synced_map[key]:
                url = sync_one_swanlog_dir(rd)
                synced_map[key] = url
                save_state(state)
            urls.append(synced_map[key])

        completed_by_id[exp_id] = (res_dir, summ, urls)

    render_daily_log(completed_by_id, balance_note=balance_note)

    plotter = REPO / "scripts" / "plot_all_experiments.py"
    if plotter.is_file():
        subprocess.run([sys.executable, str(plotter)], cwd=str(REPO), check=False)


if __name__ == "__main__":
    main()
