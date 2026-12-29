"""Managed Colab GPU Job Entrypoint for Pure-Base (`Qwen2.5-3B`) Industrial DPO, PPO, and GRPO.

Submitted via `colab-live.ps1 gpu-job` from `E:\\InfraProject\\RL`:
1. Assembles whitelisted uploaded source/config files into `/content/rl_work/`.
2. Detects allocated GPU tier (`A100` 40/80GB -> `L4` 22.5GB -> `T4` 15GB) and runs pure Base
   `Qwen/Qwen2.5-3B` in native BF16 on A100 and L4 (or `Qwen/Qwen2.5-1.5B` Base on T4).
3. Runs isolated subprocesses for `base_eval (Before Training) -> dpo -> ppo -> grpo -> report`
   streaming unbuffered step/Loss/Eval telemetry live to the visible console.
4. Packages Before-vs-After JSON metrics, comparative Markdown report, LoRA checkpoints, and
   `swanlog/` into `/content/results/` for `colab-live` `--download` verification before VM release.
"""

from __future__ import annotations

import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
import time
import zipfile

import torch
import yaml


def stage_workspace() -> Path:
    work = Path("/content/rl_work")
    if work.exists():
        shutil.rmtree(work)
    (work / "src").mkdir(parents=True, exist_ok=True)
    (work / "configs").mkdir(parents=True, exist_ok=True)
    (work / "docs").mkdir(parents=True, exist_ok=True)

    file_map = {
        "src_init.py": "src/__init__.py",
        "src_common.py": "src/common.py",
        "src_datasets_industrial.py": "src/datasets_industrial.py",
        "src_evaluator.py": "src/evaluator.py",
        "src_tracker.py": "src/tracker.py",
        "src_dpo.py": "src/dpo.py",
        "src_ppo.py": "src/ppo.py",
        "src_grpo.py": "src/grpo.py",
        "src_run_campaign.py": "src/run_campaign.py",
        "cfg_industrial_a100.yaml": "configs/industrial_a100.yaml",
    }
    for flat_name, rel_dest in file_map.items():
        src_path = Path("/content") / flat_name
        assert src_path.is_file(), f"Missing uploaded file: {src_path}"
        shutil.copy2(src_path, work / rel_dest)
    return work


def prepare_hardware_adapted_config(work: Path) -> tuple[Path, str]:
    assert torch.cuda.is_available(), "CUDA GPU is required for industrial RL job!"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    bf16_ok = torch.cuda.is_bf16_supported()
    print(
        f"[Hardware Check] GPU={gpu_name} | VRAM={vram_gib:.2f} GiB | BF16={bf16_ok} | PyTorch={torch.__version__}",
        flush=True,
    )

    cfg_path = work / "configs" / "industrial_a100.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    if vram_gib >= 35.0 and bf16_ok:
        run_tag = "a100-qwen2.5-3b-base"
        print("[Config] Tier 1 (A100): Running full Qwen/Qwen2.5-3B (Pure Base) BF16 configuration.", flush=True)
    elif vram_gib >= 20.0 and bf16_ok:
        # Tier 2: NVIDIA L4 (22.5 GiB, native Ada BF16) — runs the exact same 3B Pure Base model!
        run_tag = "l4-qwen2.5-3b-base"
        print("[Config] Tier 2 (L4 22.5GiB): Running Qwen/Qwen2.5-3B (Pure Base) BF16 with L4 micro-batching.", flush=True)
        cfg["model"]["model_name_or_path"] = "Qwen/Qwen2.5-3B"
        cfg["model"]["dtype"] = "bf16"
        cfg["evaluation"]["eval_batch_size"] = 24
        cfg["dpo"]["logprob_chunk_size"] = 2
        cfg["ppo"]["micro_batch_size"] = 2
        cfg["ppo"]["gen_batch_size"] = 16
        cfg["ppo"]["logprob_chunk_size"] = 2
        cfg["ppo"]["log_every"] = 2
        cfg["grpo"]["micro_batch_size"] = 4
        cfg["grpo"]["gen_batch_size"] = 24
        cfg["grpo"]["logprob_chunk_size"] = 2
        cfg["grpo"]["log_every"] = 2
    else:
        # Tier 3: NVIDIA T4 (15 GiB) fallback — uses Qwen/Qwen2.5-1.5B Pure Base in BF16
        run_tag = "t4-qwen2.5-1.5b-base"
        print("[Config] Tier 3 (T4 15GiB): Running Qwen/Qwen2.5-1.5B (Pure Base) adapted configuration.", flush=True)
        cfg["model"]["model_name_or_path"] = "Qwen/Qwen2.5-1.5B"
        cfg["model"]["dtype"] = "bf16" if bf16_ok else "fp32"
        cfg["lora"]["r"] = 16
        cfg["lora"]["alpha"] = 32
        cfg["lora"]["gradient_checkpointing"] = True
        cfg["evaluation"]["eval_batch_size"] = 24
        cfg["dpo"]["batch_size"] = 4
        cfg["dpo"]["logprob_chunk_size"] = 2
        cfg["dpo"]["log_every"] = 5
        cfg["ppo"]["batch_size"] = 8
        cfg["ppo"]["micro_batch_size"] = 2
        cfg["ppo"]["gen_batch_size"] = 16
        cfg["ppo"]["logprob_chunk_size"] = 2
        cfg["ppo"]["log_every"] = 2
        cfg["grpo"]["batch_size"] = 4
        cfg["grpo"]["group_size"] = 4
        cfg["grpo"]["micro_batch_size"] = 4
        cfg["grpo"]["gen_batch_size"] = 16
        cfg["grpo"]["logprob_chunk_size"] = 2
        cfg["grpo"]["log_every"] = 2

    active_cfg_path = work / "configs" / "active_industrial.yaml"
    active_cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return active_cfg_path, run_tag


def build_child_env(work: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(work)
    env["TOKENIZERS_PARALLELISM"] = "false"

    if not env.get("SWANLAB_API_KEY"):
        try:
            from google.colab import userdata

            key = userdata.get("SWANLAB_API_KEY")
            if key and key.strip():
                env["SWANLAB_API_KEY"] = key.strip()
                print("[SwanLab] Detected Colab cloud sync configuration -> online streaming enabled.", flush=True)
        except Exception:
            print(
                "[SwanLab] Headless CLI session -> recording full local swanlog directory for post-run sync.",
                flush=True,
            )
    return env


def package_results(work: Path) -> None:
    results_dir = Path("/content/results")
    if results_dir.exists():
        shutil.rmtree(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    out_dir = work / "outputs" / "industrial_a100"
    report_path = work / "docs" / "A100_INDUSTRIAL_REPORT.md"

    for json_name in ("base_eval.json", "dpo_metrics.json", "ppo_metrics.json", "grpo_metrics.json"):
        src_f = out_dir / json_name
        assert src_f.is_file(), f"Expected result file missing: {src_f}"
        shutil.copy2(src_f, results_dir / json_name)

    assert report_path.is_file(), f"Expected benchmark report missing: {report_path}"
    shutil.copy2(report_path, results_dir / "A100_INDUSTRIAL_REPORT.md")

    bundle_zip = results_dir / "checkpoints_and_swanlog.zip"
    with zipfile.ZipFile(bundle_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for sub in ("checkpoints", "swanlog"):
            sub_dir = out_dir / sub
            if sub_dir.exists():
                for f in sub_dir.rglob("*"):
                    if f.is_file():
                        zf.write(f, arcname=str(f.relative_to(out_dir)))
        cfg_used = work / "configs" / "active_industrial.yaml"
        if cfg_used.is_file():
            zf.write(cfg_used, arcname="active_industrial.yaml")

    for item in sorted(results_dir.iterdir()):
        print(f"[Prepared Artifact] {item.name} ({item.stat().st_size / 1024:.1f} KB)", flush=True)


def run_streaming_subprocess(
    cmd: list[str], cwd: Path, env: dict[str, str], stage_name: str, t0: float
) -> None:
    """Pipe child stdout/stderr through ipykernel `sys.stdout` line-by-line with 120s heartbeat."""
    with subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    ) as proc:
        assert proc.stdout is not None
        line_q: queue.Queue[str | None] = queue.Queue()

        def _reader() -> None:
            assert proc.stdout is not None
            for ln in proc.stdout:
                line_q.put(ln)
            line_q.put(None)

        threading.Thread(target=_reader, daemon=True).start()
        while True:
            try:
                item = line_q.get(timeout=120.0)
            except queue.Empty:
                elapsed_m = (time.perf_counter() - t0) / 60.0
                print(f"  [Heartbeat] Stage {stage_name} active ({elapsed_m:.1f} min elapsed)...", flush=True)
                continue
            if item is None:
                break
            print(item, end="", flush=True)

        rc = proc.wait()
        if rc != 0:
            raise subprocess.CalledProcessError(rc, cmd)


def main() -> None:
    t_all = time.perf_counter()
    work = stage_workspace()
    active_cfg, run_tag = prepare_hardware_adapted_config(work)
    child_env = build_child_env(work)

    stages = ("base_eval", "dpo", "ppo", "grpo", "report")
    for idx, stg in enumerate(stages, start=1):
        t0 = time.perf_counter()
        print(f"\n==================== [Stage {idx}/{len(stages)}: {stg.upper()}] ====================", flush=True)
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "src.run_campaign",
            "--config",
            str(active_cfg),
            "--stage",
            stg,
            "--swanlab",
            "--run-tag",
            run_tag,
        ]
        run_streaming_subprocess(cmd, cwd=work, env=child_env, stage_name=stg.upper(), t0=t0)
        print(f"==================== [Stage {stg.upper()} completed in {(time.perf_counter() - t0)/60:.1f} min] ====================", flush=True)

    package_results(work)
    print(f"\nALL_STAGES_COMPLETE | Total elapsed: {(time.perf_counter() - t_all)/60:.1f} minutes", flush=True)


if __name__ == "__main__":
    main()
