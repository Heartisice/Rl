"""Managed Multi-Card Colab GPU Entrypoint for Parallel GRPO Ablation & Two-Stage R1 Relay.

Each parallel `colab-live.ps1 gpu-job` slot uploads one experiment YAML as `content/cfg_exp.yaml`,
runs its configured stages (`base_eval -> [dpo] -> grpo`) with live line-by-line stdout streaming
and 120s heartbeat, and packages `exp_summary.json` + `checkpoints_and_swanlog.zip` for download.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
import zipfile

import torch
import yaml


def terminate_orphan_child_if_any(work: Path) -> None:
    pid_file = work / "active_child.pid"
    if not pid_file.is_file():
        return
    try:
        old_pid = int(pid_file.read_text(encoding="utf-8").strip())
        if Path(f"/proc/{old_pid}").exists():
            print(f"[Reconnect] Terminating previous child PID {old_pid} to free GPU VRAM...", flush=True)
            os.kill(old_pid, signal.SIGTERM)
            time.sleep(4.0)
    except Exception:
        pass
    if pid_file.exists():
        pid_file.unlink()


def stage_workspace() -> Path:
    work = Path("/content/rl_work")
    terminate_orphan_child_if_any(work)
    (work / "src").mkdir(parents=True, exist_ok=True)
    (work / "configs").mkdir(parents=True, exist_ok=True)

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
        "cfg_exp.yaml": "configs/exp_input.yaml",
    }
    for flat_name, rel_dest in file_map.items():
        src_path = Path("/content") / flat_name
        assert src_path.is_file(), f"Missing uploaded file: {src_path}"
        shutil.copy2(src_path, work / rel_dest)
    return work


def prepare_hardware_adapted_config(work: Path) -> tuple[Path, dict, str, str, float]:
    assert torch.cuda.is_available(), "CUDA GPU is required for multi-card RL job!"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    bf16_ok = torch.cuda.is_bf16_supported()

    cfg_path = work / "configs" / "exp_input.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    exp_meta = cfg.get("experiment", {})
    exp_id = str(exp_meta.get("id", "exp_grpo"))
    exp_title = str(exp_meta.get("title", exp_id))

    print(
        f"[{exp_id}] {exp_title}\n"
        f"[Hardware] GPU={gpu_name} | VRAM={vram_gib:.2f} GiB | BF16={bf16_ok} | PyTorch={torch.__version__}",
        flush=True,
    )

    if vram_gib >= 35.0 and bf16_ok:
        hw_tier = "a100-3b-base"
        print(f"[{exp_id}] Tier 1 (A100): Qwen/Qwen2.5-3B Pure Base BF16", flush=True)
    elif vram_gib >= 20.0 and bf16_ok:
        hw_tier = "l4-3b-base"
        print(f"[{exp_id}] Tier 2 (L4 22.5GiB): Qwen/Qwen2.5-3B Pure Base BF16", flush=True)
        cfg["model"]["model_name_or_path"] = "Qwen/Qwen2.5-3B"
        cfg["model"]["dtype"] = "bf16"
        cfg["evaluation"]["eval_batch_size"] = 24
        if "dpo" in cfg:
            cfg["dpo"]["logprob_chunk_size"] = 2
        cfg["grpo"]["micro_batch_size"] = 4
        cfg["grpo"]["gen_batch_size"] = 24
        cfg["grpo"]["logprob_chunk_size"] = 2
    else:
        hw_tier = "t4-1.5b-base"
        print(f"[{exp_id}] Tier 3 (T4 15GiB): Qwen/Qwen2.5-1.5B Pure Base BF16", flush=True)
        cfg["model"]["model_name_or_path"] = "Qwen/Qwen2.5-1.5B"
        cfg["model"]["dtype"] = "bf16" if bf16_ok else "fp32"
        cfg["lora"]["r"] = 16
        cfg["lora"]["alpha"] = 32
        cfg["lora"]["gradient_checkpointing"] = True
        cfg["evaluation"]["eval_batch_size"] = 24
        if "dpo" in cfg:
            cfg["dpo"]["batch_size"] = 4
            cfg["dpo"]["logprob_chunk_size"] = 2
        cfg["grpo"]["batch_size"] = 4
        cfg["grpo"]["group_size"] = 4
        cfg["grpo"]["micro_batch_size"] = 4
        cfg["grpo"]["gen_batch_size"] = 16
        cfg["grpo"]["logprob_chunk_size"] = 2

    run_tag = f"{exp_id}-{hw_tier}"
    active_cfg_path = work / "configs" / "active_exp.yaml"
    active_cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return active_cfg_path, cfg, run_tag, gpu_name, round(vram_gib, 2)


def build_child_env(work: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(work)
    env["TOKENIZERS_PARALLELISM"] = "false"
    return env


def run_streaming_subprocess(
    cmd: list[str], cwd: Path, env: dict[str, str], stage_name: str, t0: float
) -> None:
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
        (cwd / "active_child.pid").write_text(str(proc.pid), encoding="utf-8")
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
        pid_f = cwd / "active_child.pid"
        if pid_f.exists():
            pid_f.unlink()
        if rc != 0:
            raise subprocess.CalledProcessError(rc, cmd)


def package_results(
    work: Path,
    cfg: dict,
    run_tag: str,
    gpu_name: str,
    vram_gib: float,
    stage_durations_min: dict[str, float],
    total_min: float,
) -> None:
    results_dir = Path("/content/results")
    if results_dir.exists():
        shutil.rmtree(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    out_dir = work / str(cfg["output"]["output_dir"])
    exp_meta = cfg.get("experiment", {})

    def _read_opt_json(fname: str) -> dict:
        fpath = out_dir / fname
        return json.loads(fpath.read_text(encoding="utf-8")) if fpath.is_file() else {}

    summary = {
        "exp_id": exp_meta.get("id", "exp_grpo"),
        "exp_title": exp_meta.get("title", ""),
        "stages": exp_meta.get("stages", []),
        "run_tag": run_tag,
        "gpu_name": gpu_name,
        "vram_gib": vram_gib,
        "model_name": cfg["model"]["model_name_or_path"],
        "grpo_config": cfg.get("grpo", {}),
        "dpo_config": cfg.get("dpo", {}),
        "stage_durations_min": stage_durations_min,
        "total_elapsed_min": round(total_min, 2),
        "base_eval": _read_opt_json("base_eval.json"),
        "coldstart_eval": _read_opt_json("coldstart_eval.json"),
        "dpo_metrics": _read_opt_json("dpo_metrics.json"),
        "grpo_metrics": _read_opt_json("grpo_metrics.json"),
    }
    assert summary["grpo_metrics"], f"Missing grpo_metrics.json in {out_dir}"
    (results_dir / "exp_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    bundle_zip = results_dir / "checkpoints_and_swanlog.zip"
    with zipfile.ZipFile(bundle_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for sub in ("checkpoints", "swanlog"):
            sub_dir = out_dir / sub
            if sub_dir.exists():
                for f in sub_dir.rglob("*"):
                    if f.is_file():
                        zf.write(f, arcname=str(f.relative_to(out_dir)))
        active_cfg = work / "configs" / "active_exp.yaml"
        if active_cfg.is_file():
            zf.write(active_cfg, arcname="active_exp.yaml")

    for item in sorted(results_dir.iterdir()):
        print(f"[Prepared Artifact] {item.name} ({item.stat().st_size / 1024:.1f} KB)", flush=True)


def main() -> None:
    t_all = time.perf_counter()
    work = stage_workspace()
    active_cfg, cfg, run_tag, gpu_name, vram_gib = prepare_hardware_adapted_config(work)
    child_env = build_child_env(work)

    stages = list(cfg.get("experiment", {}).get("stages", ["base_eval", "grpo"]))
    exp_id = str(cfg.get("experiment", {}).get("id", "exp"))
    stage_durations: dict[str, float] = {}

    out_dir = work / str(cfg["output"]["output_dir"])
    stage_done_files = {
        "base_eval": out_dir / "base_eval.json",
        "dpo": out_dir / "dpo_metrics.json",
        "grpo": out_dir / "grpo_metrics.json",
    }

    for idx, stg in enumerate(stages, start=1):
        done_f = stage_done_files.get(stg)
        if done_f is not None and done_f.is_file():
            print(f"[Reconnect Resume] Stage {stg.upper()} already completed ({done_f.name}), skipping.", flush=True)
            stage_durations[stg] = 0.0
            continue
        t0 = time.perf_counter()
        print(
            f"\n==================== [{exp_id} | Stage {idx}/{len(stages)}: {stg.upper()}] ====================",
            flush=True,
        )
        if stg == "grpo":
            # Call `src.grpo` directly with clean `--run-name` matching `run_tag` for SwanLab clarity
            project = str(cfg.get("industrial", {}).get("swanlab_project", "RL-MultiCard-GRPO-Study"))
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "src.grpo",
                "--config",
                str(active_cfg),
                "--swanlab",
                "--swanlab-project",
                project,
                "--run-name",
                run_tag,
            ]
        else:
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
        run_streaming_subprocess(cmd, cwd=work, env=child_env, stage_name=f"{exp_id}:{stg.upper()}", t0=t0)
        dur_m = round((time.perf_counter() - t0) / 60.0, 2)
        stage_durations[stg] = dur_m
        print(
            f"==================== [{exp_id} | Stage {stg.upper()} completed in {dur_m:.1f} min] ====================",
            flush=True,
        )

    total_m = (time.perf_counter() - t_all) / 60.0
    package_results(work, cfg, run_tag, gpu_name, vram_gib, stage_durations, total_m)
    print(f"\nALL_STAGES_COMPLETE [{exp_id}] | Total elapsed: {total_m:.1f} minutes", flush=True)


if __name__ == "__main__":
    main()
