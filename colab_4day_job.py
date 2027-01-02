"""Managed 4-Day Autonomous Colab GPU Entrypoint (H100 / A100 / L4 / T4 Hardware-Adaptive).

Supports:
1. Explicit-Model Experiments (`experiment.respect_explicit_model: true`, e.g., Scaling Law `0.5B`,
   `1.5B`, `3B` Pure Base runs) — keeps the exact requested `model_name_or_path` and `group_size`
   while automatically tuning `micro_batch_size`, `gen_batch_size`, `logprob_chunk_size`, and
   `gradient_checkpointing` to fit the allocated GPU's VRAM (`H100 80GB`, `A100 40/80GB`, `L4 22.5GB`, `T4 15GB`).
2. Flagship Auto-Tier Experiments (`experiment.flagship_auto_tier: true`) — upgrades automatically
   to `Qwen/Qwen2.5-7B` Pure Base when `H100 / A100 / L4` (`>= 20 GiB`) is allocated, or runs
   `Qwen/Qwen2.5-3B` Pure Base Two-Stage Lossless R1 when `T4` (`15 GiB`) is allocated.
3. All stages: `base_eval`, `dpo`, `grpo`, and `infra_bench`, with 120s heartbeat, WebSocket
   reconnect checkpoint resume (`grpo_resume.pt`), and `exp_summary.json` + `checkpoints_and_swanlog.zip` packaging.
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
        "src_fused_ops.py": "src/fused_ops.py",
        "src_common.py": "src/common.py",
        "src_infra_rollout.py": "src/infra_rollout.py",
        "src_datasets_industrial.py": "src/datasets_industrial.py",
        "src_evaluator.py": "src/evaluator.py",
        "src_tracker.py": "src/tracker.py",
        "src_dpo.py": "src/dpo.py",
        "src_ppo.py": "src/ppo.py",
        "src_grpo.py": "src/grpo.py",
        "src_benchmark_infra.py": "src/benchmark_infra.py",
        "src_run_campaign.py": "src/run_campaign.py",
        "cfg_exp.yaml": "configs/exp_input.yaml",
    }
    for flat_name, rel_dest in file_map.items():
        src_path = Path("/content") / flat_name
        assert src_path.is_file(), f"Missing uploaded file: {src_path}"
        shutil.copy2(src_path, work / rel_dest)
    return work


def _classify_gpu_tag(gpu_name: str, vram_gib: float) -> str:
    up = gpu_name.upper()
    if "H100" in up:
        return "h100"
    if "A100" in up or vram_gib >= 35.0:
        return "a100"
    if "L4" in up or vram_gib >= 20.0:
        return "l4"
    return "t4"


def prepare_hardware_adapted_config(work: Path) -> tuple[Path, dict, str, str, float]:
    assert torch.cuda.is_available(), "CUDA GPU is required for 4-day RL research job!"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    bf16_ok = torch.cuda.is_bf16_supported()
    gpu_short = _classify_gpu_tag(gpu_name, vram_gib)

    cfg_path = work / "configs" / "exp_input.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    exp_meta = cfg.get("experiment", {})
    exp_id = str(exp_meta.get("id", "exp_4day"))
    exp_title = str(exp_meta.get("title", exp_id))
    respect_model = bool(exp_meta.get("respect_explicit_model", True))
    flagship_auto = bool(exp_meta.get("flagship_auto_tier", False))

    print(
        f"[{exp_id}] {exp_title}\n"
        f"[Hardware] GPU={gpu_name} ({gpu_short.upper()}) | VRAM={vram_gib:.2f} GiB | "
        f"BF16={bf16_ok} | PyTorch={torch.__version__}",
        flush=True,
    )

    if flagship_auto:
        if vram_gib >= 35.0 and bf16_ok:
            cfg["model"]["model_name_or_path"] = "Qwen/Qwen2.5-7B"
            cfg["experiment"]["stages"] = ["base_eval", "grpo"]
            cfg["grpo"].pop("init_lora_path", None)
            cfg["grpo"]["lora_relay_mode"] = "merge"
            print(f"[{exp_id}] Flagship Auto-Tier -> H100/A100: Qwen/Qwen2.5-7B Pure Base!", flush=True)
        elif vram_gib >= 20.0 and bf16_ok:
            cfg["model"]["model_name_or_path"] = "Qwen/Qwen2.5-7B"
            cfg["experiment"]["stages"] = ["base_eval", "grpo"]
            cfg["grpo"].pop("init_lora_path", None)
            cfg["grpo"]["lora_relay_mode"] = "merge"
            print(f"[{exp_id}] Flagship Auto-Tier -> L4 22.5GiB: Qwen/Qwen2.5-7B Pure Base (Fused Triton)!", flush=True)
        else:
            cfg["model"]["model_name_or_path"] = "Qwen/Qwen2.5-3B"
            print(f"[{exp_id}] Flagship Auto-Tier -> T4 15GiB: Qwen/Qwen2.5-3B Pure Base Lossless 2-Stage R1!", flush=True)
    elif not respect_model:
        if vram_gib >= 20.0 and bf16_ok:
            cfg["model"]["model_name_or_path"] = "Qwen/Qwen2.5-3B"
        else:
            cfg["model"]["model_name_or_path"] = "Qwen/Qwen2.5-1.5B"

    model_name = str(cfg["model"]["model_name_or_path"])
    cfg["model"]["dtype"] = "bf16" if bf16_ok else "fp32"
    is_7b = "7B" in model_name.upper()
    is_3b = "3B" in model_name.upper()
    is_0p5b = "0.5B" in model_name.upper()

    # Memory-safe batching & chunking tuned to `(model_size, vram_gib)` WITHOUT shrinking `group_size`!
    if vram_gib >= 35.0:
        # H100 80GB or A100 40/80GB
        cfg.setdefault("lora", {})["gradient_checkpointing"] = is_7b
        cfg.setdefault("evaluation", {})["eval_batch_size"] = 16 if is_7b else 32
        if "dpo" in cfg:
            cfg["dpo"]["logprob_chunk_size"] = 2 if is_7b else 4
        if "grpo" in cfg:
            cfg["grpo"]["micro_batch_size"] = 4 if is_7b else 8
            cfg["grpo"]["gen_batch_size"] = 24 if is_7b else 48
            cfg["grpo"]["logprob_chunk_size"] = 2 if is_7b else 4
    elif vram_gib >= 20.0:
        # L4 22.5 GiB
        cfg.setdefault("lora", {})["gradient_checkpointing"] = (is_7b or is_3b)
        if is_7b:
            cfg["lora"]["r"] = 16
            cfg["lora"]["alpha"] = 32
        cfg.setdefault("evaluation", {})["eval_batch_size"] = 12 if is_7b else 24
        if "dpo" in cfg:
            cfg["dpo"]["batch_size"] = 4 if is_7b else int(cfg["dpo"].get("batch_size", 6))
            cfg["dpo"]["logprob_chunk_size"] = 1 if is_7b else 2
        if "grpo" in cfg:
            if is_7b:
                cfg["grpo"]["batch_size"] = 2
            cfg["grpo"]["micro_batch_size"] = 2 if is_7b else 4
            cfg["grpo"]["gen_batch_size"] = 16 if is_7b else 32
            cfg["grpo"]["logprob_chunk_size"] = 1 if is_7b else 2
    else:
        # T4 15 GiB — preserves requested model (`0.5B`, `1.5B`, or `3B`) & `group_size=8` via Fused Triton Logprobs!
        cfg.setdefault("lora", {})["r"] = 16
        cfg["lora"]["alpha"] = 32
        cfg["lora"]["gradient_checkpointing"] = True
        cfg.setdefault("evaluation", {})["eval_batch_size"] = 16 if is_3b else (32 if is_0p5b else 24)
        if "dpo" in cfg:
            cfg["dpo"]["batch_size"] = 4
            cfg["dpo"]["grad_accum_steps"] = 2
            cfg["dpo"]["logprob_chunk_size"] = 1 if is_3b else 2
        if "grpo" in cfg:
            # Keep group_size=8 intact for rich Countdown/GSM8K exploration; adjust prompt batch_size to 3 (24 seqs/step)
            req_g = int(cfg["grpo"].get("group_size", 8))
            cfg["grpo"]["group_size"] = req_g
            cfg["grpo"]["batch_size"] = 2 if (is_3b and req_g >= 8) else min(int(cfg["grpo"].get("batch_size", 3)), 3)
            cfg["grpo"]["micro_batch_size"] = 2 if is_3b else 4
            cfg["grpo"]["gen_batch_size"] = 16 if is_3b else 24
            cfg["grpo"]["logprob_chunk_size"] = 1 if is_3b else 2

    model_slug = Path(model_name).name.lower().replace("qwen2.5-", "qwen")
    run_tag = f"{exp_id}-{gpu_short}-{model_slug}"
    active_cfg_path = work / "configs" / "active_exp.yaml"
    active_cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(
        f"[{exp_id}] Active Run Tag: {run_tag} | Model={model_name} | "
        f"Stages={cfg.get('experiment', {}).get('stages')}",
        flush=True,
    )
    return active_cfg_path, cfg, run_tag, gpu_name, round(vram_gib, 2)


def build_child_env(work: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(work)
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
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
    stages = list(exp_meta.get("stages", []))

    def _read_opt_json(fname: str) -> dict:
        fpath = out_dir / fname
        return json.loads(fpath.read_text(encoding="utf-8")) if fpath.is_file() else {}

    summary = {
        "exp_id": exp_meta.get("id", "exp_4day"),
        "exp_title": exp_meta.get("title", ""),
        "stages": stages,
        "run_tag": run_tag,
        "gpu_name": gpu_name,
        "vram_gib": vram_gib,
        "model_name": cfg["model"]["model_name_or_path"],
        "grpo_config": cfg.get("grpo", {}),
        "dpo_config": cfg.get("dpo", {}),
        "infra_bench_config": cfg.get("infra_bench", {}),
        "stage_durations_min": stage_durations_min,
        "total_elapsed_min": round(total_min, 2),
        "base_eval": _read_opt_json("base_eval.json"),
        "coldstart_eval": _read_opt_json("coldstart_eval.json"),
        "dpo_metrics": _read_opt_json("dpo_metrics.json"),
        "grpo_metrics": _read_opt_json("grpo_metrics.json"),
        "infra_benchmark": _read_opt_json("infra_benchmark.json"),
    }
    if "grpo" in stages:
        assert summary["grpo_metrics"], f"Missing grpo_metrics.json in {out_dir}"
    if "infra_bench" in stages:
        assert summary["infra_benchmark"], f"Missing infra_benchmark.json in {out_dir}"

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
    project = str(cfg.get("industrial", {}).get("swanlab_project", "RL-4Day-Shanghai-Research"))
    stage_durations: dict[str, float] = {}

    out_dir = work / str(cfg["output"]["output_dir"])
    stage_done_files = {
        "base_eval": out_dir / "base_eval.json",
        "dpo": out_dir / "dpo_metrics.json",
        "grpo": out_dir / "grpo_metrics.json",
        "infra_bench": out_dir / "infra_benchmark.json",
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
        elif stg == "infra_bench":
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "src.benchmark_infra",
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
