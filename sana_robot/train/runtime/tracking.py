# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import pyrallis
import torch
from accelerate import Accelerator

SWANLAB_RUN_ID_FILE = "swanlab_run_id"


def _tracker_name(config) -> str:
    return str(getattr(config, "tracker", "wandb") or "none").lower()


def start_tracking(accelerator: Accelerator, config, name: str) -> None:
    """Write the config into the run directory and open the configured experiment tracker (SwanLab or W&B)."""
    work_dir = Path(config.work_dir)
    if accelerator.is_main_process:
        work_dir.mkdir(parents=True, exist_ok=True)
        with open(work_dir / "config.yaml", "w", encoding="utf-8") as stream:
            pyrallis.dump(config, stream)

    tracker = _tracker_name(config)
    if tracker == "wandb":
        accelerator.init_trackers(
            config.wandb_project,
            config=dataclasses.asdict(config),
            init_kwargs={"wandb": {"name": name, "id": name, "resume": "allow"}},
        )
    elif tracker == "swanlab":
        if accelerator.is_main_process:
            import swanlab

            project = getattr(config, "swanlab_project", None) or config.wandb_project
            mode = getattr(config, "swanlab_mode", None)
            id_file = work_dir / SWANLAB_RUN_ID_FILE
            kwargs = dict(
                project=project,
                name=name,
                log_dir=str(work_dir / "swanlog"),
                config=dataclasses.asdict(config),
                on_online_error="offline",
            )
            if mode:
                kwargs["mode"] = mode
            effective_mode = (mode or os.environ.get("SWANLAB_MODE") or "").lower()
            if id_file.exists():
                saved_id = id_file.read_text(encoding="utf-8").strip()
                if saved_id and effective_mode not in ("offline", "disabled", "local"):
                    kwargs["id"] = saved_id
                    kwargs["resume"] = "allow"
            run = swanlab.init(**kwargs)
            run_id = getattr(run, "id", None)
            if run_id:
                id_file.write_text(str(run_id), encoding="utf-8")
    elif tracker != "none":
        raise ValueError(f"Unsupported tracker: {tracker!r} (expected 'swanlab', 'wandb', or 'none').")


def log_metrics(
    accelerator: Accelerator, config, logs: dict, step: int, max_steps: int, step_time_s: float | None = None
) -> None:
    """Send step metrics to the configured tracker and print a concise progress line on rank 0."""
    if step_time_s is not None:
        logs["step_time_s"] = step_time_s
    tracker = _tracker_name(config)
    if tracker == "wandb":
        accelerator.log(logs, step=step)
    elif tracker == "swanlab" and accelerator.is_main_process:
        import swanlab

        swanlab.log(logs, step=step)

    if accelerator.is_main_process:
        parts = [
            f"[step {step}/{max_steps} | ep {logs.get('epoch', '?')}]",
            f"loss={logs['loss']:.4f} (v={logs['video_loss']:.4f} a={logs['action_loss']:.4f})",
            f"lr={logs['learning_rate']:.2e}",
            f"gnorm={logs['gradient_norm']:.2f}",
        ]
        if step_time_s is not None and step_time_s > 0:
            eta_h = (max_steps - step) * step_time_s / 3600.0
            parts.append(f"{step_time_s:.2f}s/step")
            parts.append(f"ETA {eta_h:.1f}h")
        print(" | ".join(parts), flush=True)


def finish_tracking(accelerator: Accelerator, config) -> None:
    """Close the configured tracker cleanly."""
    tracker = _tracker_name(config)
    if tracker == "swanlab" and accelerator.is_main_process:
        import swanlab

        swanlab.finish()
    accelerator.end_training()


def step_logs(accelerator: Accelerator, losses: dict, norms: dict, groups, learning_rate: float) -> dict:
    """Return the log row of a step: the losses averaged over the ranks, the learning rate and the gradient norms."""
    names = ("loss", "video_loss", "action_loss")
    values = accelerator.gather(torch.stack([losses[name].detach().float() for name in names])[None]).mean(dim=0)
    logs = dict(zip(names, values.tolist()))
    logs["learning_rate"] = learning_rate
    logs["gradient_norm"] = float(norms["gradient_norm"])
    logs["gradient_norm_after_group_clip"] = float(norms["clipped_norm"])
    for name, value in zip(groups.names, norms["group_norms"].tolist()):
        logs[f"gradient_norm/{name}"] = value
    for name, value in zip(groups.clip_names, norms["clip_scales"].tolist()):
        logs[f"clip_scale/{name}"] = value
    return logs
