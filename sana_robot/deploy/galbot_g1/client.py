# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
#
# SPDX-License-Identifier: Apache-2.0

"""Galbot G1 real-robot inference client for remote SANA-Robot-AR (``sana_robot.deploy.server``).

Connects over TCP (``SANAROBT`` binary protocol, ``TCP_NODELAY=1``) to a remote GPU policy server,
collects live 3-camera RGB images and 46D raw physical state (14 arm joints, 2 meter grippers,
18D ``torso_ros`` SANA-flange end-effector poses from live TF, and 12D raw wrist force/torque),
and executes 35D absolute action chunks (dual-arm joints, grippers, and chassis ``wz``) with
linear joint interpolation and motion safety limits.

Usage (from the repository root):
  # 1. Dry-run check (real cameras/joints/TF/wrist F/T -> remote server; no motor commands):
  bash scripts/deploy/galbot_g1_client.sh --host <GPU_IP> --port 8000 --task 1 --dry-run

  # 2. Live execution (Task 1: right arm soft parcel + rotate left):
  bash scripts/deploy/galbot_g1_client.sh --host <GPU_IP> --port 8000 --task 1

  # 3. Arms-only live execution (disable chassis rotation) or custom instruction:
  bash scripts/deploy/galbot_g1_client.sh --host <GPU_IP> --port 8000 --task 3 --no-chassis
  bash scripts/deploy/galbot_g1_client.sh --host <GPU_IP> --port 8000 --instruction "..."
"""

from __future__ import annotations

import argparse
import logging
import signal
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from sana_robot.deploy.galbot_g1.protocol import (
    AsyncFramePusher,
    GalbotPolicyClient,
    episode_summary,
    validate_galbot_g1_description,
)
from sana_robot.deploy.galbot_g1.robot import (
    ARM_INDICES_14,
    ARM_JOINT_NAMES_14,
    CHASSIS_WZ_INDEX_35,
    COMMAND_DIM_35,
    EEF_END_INDEX,
    EEF_START_INDEX,
    LEFT_GRIPPER_INDEX,
    RIGHT_GRIPPER_INDEX,
    GalbotG1Config,
    GalbotG1Robot,
    SafetyLimitError,
    SensorTimeoutError,
)

logger = logging.getLogger("sana_galbot_g1_client")

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LOG_DIR = REPO_ROOT / "output" / "galbot_g1_logs"

# Verbatim training task instructions from galbot_g1_sana_46s_35a.yaml.
TASK_PRESETS: dict[int, tuple[str, str]] = {
    1: (
        "task1_right_parcel_rotate",
        "Use the right arm to pick up the soft parcel, rotate left, and place it onto the left conveyor belt",
    ),
    2: (
        "task2_bimanual_box_rotate",
        "Use both arms to lift the cardboard box, rotate left, and place it onto the left conveyor belt",
    ),
    3: (
        "task3_left_parcel_static",
        "Use the left arm to pick up the soft parcel and place it onto the left conveyor belt",
    ),
}


def resolve_task_instruction(task: int | None, instruction: str | None) -> tuple[str, str]:
    """Resolve CLI ``--task`` (1|2|3) or custom ``--instruction``."""
    if instruction is not None and instruction.strip():
        return "custom", instruction.strip()
    if task is None:
        presets = "\n".join(f"  --task {k}: {v[1]}" for k, v in sorted(TASK_PRESETS.items()))
        raise ValueError(f"Must specify --task {{1,2,3}} or --instruction:\n{presets}")
    tid = int(task)
    if tid not in TASK_PRESETS:
        raise ValueError(f"Invalid --task={tid}; expected 1, 2, or 3")
    return TASK_PRESETS[tid]


def _format_state_46d_report(state_46d: np.ndarray, delays_ms: dict[str, float]) -> str:
    s = np.asarray(state_46d, dtype=np.float64).reshape(46)
    lines = [
        "=== Initial 46D State Verification (raw physical units) ===",
        f"  left_arm_q (rad) : {np.round(s[0:7], 4).tolist()}",
        f"  left_gripper (m) : {s[7]:.4f}",
        f"  right_arm_q (rad): {np.round(s[8:15], 4).tolist()}",
        f"  right_gripper (m): {s[15]:.4f}",
        f"  left_eef torso_ros xyz (m) : {np.round(s[16:19], 4).tolist()}",
        f"  left_eef sana rot6d        : {np.round(s[19:25], 4).tolist()}",
        f"  right_eef torso_ros xyz (m): {np.round(s[25:28], 4).tolist()}",
        f"  right_eef sana rot6d       : {np.round(s[28:34], 4).tolist()}",
        f"  left_wrist_ft (N, N*m)     : {np.round(s[34:40], 3).tolist()}",
        f"  right_wrist_ft (N, N*m)    : {np.round(s[40:46], 3).tolist()}",
        "  sensor_delays (ms)         : " + ", ".join(f"{k}={v:.1f}" for k, v in sorted(delays_ms.items())),
    ]
    return "\n".join(lines)


def _format_chunk_report(
    *,
    chunk: int,
    commands: np.ndarray,
    generate_ms: float,
    late_ms: float | None,
    measured_46d: np.ndarray,
    startup_jump_threshold_rad: float,
    fk_checker: Any | None = None,
    detailed: bool = False,
) -> str:
    cmd0 = np.asarray(commands[0], dtype=np.float64).reshape(COMMAND_DIM_35)
    meas = np.asarray(measured_46d, dtype=np.float64).reshape(46)

    pred_arm0 = cmd0[list(ARM_INDICES_14)]
    meas_arm = meas[list(ARM_INDICES_14)]
    arm_diff0 = pred_arm0 - meas_arm
    abs_diff0 = np.abs(arm_diff0)
    worst_i = int(np.argmax(abs_diff0))
    max_diff = float(abs_diff0[worst_i])
    worst_name = ARM_JOINT_NAMES_14[worst_i]

    wz_all = np.asarray(commands[:, CHASSIS_WZ_INDEX_35], dtype=np.float64)
    lg_all = np.asarray(commands[:, LEFT_GRIPPER_INDEX], dtype=np.float64)
    rg_all = np.asarray(commands[:, RIGHT_GRIPPER_INDEX], dtype=np.float64)

    late_str = "" if late_ms is None else f" late={late_ms:.1f}ms"
    jump_flag = " [EXCEEDS STARTUP THRESHOLD!]" if (chunk == 0 and max_diff > startup_jump_threshold_rad) else ""

    lines = [
        f"[Chunk #{chunk}] n={len(commands)} gen={generate_ms:.1f}ms{late_str} | "
        f"step0 max_arm_diff={max_diff:.4f}rad ({worst_name}){jump_flag} | "
        f"grip L={meas[7]:.4f}->{cmd0[7]:.4f}m (range [{lg_all.min():.4f},{lg_all.max():.4f}]) "
        f"R={meas[15]:.4f}->{cmd0[15]:.4f}m (range [{rg_all.min():.4f},{rg_all.max():.4f}]) | "
        f"chassis_wz step0={cmd0[34]:+.4f} range=[{wz_all.min():+.4f},{wz_all.max():+.4f}] mean={wz_all.mean():+.4f} rad/s"
    ]

    pred_eef0 = cmd0[EEF_START_INDEX:EEF_END_INDEX]
    meas_eef = meas[EEF_START_INDEX:EEF_END_INDEX]
    l_tf_mm = float(np.linalg.norm(pred_eef0[0:3] - meas_eef[0:3]) * 1000.0)
    r_tf_mm = float(np.linalg.norm(pred_eef0[9:12] - meas_eef[9:12]) * 1000.0)
    l_r6_diff = float(np.max(np.abs(pred_eef0[3:9] - meas_eef[3:9])))
    r_r6_diff = float(np.max(np.abs(pred_eef0[12:18] - meas_eef[12:18])))
    eef_line = (
        f"  EEF[0] vs live TF: L_pos={l_tf_mm:.1f}mm L_r6={l_r6_diff:.4f} | "
        f"R_pos={r_tf_mm:.1f}mm R_r6={r_r6_diff:.4f}"
    )
    if fk_checker is not None:
        try:
            fk_pred = fk_checker.compute_dual_arm_18d(pred_arm0)
            fk_l_mm = float(np.linalg.norm(pred_eef0[0:3] - fk_pred[0:3]) * 1000.0)
            fk_r_mm = float(np.linalg.norm(pred_eef0[9:12] - fk_pred[9:12]) * 1000.0)
            fk_r6 = float(
                max(
                    np.max(np.abs(pred_eef0[3:9] - fk_pred[3:9])),
                    np.max(np.abs(pred_eef0[12:18] - fk_pred[12:18])),
                )
            )
            eef_line += f" || pred_EEF vs URDF_FK(pred_q): L={fk_l_mm:.1f}mm R={fk_r_mm:.1f}mm max_r6={fk_r6:.4f}"
        except Exception as exc:
            eef_line += f" || URDF_FK err: {exc}"
    lines.append(eef_line)

    if detailed:
        lines.append(f"  {'Joint':<20} {'Measured':>10} {'Pred[0]':>10} {'Diff':>10}")
        for idx, name in enumerate(ARM_JOINT_NAMES_14):
            mark = "  <-- !" if abs_diff0[idx] > startup_jump_threshold_rad else ""
            lines.append(f"  {name:<20} {meas_arm[idx]:>10.4f} {pred_arm0[idx]:>10.4f} {arm_diff0[idx]:>+10.4f}{mark}")
        lines.append(f"  {'left_arm_gripper':<20} {meas[7]:>10.4f} {cmd0[7]:>10.4f} {cmd0[7] - meas[7]:>+10.4f}")
        lines.append(f"  {'right_arm_gripper':<20} {meas[15]:>10.4f} {cmd0[15]:>10.4f} {cmd0[15] - meas[15]:>+10.4f}")
        lines.append(f"  {'chassis_wz (rad/s)':<20} {0.0:>10.4f} {cmd0[34]:>10.4f} {cmd0[34]:>+10.4f}")
    return "\n".join(lines)


def _validate_plan_commands(commands: np.ndarray, chunk: int) -> np.ndarray:
    arr = np.asarray(commands, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] != COMMAND_DIM_35:
        raise ValueError(f"Chunk #{chunk} commands shape mismatch: got {arr.shape}, expected [n > 0, {COMMAND_DIM_35}]")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Chunk #{chunk} commands contain NaN/Inf values")
    return arr


def run_sana_episode(
    policy: GalbotPolicyClient,
    robot: GalbotG1Robot,
    instruction: str,
    *,
    control_steps: int = 0,
    duration_s: float = 0.0,
    paced: bool = True,
    stop_event: threading.Event | None = None,
    next_plan_stop_s: float = 0.05,
    next_plan_timeout_s: float = 30.0,
    async_push: bool = True,
    max_pending_pushes: int = 4,
) -> dict[str, Any]:
    """Execute one episode following the ``start`` / ``push_frame`` / ``next_plan`` protocol cadence."""
    if stop_event is None:
        stop_event = threading.Event()

    fps = float(policy.description["fps"])
    stride = int(policy.description["video_frame_stride"])
    async_delay = int(policy.description["async_delay_steps"])
    synchronous = async_delay == 0

    generate_ms: list[float] = []
    late_ms: list[float] = []
    sync_push_ms: list[float] = []
    sync_tx_bytes: list[int] = []
    observation = None
    pusher: AsyncFramePusher | None = None

    clock = started = time.perf_counter()
    loop_elapsed_s: float | None = None
    step = 0
    reason = "completed"
    failure: str | None = None

    try:
        obs0 = robot.read_observation()
        logger.info("\n%s", _format_state_46d_report(obs0.state_46d, obs0.ages_ms))

        start_logged = [0.0]

        def _on_start_wait(elapsed_s: float) -> None:
            if elapsed_s - start_logged[0] >= 5.0:
                start_logged[0] = elapsed_s
                logger.info(
                    "[SANA] Waiting for start() chunk 0 (%.1fs elapsed; server warming up task)...", elapsed_s
                )

        enc_desc = f"jpeg(q={policy.jpeg_quality})" if policy.image_encoding == "jpeg" else "raw"
        logger.info(
            "[SANA] Calling start(instruction=%r) | mode=%s(async_delay=%d) fps=%.1f stride=%d | encoding=%s async_push=%s",
            instruction,
            "SYNC" if synchronous else "ASYNC_MEMORY_RTC",
            async_delay,
            fps,
            stride,
            enc_desc,
            async_push,
        )
        plan = policy.start(
            instruction,
            obs0.images,
            obs0.state_46d,
            stop_event=stop_event,
            on_wait_tick=_on_start_wait,
        )
        commands = _validate_plan_commands(plan.commands, plan.chunk)

        logger.info(
            "\n%s",
            _format_chunk_report(
                chunk=plan.chunk,
                commands=commands,
                generate_ms=plan.generate_ms,
                late_ms=None,
                measured_46d=obs0.state_46d,
                startup_jump_threshold_rad=robot.config.startup_jump_threshold_rad,
                fk_checker=robot.fk_checker,
                detailed=True,
            ),
        )

        if async_push:
            pusher = AsyncFramePusher(
                policy,
                max_pending=max_pending_pushes,
                rpc_timeout_s=next_plan_timeout_s,
                stop_event=stop_event,
            )

        queue = list(commands)
        cur_chunk = plan.chunk
        step_in_chunk = 0
        generate_ms.append(float(plan.generate_ms))
        clock = started = time.perf_counter()

        while not stop_event.is_set():
            if control_steps > 0 and step >= int(control_steps):
                reason = "control_steps_reached"
                break
            if duration_s > 0.0 and (time.perf_counter() - started) >= float(duration_s):
                reason = "duration_reached"
                break

            if not queue:
                # Zero chassis rotation and hold arms before blocking synchronous inference,
                # or when waiting for pending pushes / next_plan exceeds next_plan_stop_s.
                held_for_wait = [False]
                if synchronous:
                    robot.hold(hard_stop_base=False)
                    held_for_wait[0] = True

                def _on_next_plan_wait(elapsed_s: float) -> None:
                    if not held_for_wait[0] and elapsed_s >= float(next_plan_stop_s):
                        held_for_wait[0] = True
                        logger.warning(
                            "[SANA] next_plan() waited %.0fms (>= %.0fms) -> zeroed chassis wz=0.0 & holding arms",
                            elapsed_s * 1000.0,
                            float(next_plan_stop_s) * 1000.0,
                        )
                        robot.hold(hard_stop_base=False)

                waited = time.perf_counter()
                if synchronous and observation is not None:
                    if pusher is not None:
                        pusher.submit(
                            observation.images,
                            observation.state_46d,
                            timeout=next_plan_timeout_s,
                            stop_event=stop_event,
                            on_wait_tick=_on_next_plan_wait,
                        )
                    else:
                        t_p = time.perf_counter()
                        policy.push_frame(observation.images, observation.state_46d, stop_event=stop_event)
                        sync_push_ms.append((time.perf_counter() - t_p) * 1000.0)
                        sync_tx_bytes.append(policy.last_tx_bytes)
                    observation = None

                if pusher is not None:
                    pusher.flush(
                        timeout=next_plan_timeout_s,
                        stop_event=stop_event,
                        on_wait_tick=_on_next_plan_wait,
                    )

                plan = policy.next_plan(
                    timeout=next_plan_timeout_s,
                    stop_event=stop_event,
                    on_wait_tick=_on_next_plan_wait,
                )
                stall = time.perf_counter() - waited
                commands = _validate_plan_commands(plan.commands, plan.chunk)
                late_ms.append(stall * 1000.0)
                generate_ms.append(float(plan.generate_ms))
                clock += stall
                queue = list(commands)
                cur_chunk = plan.chunk
                step_in_chunk = 0

                meas_for_log = robot.last_state_46d if robot.last_state_46d is not None else obs0.state_46d
                logger.info(
                    "%s",
                    _format_chunk_report(
                        chunk=plan.chunk,
                        commands=commands,
                        generate_ms=plan.generate_ms,
                        late_ms=stall * 1000.0,
                        measured_46d=meas_for_log,
                        startup_jump_threshold_rad=robot.config.startup_jump_threshold_rad,
                        fk_checker=robot.fk_checker,
                        detailed=robot.config.dry_run and plan.chunk <= 2,
                    ),
                )

            command = queue.pop(0)
            following = queue[0] if queue else None
            robot.send_command(command, following, chunk_index=cur_chunk, step_in_chunk=step_in_chunk)
            step_in_chunk += 1

            # Surface any background push_frame failure immediately on the control thread.
            if pusher is not None:
                pusher.check_error()

            # Enqueue or send pending observation after dispatching this step's command.
            if observation is not None:
                if pusher is not None:
                    held_for_push = [False]

                    def _on_push_backpressure(wait_s: float) -> None:
                        if not held_for_push[0] and wait_s >= float(next_plan_stop_s):
                            held_for_push[0] = True
                            logger.warning(
                                "[SANA] Async push_frame queue full for %.0fms (>= %.0fms) -> zeroed chassis wz=0.0 & holding arms",
                                wait_s * 1000.0,
                                float(next_plan_stop_s) * 1000.0,
                            )
                            robot.hold(hard_stop_base=False)

                    pusher.submit(
                        observation.images,
                        observation.state_46d,
                        timeout=next_plan_timeout_s,
                        stop_event=stop_event,
                        on_wait_tick=_on_push_backpressure,
                    )
                else:
                    t_p = time.perf_counter()
                    policy.push_frame(observation.images, observation.state_46d, stop_event=stop_event)
                    sync_push_ms.append((time.perf_counter() - t_p) * 1000.0)
                    sync_tx_bytes.append(policy.last_tx_bytes)
                observation = None

            if paced:
                sleep_s = clock + (step + 1) / fps - time.perf_counter()
                if sleep_s > 0.0:
                    if stop_event.wait(sleep_s):
                        reason = "interrupted"
                        step += 1
                        break
                elif sleep_s < -2.0 / fps:
                    # Re-anchor the loop clock after a transient delay to prevent bursting steps back-to-back.
                    clock = time.perf_counter() - (step + 1) / fps

            step += 1
            more_steps = (control_steps <= 0 or step < int(control_steps)) and (
                duration_s <= 0.0 or (time.perf_counter() - started) < float(duration_s)
            )
            if step % stride == 0 and more_steps and not stop_event.is_set():
                observation = robot.read_observation()

        loop_elapsed_s = max(1e-6, time.perf_counter() - started)
        if stop_event.is_set() and reason == "completed":
            reason = "interrupted"
        elif pusher is not None and not stop_event.is_set():
            pusher.flush(timeout=min(float(next_plan_timeout_s), 5.0), stop_event=stop_event)
    except (KeyboardInterrupt, InterruptedError):
        reason = "interrupted"
        logger.warning("[SANA] Episode interrupted by user signal; zeroing chassis and holding arms...")
    except (SafetyLimitError, SensorTimeoutError) as exc:
        reason = f"safety_stop: {type(exc).__name__}"
        failure = str(exc)
        logger.error("[SANA] SAFETY STOP (%s): %s", type(exc).__name__, exc)
    except (ConnectionError, TimeoutError, OSError, RuntimeError, ValueError) as exc:
        reason = f"comm_or_runtime_error: {type(exc).__name__}"
        failure = str(exc)
        logger.error("[SANA] Communication/runtime failure (%s): %s", type(exc).__name__, exc)
    finally:
        if pusher is not None:
            pusher.close()
        # Always guarantee wz = 0.0, stop_base(), and arm hold on exit.
        try:
            robot.hold(hard_stop_base=True)
        except Exception:
            logger.exception("[SANA] Final robot.hold() failed during episode teardown")

    elapsed_s = loop_elapsed_s if loop_elapsed_s is not None else max(1e-6, time.perf_counter() - started)
    push_ms = list(pusher.push_ms) if pusher is not None else sync_push_ms
    tx_bytes = list(pusher.tx_bytes) if pusher is not None else sync_tx_bytes
    result: dict[str, Any] = {
        "reason": reason,
        "failure": failure,
        "control_steps": step,
        "chunks": len(generate_ms),
        "generate_ms": generate_ms,
        "late_ms": late_ms,
        "push_ms": push_ms,
        "push_tx_kb": [b / 1024.0 for b in tx_bytes],
        "seconds": elapsed_s,
    }
    base_summary = (
        episode_summary(result, step)
        if generate_ms
        else f"{step} control steps in {elapsed_s:.1f} s, 0 chunks"
    )
    if push_ms:
        med_push = float(np.median(push_ms))
        max_push = float(max(push_ms))
        med_kb = float(np.median(result["push_tx_kb"])) if result["push_tx_kb"] else 0.0
        result["summary_line"] = (
            f"{base_summary} | {step / elapsed_s:.1f} Hz | "
            f"push_frame({policy.image_encoding}, ~{med_kb:.1f}KB): P50={med_push:.1f}ms max={max_push:.1f}ms"
        )
    else:
        result["summary_line"] = base_summary
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    srv_grp = p.add_argument_group("Remote SANA-Robot-AR server")
    srv_grp.add_argument("--host", type=str, required=True, help="Remote GPU policy server IP or hostname")
    srv_grp.add_argument("--port", type=int, default=8000, help="Remote GPU policy server TCP port (default: 8000)")
    srv_grp.add_argument(
        "--start-timeout",
        type=float,
        default=600.0,
        help="Timeout (s) for initial start() call including CUDA graph capture (default: 600)",
    )
    srv_grp.add_argument(
        "--rpc-timeout",
        type=float,
        default=30.0,
        help="Timeout (s) for push_frame() and next_plan() calls (default: 30)",
    )
    srv_grp.add_argument(
        "--next-plan-stop-ms",
        type=float,
        default=50.0,
        help="In async mode, zero chassis wz=0 and hold arms if next_plan() waits longer than this ms (default: 50)",
    )
    srv_grp.add_argument(
        "--image-encoding",
        choices=("auto", "jpeg", "raw"),
        default="auto",
        help="Image wire format: auto (use jpeg if server supports it, else raw), jpeg, or raw (default: auto)",
    )
    srv_grp.add_argument(
        "--jpeg-quality",
        type=int,
        default=92,
        help="JPEG compression quality [1..100] when using jpeg encoding (default: 92)",
    )
    srv_grp.add_argument(
        "--sync-push",
        action="store_true",
        help="Send push_frame synchronously on the control thread instead of using the background sender thread",
    )

    task_grp = p.add_argument_group("Task instruction (must match training verbatim)")
    task_grp.add_argument(
        "--task",
        type=int,
        choices=(1, 2, 3),
        default=None,
        help=(
            "Built-in task preset: "
            "1=right arm soft parcel + rotate left, "
            "2=bimanual cardboard box + rotate left, "
            "3=left arm static soft parcel"
        ),
    )
    task_grp.add_argument(
        "--instruction",
        type=str,
        default=None,
        help="Custom natural-language instruction string (overrides --task)",
    )

    run_grp = p.add_argument_group("Execution and pacing")
    run_grp.add_argument(
        "--dry-run",
        action="store_true",
        help="Send real cameras + 46D state to server and print chunk diffs & latency without actuating motors",
    )
    run_grp.add_argument(
        "--control-steps",
        type=int,
        default=None,
        help="Number of 30 Hz control steps to run (default: 96 in --dry-run, 0=unlimited in live mode)",
    )
    run_grp.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Maximum episode duration in seconds (0 = unlimited; default: 0)",
    )
    run_grp.add_argument(
        "--dispatch-hz",
        type=float,
        default=120.0,
        help="Low-level arm joint streaming rate in Hz; > server fps enables linear interpolation between command and following (default: 120; set 30 to disable)",
    )
    run_grp.add_argument(
        "--unpaced",
        action="store_true",
        help="Dry-run benchmarking only: run without 30 Hz wall-clock pacing (disallowed in live mode)",
    )

    safe_grp = p.add_argument_group("Motion safety limits")
    safe_grp.add_argument(
        "--startup-policy",
        choices=("smooth", "reject"),
        default="smooth",
        help="Action when chunk 0 step-0 arm target exceeds --startup-jump-threshold-rad: smooth ramp or reject (default: smooth)",
    )
    safe_grp.add_argument(
        "--startup-jump-threshold-rad",
        type=float,
        default=0.25,
        help="Maximum allowed initial-frame joint deviation in rad (default: 0.25)",
    )
    safe_grp.add_argument(
        "--startup-hard-abort-rad",
        type=float,
        default=1.50,
        help="Abort threshold for initial-frame joint deviation even in smooth mode (0 disables; default: 1.50)",
    )
    safe_grp.add_argument(
        "--startup-approach-speed",
        type=float,
        default=0.25,
        help="Joint transition speed during smooth startup ramp in rad/s (default: 0.25)",
    )
    safe_grp.add_argument(
        "--max-joint-delta-rad",
        type=float,
        default=0.05,
        help="Per-step (30 Hz) maximum joint position change limit in rad (default: 0.05)",
    )
    safe_grp.add_argument(
        "--max-excursion-rad",
        type=float,
        default=3.0,
        help="Maximum joint travel from episode start pose in rad (0 disables; default: 3.0)",
    )
    safe_grp.add_argument(
        "--hard-raw-force-limit-n",
        type=float,
        default=120.0,
        help="Raw wrist 3D force magnitude stop limit in Newtons (0 disables; default: 120.0)",
    )
    safe_grp.add_argument("--no-chassis", action="store_true", help="Disable chassis wz rotation commands (arms-only)")
    safe_grp.add_argument(
        "--chassis-max-wz",
        type=float,
        default=0.60,
        help="Chassis angular velocity Z limit in rad/s (default: 0.60)",
    )
    safe_grp.add_argument(
        "--chassis-deadzone",
        type=float,
        default=0.02,
        help="Chassis angular velocity deadzone in rad/s (|wz| < dz -> 0; default: 0.02)",
    )
    safe_grp.add_argument(
        "--no-gripper-hold",
        action="store_true",
        help="Disable reduced-torque grasping hold on streaming gripper commands",
    )
    safe_grp.add_argument("--no-start-pose", action="store_true", help="Skip start-pose reset before live motion")
    safe_grp.add_argument("--skip-leg-reset", action="store_true", help="Skip leg reset during start-pose sequence")
    safe_grp.add_argument("--no-confirm", action="store_true", help="Skip ENTER confirmation before live motion")

    ts_grp = p.add_argument_group("Sensor timestamp timeout limits")
    ts_grp.add_argument("--max-camera-age-s", type=float, default=0.50, help="Max camera frame delay in s (default: 0.50)")
    ts_grp.add_argument("--max-state-age-s", type=float, default=0.25, help="Max joint/gripper state delay in s (default: 0.25)")
    ts_grp.add_argument("--max-tf-age-s", type=float, default=0.25, help="Max live TF transform delay in s (default: 0.25)")
    ts_grp.add_argument("--max-ft-age-s", type=float, default=0.25, help="Max wrist F/T sensor delay in s (default: 0.25)")

    log_grp = p.add_argument_group("Logging and diagnostics")
    log_grp.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR, help=f"JSONL log directory (default: {DEFAULT_LOG_DIR})")
    log_grp.add_argument("--no-jsonl", action="store_true", help="Disable JSONL telemetry recording")
    log_grp.add_argument("--log-tag", type=str, default="", help="Optional suffix tag for log filenames")
    log_grp.add_argument(
        "--dump-frames-dir",
        type=Path,
        default=None,
        help="Optional directory to save captured RGB frames (as PNG) for visual inspection",
    )
    log_grp.add_argument(
        "--urdf",
        type=Path,
        default=Path("/home/galbot/jiangxirui/galbot_one_golf_description/urdf/galbot_one_golf.urdf"),
        help="Optional URDF for dry-run FK consistency check against predicted [16:34] EEF",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(asctime)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    args = build_arg_parser().parse_args(argv)
    if args.unpaced and not args.dry_run:
        raise SystemExit("[ERROR] --unpaced is only allowed with --dry-run (never in live mode)")

    try:
        task_tag, instruction = resolve_task_instruction(args.task, args.instruction)
    except ValueError as exc:
        raise SystemExit(f"[ERROR] {exc}") from exc

    effective_steps = (
        int(args.control_steps)
        if args.control_steps is not None
        else (96 if (args.dry_run and args.duration <= 0.0) else 0)
    )

    # 1. Connect to remote SANA-Robot-AR server and validate describe() before touching hardware.
    logger.info("[Client] Connecting to SANA-Robot-AR server at %s:%d...", args.host, args.port)
    policy = GalbotPolicyClient(
        args.host,
        args.port,
        timeout=args.start_timeout,
        rpc_timeout=args.rpc_timeout,
        image_encoding=args.image_encoding,
        jpeg_quality=args.jpeg_quality,
    )
    try:
        desc = policy.description
        warnings = validate_galbot_g1_description(desc)
        for w in warnings:
            logger.warning("[ServerCheck] %s", w)
        if args.image_encoding == "auto" and policy.image_encoding == "raw":
            logger.warning(
                "[ServerCheck] Remote server did not advertise JPEG support; falling back to raw RGB (~828 KB/frame)."
            )
        logger.info(
            "[ServerCheck] OK | fps=%.1f stride=%d async_delay_steps=%d resize=%s encoding=%s cameras=%s",
            float(desc["fps"]),
            int(desc["video_frame_stride"]),
            int(desc["async_delay_steps"]),
            desc["resize"],
            f"jpeg(q={policy.jpeg_quality})" if policy.image_encoding == "jpeg" else "raw",
            desc["cameras"],
        )
        logger.info("[Task] %s: %r", task_tag, instruction)
        logger.info(
            "[Run] mode=%s | control_steps=%s | duration=%.1fs | dispatch_hz=%.1f",
            "DRY-RUN" if args.dry_run else "LIVE",
            "unlimited" if effective_steps <= 0 else str(effective_steps),
            float(args.duration),
            float(args.dispatch_hz),
        )

        # 2. Configure and connect Galbot G1 hardware interface.
        prefix_parts = [
            "sana_robot_ar_g1",
            task_tag,
            f"d{int(desc['async_delay_steps'])}",
        ]
        if args.log_tag.strip():
            prefix_parts.append(args.log_tag.strip())

        robot_cfg = GalbotG1Config(
            dry_run=bool(args.dry_run),
            control_fps=float(desc["fps"]),
            dispatch_hz=float(args.dispatch_hz),
            reset_start_pose=not bool(args.no_start_pose),
            skip_leg_reset=bool(args.skip_leg_reset),
            confirm_before_motion=not bool(args.no_confirm),
            startup_policy=args.startup_policy,
            startup_jump_threshold_rad=float(args.startup_jump_threshold_rad),
            startup_hard_abort_rad=float(args.startup_hard_abort_rad),
            startup_approach_speed_rad_s=float(args.startup_approach_speed),
            max_joint_delta_rad=float(args.max_joint_delta_rad),
            max_excursion_rad=float(args.max_excursion_rad),
            hard_raw_force_limit_n=float(args.hard_raw_force_limit_n),
            enable_chassis=not bool(args.no_chassis),
            chassis_max_angular_vel_z=float(args.chassis_max_wz),
            chassis_deadzone_rad_s=float(args.chassis_deadzone),
            gripper_hold_enabled=not bool(args.no_gripper_hold),
            max_camera_age_s=float(args.max_camera_age_s),
            max_state_age_s=float(args.max_state_age_s),
            max_tf_age_s=float(args.max_tf_age_s),
            max_ft_age_s=float(args.max_ft_age_s),
            log_dir=str(args.log_dir) if not args.no_jsonl else None,
            log_name_prefix="_".join(prefix_parts),
            record_jsonl=not bool(args.no_jsonl),
            dump_frames_dir=str(args.dump_frames_dir) if args.dump_frames_dir is not None else None,
            urdf_path=str(args.urdf) if args.urdf is not None else None,
        )
        robot = GalbotG1Robot(robot_cfg)

        stop_event = threading.Event()

        def _on_signal(signum: int, _frame: Any) -> None:
            if not stop_event.is_set():
                logger.warning("[Signal] Received signal %d; stopping chassis and holding arms...", signum)
                stop_event.set()

        # Ensure SIGINT raises KeyboardInterrupt during connect() / confirmation prompt even when
        # started as a background child under bash (where POSIX initializes SIGINT to SIG_IGN).
        prev_sigint = signal.signal(signal.SIGINT, signal.default_int_handler)
        prev_sigterm = signal.signal(signal.SIGTERM, _on_signal)

        try:
            try:
                robot.connect()
            except KeyboardInterrupt:
                logger.warning("[Signal] Aborted by Ctrl+C before episode start.")
                return 130

            # Switch to non-raising SIGINT/SIGTERM handlers for the closed-loop episode;
            # robot.connect() already preserved GalbotSDK's C++ handlers for clean disconnect().
            signal.signal(signal.SIGINT, _on_signal)
            signal.signal(signal.SIGTERM, _on_signal)

            result = run_sana_episode(
                policy=policy,
                robot=robot,
                instruction=instruction,
                control_steps=effective_steps,
                duration_s=float(args.duration),
                paced=not bool(args.unpaced),
                stop_event=stop_event,
                next_plan_stop_s=float(args.next_plan_stop_ms) / 1000.0,
                next_plan_timeout_s=float(args.rpc_timeout),
                async_push=not bool(args.sync_push),
            )
            logger.info(
                "[Summary] reason=%s | %s | jsonl=%s",
                result["reason"],
                result["summary_line"],
                robot.telemetry_log_path,
            )
            return 0 if result["failure"] is None else 1
        finally:
            try:
                if robot.is_connected:
                    robot.disconnect()
            finally:
                signal.signal(signal.SIGINT, prev_sigint)
                signal.signal(signal.SIGTERM, prev_sigterm)
    finally:
        policy.close()


if __name__ == "__main__":
    raise SystemExit(main())
