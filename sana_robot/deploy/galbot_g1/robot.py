# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
#
# SPDX-License-Identifier: Apache-2.0

"""Galbot G1 hardware interface, TF end-effector kinematics, safety limits, and command interpolation.

Requires only Python stdlib, ``numpy``, ``opencv-python``, and ``galbot_sdk.g1`` (imported lazily).

46D state vector (``float64``, raw physical units, aligned with ``galbot_g1_sana_46s_35a.yaml``):
  [0:7]   left_arm_joint1..7 (rad)
  [7]     left_arm_gripper width in meters [0.0, 0.1] (0.1 = open, 0.0 = closed)
  [8:15]  right_arm_joint1..7 (rad)
  [15]    right_arm_gripper width in meters [0.0, 0.1]
  [16:19] left flange xyz (m) in ``torso_ros`` (+X forward, +Y left, +Z up)
  [19:25] left flange rot6d [r00, r10, r20, r01, r11, r21] in SANA flange axes (+X forward, +Y down, +Z left)
  [25:28] right flange xyz (m) in ``torso_ros``
  [28:34] right flange rot6d in SANA flange axes
  [34:40] left wrist raw 6D force/torque [fx, fy, fz, tx, ty, tz] (N, N*m; uncalibrated raw readings)
  [40:46] right wrist raw 6D force/torque [fx, fy, fz, tx, ty, tz] (N, N*m; uncalibrated raw readings)

35D command vector (``float32``, absolute control targets at 30 Hz):
  [0:7]   left_arm_joint1..7 target (rad)
  [7]     left_arm_gripper target width (m, [0.0, 0.1])
  [8:15]  right_arm_joint1..7 target (rad)
  [15]    right_arm_gripper target width (m, [0.0, 0.1])
  [16:34] dual-arm flange target poses (18D; unused for joint-space control, optionally cross-checked via FK)
  [34]    chassis_angular_vel_z target (rad/s; positive = counter-clockwise / rotate left)
"""

from __future__ import annotations

import ctypes
import importlib
import json
import logging
import math
import re
import signal
import sys
import threading
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, TextIO

import cv2
import numpy as np

logger = logging.getLogger("sana_galbot_g1")

# ---------------------------------------------------------------------------
# Joint names, TF frames, URDF joint limits, and coordinate frame rotations
# ---------------------------------------------------------------------------

LEFT_ARM_JOINT_NAMES: tuple[str, ...] = tuple(f"left_arm_joint{i}" for i in range(1, 8))
RIGHT_ARM_JOINT_NAMES: tuple[str, ...] = tuple(f"right_arm_joint{i}" for i in range(1, 8))
ARM_JOINT_NAMES_14: tuple[str, ...] = LEFT_ARM_JOINT_NAMES + RIGHT_ARM_JOINT_NAMES
HEAD_JOINT_NAMES: tuple[str, ...] = ("head_joint1", "head_joint2")
LEG_JOINT_NAMES: tuple[str, ...] = tuple(f"leg_joint{i}" for i in range(1, 6))
CAMERA_NAMES: tuple[str, str, str] = ("head_left", "left_arm", "right_arm")

_CAMERA_SENSOR_ATTRS: dict[str, str] = {
    "head_left": "HEAD_LEFT_CAMERA",
    "left_arm": "LEFT_ARM_CAMERA",
    "right_arm": "RIGHT_ARM_CAMERA",
}

TF_TORSO_FRAME = "torso_base_link"
TF_LEFT_EEF_FRAME = "left_arm_end_effector_mount_link"
TF_RIGHT_EEF_FRAME = "right_arm_end_effector_mount_link"

ARM_INDICES_14: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14)
LEFT_GRIPPER_INDEX: int = 7
RIGHT_GRIPPER_INDEX: int = 15
EEF_START_INDEX: int = 16
EEF_END_INDEX: int = 34
CHASSIS_WZ_INDEX_35: int = 34
STATE_DIM_46: int = 46
COMMAND_DIM_35: int = 35

# Right-handed rotation mapping Galbot native torso_base_link (+X left, +Y up, +Z forward)
# to ROS canonical torso_ros (+X forward, +Y left, +Z up).
TORSO_RAW_TO_ROS_SE3 = np.array(
    [
        [0.0, 0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

# Right-handed rotation mapping Galbot native flange (+X forward, +Y left, +Z up)
# to SANA canonical flange (+X forward, +Y down, +Z left).
SANA_FLANGE_AXES = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)

# Dual-arm joint limits (rad) from galbot_one_golf.urdf (left_arm_joint1..7, right_arm_joint1..7).
DEFAULT_URDF_ARM_LIMITS: tuple[tuple[float, float], ...] = (
    (-3.00432619, 3.00432619),  # left_arm_joint1
    (-1.608062789, 1.608062789),  # left_arm_joint2
    (-2.916972222, 2.916972222),  # left_arm_joint3
    (-2.5679938779914946, 1.869862177),  # left_arm_joint4
    (-2.916972222, 2.916972222),  # left_arm_joint5
    (-0.8226646259971648, 0.7353981633974483),  # left_arm_joint6
    (-1.538202778, 1.538202778),  # left_arm_joint7
    (-3.00432619, 3.00432619),  # right_arm_joint1
    (-1.608062789, 1.608062789),  # right_arm_joint2
    (-2.916972222, 2.916972222),  # right_arm_joint3
    (-1.869862177, 2.5679938779914946),  # right_arm_joint4
    (-2.916972222, 2.916972222),  # right_arm_joint5
    (-0.7353981633974483, 0.8226646259971648),  # right_arm_joint6
    (-1.538202778, 1.538202778),  # right_arm_joint7
)

# Default starting working pose (aligned with Galbot G1 data collection setup).
DEFAULT_START_POSE_LEFT_ARM: tuple[float, ...] = (
    1.5203,
    -0.6245,
    -0.9635,
    -1.5254,
    -0.7034,
    -0.1852,
    1.3015,
)
DEFAULT_START_POSE_RIGHT_ARM: tuple[float, ...] = (
    -1.5203,
    0.6245,
    0.9635,
    1.5254,
    0.7034,
    0.1852,
    -1.3015,
)
DEFAULT_START_POSE_HEAD: tuple[float, float] = (-0.0006, 0.4936)
DEFAULT_START_POSE_LEG: tuple[float, ...] = (0.7068, 1.9138, 1.3607, -0.0002, 0.0)
DEFAULT_START_POSE_GRIPPER_M: float = 0.10


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class SafetyLimitError(RuntimeError):
    """Raised when a motion or force safety limit is exceeded and the robot must stop."""


class SensorTimeoutError(RuntimeError):
    """Raised when camera, joint/gripper, TF, or force/torque timestamps exceed age limits or stop updating."""


# ---------------------------------------------------------------------------
# SE(3) and end-effector kinematics helpers
# ---------------------------------------------------------------------------


def quat_xyzw_to_rotmat(q_xyzw: Sequence[float] | np.ndarray) -> np.ndarray:
    """Convert quaternion ``[qx, qy, qz, qw]`` to a ``(3, 3)`` float64 rotation matrix."""
    x, y, z, w = (float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]), float(q_xyzw[3]))
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if not math.isfinite(norm) or norm < 1e-12:
        raise ValueError(f"Invalid quaternion [qx, qy, qz, qw]: {q_xyzw}")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def pose_to_se3(pose_vec: Sequence[float] | np.ndarray) -> np.ndarray:
    """Convert ``get_transform`` output (7D ``[x, y, z, qx, qy, qz, qw]`` or 16D 4x4) to SE(3)."""
    arr = np.asarray(pose_vec, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values in TF pose: {arr}")
    if arr.size == 7:
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = quat_xyzw_to_rotmat(arr[3:7])
        T[:3, 3] = arr[0:3]
        return T
    if arr.size == 16:
        return arr.reshape(4, 4).copy()
    raise ValueError(f"Unsupported TF pose vector length {arr.size} (expected 7 or 16)")


def raw_tf_to_torso_ros_sana_9d(T_raw: np.ndarray) -> np.ndarray:
    """Transform ``T_{torso_base_link <- *_arm_end_effector_mount_link}`` into 9D ``[xyz(3), rot6d(6)]``.

    Applies the exact two rotations used during dataset preprocessing:
      1. Left-multiply by ``TORSO_RAW_TO_ROS_SE3`` to express the pose in ``torso_ros``.
      2. Right-multiply the rotation by ``SANA_FLANGE_AXES`` to align flange axes with SANA.
      3. Flatten the first two rotation columns column-first: ``[r00, r10, r20, r01, r11, r21]``.
    """
    T = np.asarray(T_raw, dtype=np.float64)
    if T.shape != (4, 4) or not np.all(np.isfinite(T)):
        raise ValueError(f"Expected finite (4, 4) transform matrix, got shape={T.shape}")
    T_torso_ros = TORSO_RAW_TO_ROS_SE3 @ T
    pos_xyz = T_torso_ros[:3, 3]
    R_sana = T_torso_ros[:3, :3] @ SANA_FLANGE_AXES
    rot6d = R_sana[:, :2].T.reshape(6)
    return np.concatenate([pos_xyz, rot6d], axis=0)


class URDFTorsoRosSanaFK:
    """Pure-NumPy URDF forward kinematics in ``torso_ros`` + SANA flange axes for diagnostic checks."""

    def __init__(self, urdf_path: Path) -> None:
        urdf_xml = Path(urdf_path).read_text(encoding="utf-8")
        self._left_chain = self._build_chain(urdf_xml, TF_TORSO_FRAME, TF_LEFT_EEF_FRAME)
        self._right_chain = self._build_chain(urdf_xml, TF_TORSO_FRAME, TF_RIGHT_EEF_FRAME)

    @staticmethod
    def _origin_se3(xyz: tuple[float, float, float], rpy: tuple[float, float, float]) -> np.ndarray:
        r, p, y = rpy
        cr, sr = math.cos(r), math.sin(r)
        cp, sp = math.cos(p), math.sin(p)
        cy, sy = math.cos(y), math.sin(y)
        rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
        ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
        rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = rz @ ry @ rx
        T[:3, 3] = xyz
        return T

    @classmethod
    def _build_chain(
        cls, urdf_xml: str, root_link: str, tip_link: str
    ) -> list[tuple[str, str, np.ndarray, np.ndarray]]:
        root = ET.fromstring(urdf_xml)
        by_child: dict[str, tuple[str, str, str, np.ndarray, np.ndarray]] = {}
        for joint in root.findall("joint"):
            p_el = joint.find("parent")
            c_el = joint.find("child")
            if p_el is None or c_el is None:
                continue
            orig = joint.find("origin")
            xyz_s = (orig.attrib.get("xyz") or "").strip() if orig is not None else ""
            rpy_s = (orig.attrib.get("rpy") or "").strip() if orig is not None else ""
            xyz = tuple(float(v) for v in xyz_s.split()) if xyz_s else (0.0, 0.0, 0.0)
            rpy = tuple(float(v) for v in rpy_s.split()) if rpy_s else (0.0, 0.0, 0.0)
            ax_el = joint.find("axis")
            ax_s = (ax_el.attrib.get("xyz") or "").strip() if ax_el is not None else ""
            ax = np.array([float(v) for v in ax_s.split()] if ax_s else [0.0, 0.0, 1.0], dtype=np.float64)
            norm = float(np.linalg.norm(ax))
            if norm > 1e-12:
                ax = ax / norm
            by_child[c_el.attrib["link"]] = (
                p_el.attrib["link"],
                joint.attrib["name"],
                joint.attrib.get("type", "fixed"),
                cls._origin_se3(xyz, rpy),
                ax,
            )
        segs: list[tuple[str, str, np.ndarray, np.ndarray]] = []
        cur = tip_link
        visited: set[str] = set()
        while cur != root_link:
            if cur in visited or cur not in by_child:
                raise ValueError(f"URDF chain not found: {root_link!r} -> {tip_link!r} (stopped at {cur!r})")
            visited.add(cur)
            parent, jname, jtype, T_orig, ax = by_child[cur]
            segs.append((jname, jtype, T_orig, ax))
            cur = parent
        segs.reverse()
        return segs

    @staticmethod
    def _eval_chain(chain: list[tuple[str, str, np.ndarray, np.ndarray]], q_map: Mapping[str, float]) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        for jname, jtype, T_orig, ax in chain:
            T = T @ T_orig
            if jtype in ("revolute", "continuous"):
                theta = float(q_map.get(jname, 0.0))
                x, y, z = float(ax[0]), float(ax[1]), float(ax[2])
                K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)
                R = np.eye(3, dtype=np.float64) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)
                Tj = np.eye(4, dtype=np.float64)
                Tj[:3, :3] = R
                T = T @ Tj
        return T

    def compute_dual_arm_18d(self, arm_14: Sequence[float] | np.ndarray) -> np.ndarray:
        q = np.asarray(arm_14, dtype=np.float64).reshape(14)
        q_map = {name: float(val) for name, val in zip(ARM_JOINT_NAMES_14, q)}
        T_left = self._eval_chain(self._left_chain, q_map)
        T_right = self._eval_chain(self._right_chain, q_map)
        return np.concatenate([raw_tf_to_torso_ros_sana_9d(T_left), raw_tf_to_torso_ros_sana_9d(T_right)], axis=0)


# ---------------------------------------------------------------------------
# Galbot SDK sensor decoders
# ---------------------------------------------------------------------------


def _load_galbot_sdk() -> Any:
    try:
        return importlib.import_module("galbot_sdk.g1")
    except ImportError as exc:
        raise ImportError(
            "Failed to import 'galbot_sdk.g1'. Run via 'bash scripts/deploy/galbot_g1_client.sh' "
            "or ensure LD_LIBRARY_PATH and PYTHONPATH include '/data/galbot/lib'."
        ) from exc


def _is_control_success(status: Any, control_status_cls: Any) -> bool:
    success_enum = getattr(control_status_cls, "SUCCESS", None)
    if success_enum is not None and status == success_enum:
        return True
    return str(status).startswith("ControlStatus.SUCCESS")


def decode_galbot_rgb(frame_dict: Mapping[str, Any] | None) -> tuple[np.ndarray, int]:
    """Decode a compressed GalbotSDK camera message into ``(rgb_uint8_hwc, timestamp_ns)``."""
    if not isinstance(frame_dict, Mapping) or not frame_dict.get("data"):
        raise ValueError("Empty or malformed GalbotSDK camera frame dictionary")
    fmt = str(frame_dict.get("format", "")).lower()
    if fmt == "16uc1" or "depth" in fmt:
        raise ValueError(f"Expected RGB camera frame, got depth format {frame_dict.get('format')!r}")
    raw = np.frombuffer(frame_dict["data"], dtype=np.uint8)
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"cv2.imdecode failed for camera frame (format={frame_dict.get('format')!r})")
    rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    header = frame_dict.get("header")
    ts_ns = 0
    if isinstance(header, Mapping) and header.get("timestamp_ns") is not None:
        ts_ns = int(header["timestamp_ns"])
    elif frame_dict.get("timestamp_ns") is not None:
        ts_ns = int(frame_dict["timestamp_ns"])
    return rgb, ts_ns


def parse_wrench_6d_with_ts(force_dict: Mapping[str, Any] | None) -> tuple[np.ndarray, int] | None:
    """Extract raw 6D wrench ``[fx, fy, fz, tx, ty, tz]`` (N, N*m) and ``timestamp_ns``."""
    if not isinstance(force_dict, Mapping) or not force_dict:
        return None
    force = force_dict.get("force")
    torque = force_dict.get("torque")
    if not isinstance(force, Mapping) or not isinstance(torque, Mapping):
        return None
    try:
        vals = np.array(
            [
                float(force["x"]),
                float(force["y"]),
                float(force["z"]),
                float(torque["x"]),
                float(torque["y"]),
                float(torque["z"]),
            ],
            dtype=np.float64,
        )
        ts_ns = int(force_dict.get("timestamp_ns") or 0)
    except (KeyError, TypeError, ValueError):
        return None
    if not np.all(np.isfinite(vals)):
        return None
    return vals, ts_ns


def _normalize_gripper_meters(raw_width: float) -> float:
    """Return physical gripper opening in meters [0.0, 0.1] (converts 0..100 mm if > 1.0)."""
    val = float(raw_width)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite gripper width: {raw_width}")
    if val > 1.0:
        val *= 0.001
    return val


# ---------------------------------------------------------------------------
# Configuration and motion safety controller
# ---------------------------------------------------------------------------


@dataclass
class GalbotG1Config:
    """Runtime and safety configuration for the Galbot G1 SANA-Robot-AR client."""

    dry_run: bool = False

    # Policy control rate and low-level arm streaming rate (dispatch_hz > control_fps enables linear interpolation).
    control_fps: float = 30.0
    dispatch_hz: float = 120.0
    time_from_start_s: float = 0.0

    # Startup sequence (used only when dry_run=False).
    sdk_init_wait_s: float = 1.0
    sensor_warmup_timeout_s: float = 15.0
    reset_start_pose: bool = True
    skip_leg_reset: bool = False
    confirm_before_motion: bool = True
    start_pose_arm_speed_rad_s: float = 0.15
    start_pose_leg_speed_rad_s: float = 0.20
    start_pose_timeout_s: float = 45.0
    start_pose_settle_arm_s: float = 1.0
    start_pose_settle_leg_s: float = 2.0
    start_pose_left_arm: list[float] = field(default_factory=lambda: list(DEFAULT_START_POSE_LEFT_ARM))
    start_pose_right_arm: list[float] = field(default_factory=lambda: list(DEFAULT_START_POSE_RIGHT_ARM))
    start_pose_head: list[float] = field(default_factory=lambda: list(DEFAULT_START_POSE_HEAD))
    start_pose_leg: list[float] = field(default_factory=lambda: list(DEFAULT_START_POSE_LEG))
    start_pose_gripper_m: float = DEFAULT_START_POSE_GRIPPER_M

    # Initial-frame joint deviation handling.
    startup_policy: Literal["smooth", "reject"] = "smooth"
    startup_jump_threshold_rad: float = 0.25
    startup_hard_abort_rad: float = 1.50  # 0 disables; aborts on extreme mismatch even in smooth mode
    startup_approach_speed_rad_s: float = 0.25
    startup_done_tol_rad: float = 0.03

    # Dual-arm joint limits, per-step velocity limit, tracking error limit, and wrist force stop limit.
    soft_limit_margin_rad: float = 0.01
    max_joint_delta_rad: float = 0.05
    soft_tracking_error_rad: float = 0.20
    hard_tracking_error_rad: float = 0.35
    max_consecutive_tracking_limits: int = 15
    max_excursion_rad: float = 3.0
    hard_raw_force_limit_n: float = 120.0

    # Gripper range limits [0.0, 0.1] m and grasping torque-hold protection.
    gripper_min_m: float = 0.0
    gripper_max_m: float = 0.10
    gripper_velocity_mps: float = 0.15
    gripper_joint_effort: float = 10.0
    gripper_effort_n: float = 30.0
    gripper_hold_enabled: bool = True
    gripper_hold_gap_m: float = 0.005
    gripper_hold_exit_m: float = 0.003
    gripper_hold_margin_m: float = 0.001
    gripper_hold_plateau_m: float = 0.0008
    gripper_hold_max_entry_m: float = 0.090
    gripper_hold_window: int = 12
    gripper_hold_effort: float = 4.0
    gripper_hold_velocity_mps: float = 0.05
    gripper_hold_quiet_ticks: int = 9

    # Chassis Z-axis angular velocity limits and timeout auto-stop (rad/s, +CCW / rotate left).
    enable_chassis: bool = True
    chassis_max_angular_vel_z: float = 0.60
    chassis_deadzone_rad_s: float = 0.02
    chassis_cmd_timeout_s: float = 0.20

    # Sensor timestamp timeout limits.
    max_camera_age_s: float = 0.50
    max_camera_unchanged_s: float = 1.00
    max_state_age_s: float = 0.25
    max_tf_age_s: float = 0.25
    max_ft_age_s: float = 0.25
    max_clock_future_skew_s: float = 0.20
    max_consecutive_sensor_failures: int = 3

    # Logging and diagnostic options.
    log_every_n_steps: int = 15
    log_dir: str | None = None
    log_name_prefix: str = "sana_robot_ar_g1"
    record_jsonl: bool = True
    dump_frames_dir: str | None = None
    urdf_path: str | None = "/home/galbot/jiangxirui/galbot_one_golf_description/urdf/galbot_one_golf.urdf"

    def __post_init__(self) -> None:
        if self.control_fps <= 0.0:
            raise ValueError(f"control_fps must be > 0, got {self.control_fps}")
        if self.dispatch_hz <= 0.0:
            raise ValueError(f"dispatch_hz must be > 0, got {self.dispatch_hz}")
        if self.startup_policy not in ("smooth", "reject"):
            raise ValueError(f"startup_policy must be 'smooth' or 'reject', got {self.startup_policy!r}")
        if self.startup_jump_threshold_rad < 0.0 or self.startup_hard_abort_rad < 0.0:
            raise ValueError("Startup jump thresholds must be >= 0")
        if self.startup_approach_speed_rad_s <= 0.0 or self.max_joint_delta_rad <= 0.0:
            raise ValueError("startup_approach_speed_rad_s and max_joint_delta_rad must be > 0")
        if not (0.0 <= self.gripper_min_m < self.gripper_max_m <= 0.12):
            raise ValueError(f"Invalid gripper range [{self.gripper_min_m}, {self.gripper_max_m}]")
        if self.chassis_max_angular_vel_z < 0.0 or self.chassis_deadzone_rad_s < 0.0:
            raise ValueError("Chassis angular velocity limit and deadzone must be >= 0")
        if self.soft_tracking_error_rad <= 0.0 or self.hard_tracking_error_rad < self.soft_tracking_error_rad:
            raise ValueError("Expected 0 < soft_tracking_error_rad <= hard_tracking_error_rad")
        if (
            self.max_camera_age_s <= 0.0
            or self.max_state_age_s <= 0.0
            or self.max_tf_age_s <= 0.0
            or self.max_ft_age_s <= 0.0
        ):
            raise ValueError("Sensor timeout limits must be > 0")


@dataclass
class _GripperSideState:
    holding: bool = False
    history: list[tuple[float, bool]] = field(default_factory=list)
    hold_target_m: float | None = None
    quiet_ticks: int = 0

    def copy(self) -> _GripperSideState:
        return _GripperSideState(
            holding=self.holding,
            history=list(self.history),
            hold_target_m=self.hold_target_m,
            quiet_ticks=self.quiet_ticks,
        )


@dataclass(frozen=True)
class GripperCommandPlan:
    width_m: float
    velocity_mps: float
    effort: float
    should_send: bool
    hold_active: bool = False
    quiet_skipped: bool = False


class GripperHoldController:
    """Reduces gripper motor torque when closing stops against a grasped object.

    In streaming ``set_joint_commands`` mode, continuously commanding a target narrower than
    the object keeps the gripper motor under high load. Once measured width stays flat below
    ``gripper_hold_max_entry_m`` for ``gripper_hold_window`` steps, this controller holds a
    width slightly inside the measured width at reduced torque until the policy commands opening.
    """

    def __init__(self, config: GalbotG1Config) -> None:
        self.config = config
        self._states: dict[str, _GripperSideState] = {}
        self.reset()

    def reset(self) -> None:
        self._states = {"left": _GripperSideState(), "right": _GripperSideState()}

    def evaluate_side(
        self, side: Literal["left", "right"], target_m: float, measured_m: float
    ) -> tuple[GripperCommandPlan, _GripperSideState]:
        cfg = self.config
        st = self._states[side].copy()
        w = float(np.clip(target_m, cfg.gripper_min_m, cfg.gripper_max_m))
        phys = float(measured_m)

        if not cfg.gripper_hold_enabled:
            return (
                GripperCommandPlan(
                    width_m=w,
                    velocity_mps=float(cfg.gripper_velocity_mps),
                    effort=float(cfg.gripper_joint_effort),
                    should_send=True,
                ),
                st,
            )

        window = max(2, int(cfg.gripper_hold_window))
        st.history.append((phys, w <= phys - cfg.gripper_hold_gap_m))
        if len(st.history) > window:
            del st.history[:-window]

        is_flat = (
            len(st.history) >= window
            and (max(p for p, _ in st.history) - min(p for p, _ in st.history)) <= cfg.gripper_hold_plateau_m
        )
        all_closing = all(closing for _, closing in st.history)

        if st.holding:
            max_exit_m = max(cfg.gripper_min_m, cfg.gripper_max_m - min(cfg.gripper_hold_exit_m, 0.002))
            exit_thresh_m = min(max_exit_m, phys + cfg.gripper_hold_exit_m)
            if w >= exit_thresh_m:
                st.holding = False
                st.history.clear()
                st.hold_target_m = None
                st.quiet_ticks = 0
        elif is_flat and all_closing and phys <= cfg.gripper_hold_max_entry_m:
            st.holding = True
            st.hold_target_m = max(cfg.gripper_min_m, phys - cfg.gripper_hold_margin_m)
            st.quiet_ticks = 0

        if st.holding:
            assert st.hold_target_m is not None
            eff_sent = (
                float(cfg.gripper_hold_effort) if cfg.gripper_hold_effort > 0.0 else float(cfg.gripper_joint_effort)
            )
            vel_sent = (
                min(float(cfg.gripper_hold_velocity_mps), float(cfg.gripper_velocity_mps))
                if cfg.gripper_hold_velocity_mps > 0.0
                else float(cfg.gripper_velocity_mps)
            )
            quiet_skipped = False
            if cfg.gripper_hold_quiet_ticks > 0:
                if st.quiet_ticks >= cfg.gripper_hold_quiet_ticks:
                    quiet_skipped = True
                else:
                    st.quiet_ticks += 1
            return (
                GripperCommandPlan(
                    width_m=float(st.hold_target_m),
                    velocity_mps=vel_sent,
                    effort=eff_sent,
                    should_send=not quiet_skipped,
                    hold_active=True,
                    quiet_skipped=quiet_skipped,
                ),
                st,
            )

        return (
            GripperCommandPlan(
                width_m=w,
                velocity_mps=float(cfg.gripper_velocity_mps),
                effort=float(cfg.gripper_joint_effort),
                should_send=True,
            ),
            st,
        )

    def commit_side(self, side: Literal["left", "right"], next_state: _GripperSideState) -> None:
        self._states[side] = next_state


@dataclass(frozen=True)
class SafetyCheckResult:
    arm_cmd_14: np.ndarray  # float32 [14]
    left_gripper_plan: GripperCommandPlan
    right_gripper_plan: GripperCommandPlan
    chassis_wz: float
    phase: Literal["startup_ramp", "closed_loop", "dry_run"]
    max_target_gap_rad: float
    worst_joint_name: str
    max_cmd_delta_rad: float
    max_tracking_error_rad: float
    hit_joint_limit: bool
    hit_velocity_limit: bool
    hit_tracking_error_limit: bool
    hit_chassis_limit: bool
    hit_startup_threshold: bool
    consecutive_tracking_limits: int
    raw_force_norm_lr_n: tuple[float, float] = (0.0, 0.0)
    _pending_left_grip: _GripperSideState | None = field(default=None, repr=False, compare=False)
    _pending_right_grip: _GripperSideState | None = field(default=None, repr=False, compare=False)

    @property
    def left_gripper_m(self) -> float:
        return self.left_gripper_plan.width_m

    @property
    def right_gripper_m(self) -> float:
        return self.right_gripper_plan.width_m


class SafetyController:
    """Applies joint angle, joint velocity, tracking error, wrist force, gripper, and chassis limits."""

    def __init__(
        self,
        config: GalbotG1Config,
        urdf_arm_limits: Sequence[tuple[float, float]] = DEFAULT_URDF_ARM_LIMITS,
    ) -> None:
        if len(urdf_arm_limits) != 14:
            raise ValueError(f"Expected 14 URDF arm limits, got {len(urdf_arm_limits)}")
        self.config = config
        margin = float(config.soft_limit_margin_rad)
        lower = np.array([lo + margin for lo, _ in urdf_arm_limits], dtype=np.float64)
        upper = np.array([hi - margin for _, hi in urdf_arm_limits], dtype=np.float64)
        if np.any(lower >= upper):
            raise ValueError(f"soft_limit_margin_rad={margin} collapses URDF joint limits")
        self.joint_lower_14 = lower
        self.joint_upper_14 = upper
        self._startup_step_rad = min(
            float(config.startup_approach_speed_rad_s) / float(config.control_fps),
            float(config.max_joint_delta_rad),
        )
        self._gripper_hold = GripperHoldController(config)
        self.reset()

    def reset(self) -> None:
        self._last_cmd_arm: np.ndarray | None = None
        self._initial_arm: np.ndarray | None = None
        self._first_cmd_checked: bool = False
        self._phase: Literal["startup_ramp", "closed_loop"] = (
            "startup_ramp" if self.config.startup_policy == "smooth" else "closed_loop"
        )
        self._consecutive_tracking_limits: int = 0
        self._gripper_hold.reset()

    @property
    def phase(self) -> Literal["startup_ramp", "closed_loop"]:
        return self._phase

    def hold_target(self, measured_16d: np.ndarray) -> np.ndarray:
        """Return safe 14D arm hold position (last sent target, or joint-limited current position)."""
        if self._last_cmd_arm is not None:
            return self._last_cmd_arm.astype(np.float32, copy=True)
        meas_arm = np.asarray(measured_16d, dtype=np.float64).reshape(-1)[list(ARM_INDICES_14)]
        if not np.all(np.isfinite(meas_arm)):
            raise SafetyLimitError("Non-finite measured arm positions while computing hold target")
        return np.clip(meas_arm, self.joint_lower_14, self.joint_upper_14).astype(np.float32)

    def _limit_chassis_wz(self, raw_wz: float, *, freeze: bool) -> tuple[float, bool]:
        cfg = self.config
        if freeze or not cfg.enable_chassis or cfg.chassis_max_angular_vel_z <= 0.0:
            return 0.0, False
        max_wz = float(cfg.chassis_max_angular_vel_z)
        limited = float(np.clip(raw_wz, -max_wz, max_wz))
        hit_limit = abs(limited - raw_wz) > 1e-6
        if abs(limited) < float(cfg.chassis_deadzone_rad_s):
            return 0.0, hit_limit
        return limited, hit_limit

    def evaluate(
        self,
        command_35d: np.ndarray,
        measured_16d: np.ndarray,
        *,
        dry_run: bool = False,
        raw_force_norm_lr: tuple[float, float] = (0.0, 0.0),
    ) -> SafetyCheckResult:
        cmd = np.asarray(command_35d, dtype=np.float64).reshape(-1)
        if cmd.size != COMMAND_DIM_35:
            raise SafetyLimitError(f"Expected 35D command vector, got shape {command_35d.shape}")
        meas = np.asarray(measured_16d, dtype=np.float64).reshape(-1)
        if meas.size < 16:
            raise SafetyLimitError(f"Expected >= 16D measured state, got shape {measured_16d.shape}")
        if not np.all(np.isfinite(cmd)):
            raise SafetyLimitError("Non-finite value in 35D policy command")
        if not np.all(np.isfinite(meas[:16])):
            raise SafetyLimitError("Non-finite value in measured 16D joint/gripper state")

        left_f, right_f = float(raw_force_norm_lr[0]), float(raw_force_norm_lr[1])
        if not (math.isfinite(left_f) and math.isfinite(right_f)):
            raise SafetyLimitError(f"Non-finite wrist force magnitude: L={left_f}, R={right_f}")

        raw_arm = cmd[list(ARM_INDICES_14)]
        meas_arm = meas[list(ARM_INDICES_14)]
        raw_wz = float(cmd[CHASSIS_WZ_INDEX_35])

        bounded_arm_target = np.clip(raw_arm, self.joint_lower_14, self.joint_upper_14)
        hit_joint_limit = bool(np.any(np.abs(bounded_arm_target - raw_arm) > 1e-7))
        raw_left_grip = float(np.clip(cmd[LEFT_GRIPPER_INDEX], self.config.gripper_min_m, self.config.gripper_max_m))
        raw_right_grip = float(
            np.clip(cmd[RIGHT_GRIPPER_INDEX], self.config.gripper_min_m, self.config.gripper_max_m)
        )

        gaps = np.abs(bounded_arm_target - meas_arm)
        worst_idx = int(np.argmax(gaps))
        max_target_gap = float(gaps[worst_idx])
        worst_joint = ARM_JOINT_NAMES_14[worst_idx]
        hit_startup_threshold = (not self._first_cmd_checked) and (
            max_target_gap > float(self.config.startup_jump_threshold_rad)
        )

        if dry_run:
            step_cap = (
                self._startup_step_rad
                if self.config.startup_policy == "smooth" and max_target_gap > self.config.startup_done_tol_rad
                else float(self.config.max_joint_delta_rad)
            )
            delta = bounded_arm_target - meas_arm
            limited_delta = np.clip(delta, -step_cap, step_cap)
            hit_vel = bool(np.any(np.abs(limited_delta - delta) > 1e-7))
            cand_arm = np.clip(meas_arm + limited_delta, self.joint_lower_14, self.joint_upper_14)
            plan_l, _ = self._gripper_hold.evaluate_side("left", raw_left_grip, float(meas[LEFT_GRIPPER_INDEX]))
            plan_r, _ = self._gripper_hold.evaluate_side("right", raw_right_grip, float(meas[RIGHT_GRIPPER_INDEX]))
            wz_cmd, hit_wz = self._limit_chassis_wz(raw_wz, freeze=False)
            return SafetyCheckResult(
                arm_cmd_14=cand_arm.astype(np.float32),
                left_gripper_plan=plan_l,
                right_gripper_plan=plan_r,
                chassis_wz=wz_cmd,
                phase="dry_run",
                max_target_gap_rad=max_target_gap,
                worst_joint_name=worst_joint,
                max_cmd_delta_rad=float(np.max(np.abs(cand_arm - meas_arm))),
                max_tracking_error_rad=float(np.max(np.abs(cand_arm - meas_arm))),
                hit_joint_limit=hit_joint_limit,
                hit_velocity_limit=hit_vel,
                hit_tracking_error_limit=False,
                hit_chassis_limit=hit_wz,
                hit_startup_threshold=hit_startup_threshold,
                consecutive_tracking_limits=0,
                raw_force_norm_lr_n=(left_f, right_f),
            )

        # 1. Check initial-frame joint deviation before first command.
        if not self._first_cmd_checked:
            if max_target_gap > float(self.config.startup_jump_threshold_rad):
                if self.config.startup_policy == "reject":
                    raise SafetyLimitError(
                        f"First-frame joint deviation rejected: {worst_joint} diff={max_target_gap:.4f} rad "
                        f"> startup_jump_threshold_rad ({self.config.startup_jump_threshold_rad:.4f} rad). "
                        "Inspect --dry-run diffs or use --startup-policy smooth."
                    )
                if self.config.startup_hard_abort_rad > 0.0 and max_target_gap > float(
                    self.config.startup_hard_abort_rad
                ):
                    raise SafetyLimitError(
                        f"First-frame joint deviation exceeded abort limit: {worst_joint} "
                        f"diff={max_target_gap:.4f} rad > startup_hard_abort_rad "
                        f"({self.config.startup_hard_abort_rad:.4f} rad)."
                    )
                logger.warning(
                    "[Safety] First-frame deviation %s diff=%.4f rad > %.4f rad: ramping smoothly at %.2f rad/s "
                    "(chassis wz held at 0 until converged).",
                    worst_joint,
                    max_target_gap,
                    self.config.startup_jump_threshold_rad,
                    self.config.startup_approach_speed_rad_s,
                )

        # 2. Check raw 3D wrist force magnitude limit.
        if self.config.hard_raw_force_limit_n > 0.0 and max(left_f, right_f) > self.config.hard_raw_force_limit_n:
            raise SafetyLimitError(
                f"Wrist force limit exceeded: L={left_f:.1f}N R={right_f:.1f}N "
                f"> {self.config.hard_raw_force_limit_n:.1f}N"
            )

        # 3. Check tracking error of the previously sent arm command.
        if self._last_cmd_arm is not None:
            prev_err = float(np.max(np.abs(self._last_cmd_arm - meas_arm)))
            if prev_err > self.config.hard_tracking_error_rad:
                raise SafetyLimitError(
                    f"Joint tracking error exceeded hard limit: |last_cmd - q_meas|={prev_err:.4f} rad "
                    f"> {self.config.hard_tracking_error_rad:.4f} rad"
                )
            ref_arm = self._last_cmd_arm
        else:
            ref_arm = np.clip(meas_arm, self.joint_lower_14, self.joint_upper_14)

        # 4. Apply startup ramp or per-step joint velocity limit.
        phase: Literal["startup_ramp", "closed_loop"] = (
            self._phase if self.config.startup_policy == "smooth" else "closed_loop"
        )
        if phase == "startup_ramp":
            tol = float(self.config.startup_done_tol_rad)
            if max_target_gap <= tol and float(np.max(np.abs(bounded_arm_target - ref_arm))) <= tol:
                phase = "closed_loop"

        step_cap = self._startup_step_rad if phase == "startup_ramp" else float(self.config.max_joint_delta_rad)
        delta = bounded_arm_target - ref_arm
        limited_delta = np.clip(delta, -step_cap, step_cap)
        hit_velocity_limit = bool(np.any(np.abs(limited_delta - delta) > 1e-7))
        arm_cmd = ref_arm + limited_delta

        # 5. Apply position tracking error limit and maximum travel check.
        err_vec = arm_cmd - meas_arm
        max_err = float(np.max(np.abs(err_vec)))
        if max_err > self.config.hard_tracking_error_rad:
            raise SafetyLimitError(
                f"Joint tracking error exceeded hard limit: |cmd - q_meas|={max_err:.4f} rad "
                f"> {self.config.hard_tracking_error_rad:.4f} rad"
            )

        hit_tracking_error_limit = max_err > self.config.soft_tracking_error_rad + 1e-6
        if hit_tracking_error_limit:
            soft_err = float(self.config.soft_tracking_error_rad)
            arm_cmd = meas_arm + np.clip(err_vec, -soft_err, soft_err)
            next_consecutive = self._consecutive_tracking_limits + 1
            if next_consecutive >= self.config.max_consecutive_tracking_limits:
                raise SafetyLimitError(
                    f"Sustained tracking error limit for {next_consecutive} consecutive steps "
                    f"(soft={soft_err:.3f} rad, raw={max_err:.3f} rad)"
                )
        else:
            next_consecutive = 0

        arm_cmd_final = np.clip(arm_cmd, self.joint_lower_14, self.joint_upper_14)
        if np.any(np.abs(arm_cmd_final - arm_cmd) > 1e-7):
            hit_joint_limit = True
            arm_cmd = arm_cmd_final

        initial_arm = meas_arm if self._initial_arm is None else self._initial_arm
        if self.config.max_excursion_rad > 0.0:
            excursion = float(np.max(np.abs(arm_cmd - initial_arm)))
            if excursion > self.config.max_excursion_rad:
                raise SafetyLimitError(
                    f"Joint travel {excursion:.4f} rad exceeds max_excursion_rad "
                    f"({self.config.max_excursion_rad:.4f} rad)"
                )

        # 6. Plan gripper commands and limit chassis wz (chassis stays at 0 during startup_ramp).
        plan_l, st_l = self._gripper_hold.evaluate_side("left", raw_left_grip, float(meas[LEFT_GRIPPER_INDEX]))
        plan_r, st_r = self._gripper_hold.evaluate_side("right", raw_right_grip, float(meas[RIGHT_GRIPPER_INDEX]))
        wz_cmd, hit_wz = self._limit_chassis_wz(raw_wz, freeze=(phase == "startup_ramp"))

        return SafetyCheckResult(
            arm_cmd_14=arm_cmd.astype(np.float32),
            left_gripper_plan=plan_l,
            right_gripper_plan=plan_r,
            chassis_wz=wz_cmd,
            phase=phase,
            max_target_gap_rad=max_target_gap,
            worst_joint_name=worst_joint,
            max_cmd_delta_rad=float(np.max(np.abs(arm_cmd - ref_arm))),
            max_tracking_error_rad=float(np.max(np.abs(arm_cmd - meas_arm))),
            hit_joint_limit=hit_joint_limit,
            hit_velocity_limit=hit_velocity_limit,
            hit_tracking_error_limit=hit_tracking_error_limit,
            hit_chassis_limit=hit_wz,
            hit_startup_threshold=hit_startup_threshold,
            consecutive_tracking_limits=next_consecutive,
            raw_force_norm_lr_n=(left_f, right_f),
            _pending_left_grip=st_l,
            _pending_right_grip=st_r,
        )

    def preview_safe_next_arm(
        self,
        following_35d: np.ndarray | None,
        current_result: SafetyCheckResult,
        measured_16d: np.ndarray,
    ) -> np.ndarray | None:
        """Compute a safety-bounded next 14D arm endpoint for linear interpolation over one control step."""
        if following_35d is None or current_result.phase == "dry_run":
            return None
        foll = np.asarray(following_35d, dtype=np.float64).reshape(-1)
        if foll.size != COMMAND_DIM_35 or not np.all(np.isfinite(foll)):
            return None
        meas_arm = np.asarray(measured_16d, dtype=np.float64).reshape(-1)[list(ARM_INDICES_14)]
        cur_arm = current_result.arm_cmd_14.astype(np.float64)
        tgt_next = np.clip(foll[list(ARM_INDICES_14)], self.joint_lower_14, self.joint_upper_14)
        step_cap = (
            self._startup_step_rad
            if current_result.phase == "startup_ramp"
            else float(self.config.max_joint_delta_rad)
        )
        next_arm = cur_arm + np.clip(tgt_next - cur_arm, -step_cap, step_cap)
        soft_err = float(self.config.soft_tracking_error_rad)
        next_arm = meas_arm + np.clip(next_arm - meas_arm, -soft_err, soft_err)
        next_arm = np.clip(next_arm, self.joint_lower_14, self.joint_upper_14)
        return next_arm.astype(np.float32)

    def commit(self, result: SafetyCheckResult, measured_16d: np.ndarray) -> None:
        self._first_cmd_checked = True
        if result.phase == "dry_run":
            return
        if self._initial_arm is None:
            self._initial_arm = np.asarray(measured_16d, dtype=np.float64).reshape(-1)[list(ARM_INDICES_14)].copy()
        self._last_cmd_arm = result.arm_cmd_14.astype(np.float64, copy=True)
        self._phase = result.phase
        self._consecutive_tracking_limits = result.consecutive_tracking_limits
        if result._pending_left_grip is not None:
            self._gripper_hold.commit_side("left", result._pending_left_grip)
        if result._pending_right_grip is not None:
            self._gripper_hold.commit_side("right", result._pending_right_grip)


# ---------------------------------------------------------------------------
# Sensor timestamp timeout checker
# ---------------------------------------------------------------------------


class SensorTimestampChecker:
    """Checks sensor timestamp delays against host wall clock and detects stalled camera streams."""

    def __init__(
        self,
        config: GalbotG1Config,
        *,
        wall_ns_fn: Callable[[], int] = time.time_ns,
        mono_s_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        self._wall_ns = wall_ns_fn
        self._mono_s = mono_s_fn
        self._last_cam_ts: dict[str, tuple[int, float]] = {}

    def reset(self) -> None:
        self._last_cam_ts.clear()

    def check_timestamp(self, label: str, ts_ns: int, max_age_s: float) -> float:
        """Verify ``ts_ns`` is within ``max_age_s`` of the host clock and return delay in ms."""
        if ts_ns <= 0:
            raise SensorTimeoutError(f"Sensor {label!r} returned missing/zero timestamp_ns={ts_ns}")
        now_ns = int(self._wall_ns())
        age_s = (now_ns - int(ts_ns)) * 1e-9
        if age_s < -float(self.config.max_clock_future_skew_s):
            raise SensorTimeoutError(
                f"Sensor {label!r} timestamp is {-age_s:.3f}s ahead of host clock "
                f"(skew limit {self.config.max_clock_future_skew_s:.3f}s)"
            )
        if age_s > float(max_age_s):
            raise SensorTimeoutError(
                f"Sensor {label!r} timed out: delay={age_s * 1000.0:.1f}ms > limit={max_age_s * 1000.0:.1f}ms"
            )
        return max(0.0, age_s * 1000.0)

    def check_camera(self, cam_name: str, ts_ns: int) -> float:
        age_ms = self.check_timestamp(f"camera:{cam_name}", ts_ns, self.config.max_camera_age_s)
        now_mono = float(self._mono_s())
        prev = self._last_cam_ts.get(cam_name)
        if prev is None or prev[0] != int(ts_ns):
            self._last_cam_ts[cam_name] = (int(ts_ns), now_mono)
        else:
            unchanged_s = now_mono - prev[1]
            if unchanged_s > float(self.config.max_camera_unchanged_s):
                raise SensorTimeoutError(
                    f"Camera {cam_name!r} frame timestamp stopped updating for {unchanged_s:.2f}s "
                    f"(ts_ns={ts_ns}, limit={self.config.max_camera_unchanged_s:.2f}s)"
                )
        return age_ms


# ---------------------------------------------------------------------------
# Galbot G1 robot interface (46D state acquisition + 35D interpolated control)
# ---------------------------------------------------------------------------


@dataclass
class ObservationBundle:
    images: dict[str, np.ndarray]  # {"head_left", "left_arm", "right_arm"} -> uint8 [H, W, 3] RGB
    state_46d: np.ndarray  # float64 (46,)
    ages_ms: dict[str, float]


@dataclass
class _InterpSegment:
    arm_start: np.ndarray
    arm_end: np.ndarray | None
    t_start: float
    period_s: float
    holding: bool = False


def _sanitize_token(token: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", token.strip())
    return re.sub(r"_+", "_", cleaned).strip("._-") or "sana_g1"


class GalbotG1Robot:
    """Galbot G1 hardware interface for SANA-Robot-AR remote deployment."""

    def __init__(
        self,
        config: GalbotG1Config,
        *,
        sdk_loader: Callable[[], Any] | None = None,
        confirm_fn: Callable[[str], str] | None = None,
        wall_ns_fn: Callable[[], int] = time.time_ns,
        mono_s_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        self._use_real_sdk: bool = sdk_loader is None
        self._sdk_loader = _load_galbot_sdk if sdk_loader is None else sdk_loader
        self._confirm_fn = input if confirm_fn is None else confirm_fn
        self._wall_ns = wall_ns_fn
        self._mono_s = mono_s_fn

        self._sdk: Any = None
        self._robot: Any = None
        self._sdk_initialized: bool = False
        self._controllers_started: bool = False
        self._is_connected: bool = False
        self._saved_sdk_sigactions: dict[int, Any] = {}

        self._safety = SafetyController(config)
        self._ts_checker = SensorTimestampChecker(config, wall_ns_fn=wall_ns_fn, mono_s_fn=mono_s_fn)
        self._fk: URDFTorsoRosSanaFK | None = None
        if config.urdf_path:
            up = Path(config.urdf_path)
            if up.is_file():
                try:
                    self._fk = URDFTorsoRosSanaFK(up)
                except Exception as exc:
                    logger.warning("[GalbotG1] Optional URDF FK unavailable (%s): %s", up, exc)

        self._actuation_lock = threading.Lock()
        self._chassis_moving: bool = False
        self._last_chassis_cmd_mono: float = 0.0
        self._chassis_monitor_stop = threading.Event()
        self._chassis_monitor_thread: threading.Thread | None = None

        self._interp_lock = threading.Lock()
        self._interp_segment: _InterpSegment | None = None
        self._interp_stop = threading.Event()
        self._interp_thread: threading.Thread | None = None
        self._interp_error: BaseException | None = None

        self._last_state_16d: np.ndarray | None = None
        self._last_wrench_12d: np.ndarray = np.zeros(12, dtype=np.float64)
        self._last_state_46d: np.ndarray | None = None
        self._last_ages_ms: dict[str, float] = {}
        self._consecutive_ft_failures: int = 0
        self._action_step_count: int = 0
        self._prev_safety_phase: str | None = None
        self._dumped_frame_seq: int = 0

        self._telemetry_file: TextIO | None = None
        self._telemetry_log_path: Path | None = None

    @property
    def is_connected(self) -> bool:
        return self._is_connected

    @property
    def telemetry_log_path(self) -> Path | None:
        return self._telemetry_log_path

    @property
    def fk_checker(self) -> URDFTorsoRosSanaFK | None:
        return self._fk

    @property
    def last_state_46d(self) -> np.ndarray | None:
        return self._last_state_46d

    def _capture_sdk_sigactions_and_reinstall_python_handlers(self) -> None:
        """Save GalbotSDK's C++ SIGINT/SIGTERM handlers installed by ``init()`` and restore Python's handlers.

        Without this, pressing Ctrl+C invokes GalbotSDK's C++ handler directly, tearing down DDS
        publishers before Python can send ``set_base_velocity(0)`` / ``stop_base()`` / arm hold.
        The saved C ``sigaction`` structs are restored right before ``request_shutdown()`` in
        ``disconnect()`` so ``wait_for_shutdown()`` wakes up cleanly.
        """
        if (
            not self._use_real_sdk
            or not sys.platform.startswith("linux")
            or threading.current_thread() is not threading.main_thread()
        ):
            return
        try:
            libc = ctypes.CDLL(None, use_errno=True)
            saved: dict[int, Any] = {}
            for sig in (signal.SIGINT, signal.SIGTERM):
                buf = (ctypes.c_byte * 256)()
                if libc.sigaction(int(sig), None, ctypes.byref(buf)) == 0:
                    saved[int(sig)] = buf
                cur = signal.getsignal(sig)
                if sig == signal.SIGINT and (cur is None or cur == signal.SIG_IGN):
                    signal.signal(sig, signal.default_int_handler)
                elif cur is not None:
                    signal.signal(sig, cur)
            self._saved_sdk_sigactions = saved
        except Exception as exc:
            logger.warning("[GalbotG1] Could not preserve Python signal handlers after SDK init: %s", exc)

    def _restore_sdk_sigactions(self) -> None:
        """Restore GalbotSDK's saved C++ ``sigaction`` handlers prior to ``request_shutdown()``."""
        if (
            not self._saved_sdk_sigactions
            or not sys.platform.startswith("linux")
            or threading.current_thread() is not threading.main_thread()
        ):
            return
        try:
            libc = ctypes.CDLL(None, use_errno=True)
            for sig, buf in list(self._saved_sdk_sigactions.items()):
                libc.sigaction(int(sig), ctypes.byref(buf), None)
        except Exception as exc:
            logger.warning("[GalbotG1] Could not restore GalbotSDK signal handlers before shutdown: %s", exc)
        finally:
            self._saved_sdk_sigactions.clear()

    def connect(self) -> None:
        if self._is_connected:
            raise RuntimeError("GalbotG1Robot is already connected")

        self._sdk = self._sdk_loader()
        robot = self._sdk.GalbotRobot()
        sensor_set = {getattr(self._sdk.SensorType, attr) for attr in _CAMERA_SENSOR_ATTRS.values()}
        self._robot = robot

        try:
            logger.info("[GalbotG1] Initializing GalbotRobot SDK (3 RGB cameras)...")
            if not robot.init(sensor_set):
                raise RuntimeError("GalbotRobot.init() returned False")
            self._sdk_initialized = True
            self._capture_sdk_sigactions_and_reinstall_python_handlers()
            if self.config.sdk_init_wait_s > 0.0:
                time.sleep(self.config.sdk_init_wait_s)

            self._warmup_sensors()

            if self.config.dry_run:
                logger.warning(
                    "[GalbotG1] DRY-RUN enabled: controllers are NOT started; no arm/gripper/chassis commands will be sent."
                )
            else:
                st = robot.start_controller("all")
                logger.info("[GalbotG1] start_controller('all') -> %s", st)
                if not _is_control_success(st, self._sdk.ControlStatus):
                    raise RuntimeError(
                        f"GalbotRobot.start_controller('all') failed ({st}); check E-stop and motor enable state"
                    )
                self._controllers_started = True
                if self.config.reset_start_pose:
                    self._run_start_pose_reset()
                if self.config.confirm_before_motion:
                    self._confirm_live_motion()

            self._open_telemetry_log()
            self.reset_episode()
            self._start_chassis_timeout_monitor()
            self._start_interp_thread()
            self._is_connected = True
            logger.info(
                "[GalbotG1] Connected (dry_run=%s | fps=%.1fHz dispatch=%.1fHz | startup=%s[%.2frad] | "
                "max_delta=%.3frad | chassis=%s[max=%.2frad/s dz=%.3f] | raw_force_stop=%.0fN)",
                self.config.dry_run,
                self.config.control_fps,
                self.config.dispatch_hz,
                self.config.startup_policy,
                self.config.startup_jump_threshold_rad,
                self.config.max_joint_delta_rad,
                self.config.enable_chassis,
                self.config.chassis_max_angular_vel_z,
                self.config.chassis_deadzone_rad_s,
                self.config.hard_raw_force_limit_n,
            )
        except BaseException:
            self.disconnect()
            raise

    def reset_episode(self) -> None:
        self._safety.reset()
        self._ts_checker.reset()
        with self._actuation_lock:
            self._chassis_moving = False
            self._last_chassis_cmd_mono = 0.0
        with self._interp_lock:
            self._interp_segment = None
            self._interp_error = None
        self._consecutive_ft_failures = 0
        self._action_step_count = 0
        self._prev_safety_phase = None

    def _open_telemetry_log(self) -> None:
        if not self.config.record_jsonl or not self.config.log_dir:
            return
        out_dir = Path(self.config.log_dir).expanduser()
        out_dir.mkdir(parents=True, exist_ok=True)
        mode_tag = "dryrun" if self.config.dry_run else "live"
        ts = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
        stem = f"{_sanitize_token(self.config.log_name_prefix)}_{mode_tag}_{ts}"
        path = out_dir / f"{stem}.jsonl"
        suffix = 1
        while path.exists():
            path = out_dir / f"{stem}_{suffix:02d}.jsonl"
            suffix += 1
        self._telemetry_log_path = path
        self._telemetry_file = path.open("a", encoding="utf-8")
        logger.info("[GalbotG1] Recording JSONL telemetry to %s", path)

    def _warmup_sensors(self) -> None:
        deadline = self._mono_s() + float(self.config.sensor_warmup_timeout_s)
        ready_cams: set[str] = set()
        state_ok = False
        tf_ok = False
        force_ok = False

        while self._mono_s() < deadline:
            for cam_name in CAMERA_NAMES:
                if cam_name in ready_cams:
                    continue
                sensor = getattr(self._sdk.SensorType, _CAMERA_SENSOR_ATTRS[cam_name])
                try:
                    rgb, ts_ns = decode_galbot_rgb(self._robot.get_rgb_data(sensor))
                    age_ms = self._ts_checker.check_timestamp(
                        f"camera:{cam_name}", ts_ns, self.config.max_camera_age_s
                    )
                    ready_cams.add(cam_name)
                    logger.info("[GalbotG1] Camera %s ready: RGB shape=%s delay=%.1fms", cam_name, rgb.shape, age_ms)
                except Exception:
                    pass

            if not state_ok:
                try:
                    s16, ages = self._read_state_16d_with_ages()
                    self._last_state_16d = s16
                    state_ok = True
                    logger.info(
                        "[GalbotG1] 16D joints+grippers ready: grip L=%.4fm R=%.4fm (delay=%.1fms)",
                        float(s16[7]),
                        float(s16[15]),
                        max(ages.values(), default=0.0),
                    )
                except Exception:
                    pass

            if not tf_ok:
                try:
                    eef18, tf_ages = self._read_eef_18d_with_ages()
                    tf_ok = True
                    logger.info(
                        "[GalbotG1] Live TF torso_ros+sana ready: L_xyz=%s R_xyz=%s (delay=%.1fms)",
                        np.round(eef18[0:3], 4).tolist(),
                        np.round(eef18[9:12], 4).tolist(),
                        max(tf_ages.values(), default=0.0),
                    )
                except Exception:
                    pass

            if not force_ok:
                try:
                    w12, ft_ages = self._read_raw_wrench_12d_with_ages()
                    self._last_wrench_12d = w12
                    force_ok = True
                    logger.info(
                        "[GalbotG1] 12D raw wrist F/T ready: L_F=%s N R_F=%s N (delay=%.1fms)",
                        np.round(w12[0:3], 2).tolist(),
                        np.round(w12[6:9], 2).tolist(),
                        max(ft_ages.values(), default=0.0),
                    )
                except Exception:
                    pass

            if len(ready_cams) == len(CAMERA_NAMES) and state_ok and tf_ok and force_ok:
                self._ts_checker.reset()
                return
            time.sleep(0.1)

        missing = [f"camera:{c}" for c in CAMERA_NAMES if c not in ready_cams]
        if not state_ok:
            missing.append("joints_and_grippers")
        if not tf_ok:
            missing.append(f"tf({TF_TORSO_FRAME}->{TF_LEFT_EEF_FRAME},{TF_RIGHT_EEF_FRAME})")
        if not force_ok:
            missing.append("wrist_ft_12d")
        raise TimeoutError(
            f"GalbotG1 sensor warmup timed out after {self.config.sensor_warmup_timeout_s:g}s; "
            f"missing or timed out: {', '.join(missing)}"
        )

    def _run_start_pose_reset(self) -> None:
        logger.info(
            "[GalbotG1] Resetting to start pose (arm/head=%.2f rad/s, leg=%s, gripper=%.3f m)...",
            self.config.start_pose_arm_speed_rad_s,
            "skipped" if self.config.skip_leg_reset else f"{self.config.start_pose_leg_speed_rad_s:.2f} rad/s",
            self.config.start_pose_gripper_m,
        )
        left_group = getattr(self._sdk.G1JointGroup, "left_gripper", "left_gripper")
        right_group = getattr(self._sdk.G1JointGroup, "right_gripper", "right_gripper")
        w = float(self.config.start_pose_gripper_m)
        st_lg = self._robot.set_gripper_command(left_group, w, 0.05, self.config.gripper_effort_n, False)
        st_rg = self._robot.set_gripper_command(right_group, w, 0.05, self.config.gripper_effort_n, False)
        if not _is_control_success(st_lg, self._sdk.ControlStatus) or not _is_control_success(
            st_rg, self._sdk.ControlStatus
        ):
            raise RuntimeError(f"Start-pose gripper open command failed: left={st_lg}, right={st_rg}")

        arm_head_names = list(LEFT_ARM_JOINT_NAMES + RIGHT_ARM_JOINT_NAMES + HEAD_JOINT_NAMES)
        arm_head_targets = (
            list(self.config.start_pose_left_arm)
            + list(self.config.start_pose_right_arm)
            + list(self.config.start_pose_head)
        )
        t0 = self._mono_s()
        st_arm = self._robot.set_joint_positions(
            arm_head_targets,
            joint_names=arm_head_names,
            is_blocking=True,
            speed_rad_s=self.config.start_pose_arm_speed_rad_s,
            timeout_s=self.config.start_pose_timeout_s,
        )
        logger.info("[GalbotG1] Arm + head reset -> %s (%.1fs)", st_arm, self._mono_s() - t0)
        if not _is_control_success(st_arm, self._sdk.ControlStatus):
            raise RuntimeError(f"Start-pose arm+head reset failed: {st_arm}")
        if self.config.start_pose_settle_arm_s > 0.0:
            time.sleep(self.config.start_pose_settle_arm_s)

        if not self.config.skip_leg_reset:
            t1 = self._mono_s()
            st_leg = self._robot.set_joint_positions(
                list(self.config.start_pose_leg),
                joint_names=list(LEG_JOINT_NAMES),
                is_blocking=True,
                speed_rad_s=self.config.start_pose_leg_speed_rad_s,
                timeout_s=self.config.start_pose_timeout_s,
            )
            logger.info("[GalbotG1] Leg reset -> %s (%.1fs)", st_leg, self._mono_s() - t1)
            if not _is_control_success(st_leg, self._sdk.ControlStatus):
                raise RuntimeError(f"Start-pose leg reset failed: {st_leg}")
            if self.config.start_pose_settle_leg_s > 0.0:
                time.sleep(self.config.start_pose_settle_leg_s)

    def _confirm_live_motion(self) -> None:
        chassis_note = (
            f"ENABLED (max |wz|={self.config.chassis_max_angular_vel_z:.2f} rad/s, dz={self.config.chassis_deadzone_rad_s:.2f})"
            if self.config.enable_chassis
            else "DISABLED (arms-only)"
        )
        prompt = (
            f"\n[GalbotG1] Ready to start LIVE SANA-Robot-AR control "
            f"(control={self.config.control_fps:g}Hz, dispatch={self.config.dispatch_hz:g}Hz, "
            f"startup={self.config.startup_policy}[{self.config.startup_jump_threshold_rad:g}rad], chassis={chassis_note}).\n"
            "  Verify the physical E-stop is within reach and dual-arm + rotation clearance is clear.\n"
            "  Press ENTER to start, or type 'q' + ENTER to abort: "
        )
        try:
            reply = self._confirm_fn(prompt)
        except (EOFError, KeyboardInterrupt) as exc:
            raise RuntimeError("Live motion aborted before operator confirmation") from exc
        if reply is not None and reply.strip().lower() in {"q", "quit", "n", "no", "abort"}:
            raise RuntimeError("Live motion aborted by operator")

    # -- Sensor reads with timestamp timeout checks --------------------------

    def _read_state_16d_with_ages(self) -> tuple[np.ndarray, dict[str, float]]:
        arm_pos = self._robot.get_joint_positions([], list(ARM_JOINT_NAMES_14))
        if not arm_pos or len(arm_pos) != 14:
            got = 0 if not arm_pos else len(arm_pos)
            raise RuntimeError(f"Expected 14 arm joint positions, got {got}")

        left_group = getattr(self._sdk.G1JointGroup, "left_gripper", "left_gripper")
        right_group = getattr(self._sdk.G1JointGroup, "right_gripper", "right_gripper")
        left_gs = self._robot.get_gripper_state(left_group)
        right_gs = self._robot.get_gripper_state(right_group)
        if left_gs is None or right_gs is None:
            raise RuntimeError(
                f"Failed to read gripper state: left={left_gs is not None}, right={right_gs is not None}"
            )

        l_age = self._ts_checker.check_timestamp(
            "left_gripper_state", int(getattr(left_gs, "timestamp_ns", 0) or 0), self.config.max_state_age_s
        )
        r_age = self._ts_checker.check_timestamp(
            "right_gripper_state", int(getattr(right_gs, "timestamp_ns", 0) or 0), self.config.max_state_age_s
        )

        state_16d = np.empty(16, dtype=np.float64)
        state_16d[0:7] = np.asarray(arm_pos[0:7], dtype=np.float64)
        state_16d[7] = _normalize_gripper_meters(float(left_gs.width))
        state_16d[8:15] = np.asarray(arm_pos[7:14], dtype=np.float64)
        state_16d[15] = _normalize_gripper_meters(float(right_gs.width))
        if not np.all(np.isfinite(state_16d)):
            raise RuntimeError(f"Non-finite values in 16D joint/gripper state: {state_16d}")
        return state_16d, {"left_state": l_age, "right_state": r_age}

    def _read_eef_18d_with_ages(self) -> tuple[np.ndarray, dict[str, float]]:
        l_ret = self._robot.get_transform(TF_TORSO_FRAME, TF_LEFT_EEF_FRAME)
        r_ret = self._robot.get_transform(TF_TORSO_FRAME, TF_RIGHT_EEF_FRAME)
        if not l_ret or not l_ret[0]:
            raise RuntimeError(f"TF lookup failed: {TF_TORSO_FRAME} -> {TF_LEFT_EEF_FRAME}")
        if not r_ret or not r_ret[0]:
            raise RuntimeError(f"TF lookup failed: {TF_TORSO_FRAME} -> {TF_RIGHT_EEF_FRAME}")

        l_age = self._ts_checker.check_timestamp(
            f"tf:{TF_LEFT_EEF_FRAME}", int(l_ret[1] or 0), self.config.max_tf_age_s
        )
        r_age = self._ts_checker.check_timestamp(
            f"tf:{TF_RIGHT_EEF_FRAME}", int(r_ret[1] or 0), self.config.max_tf_age_s
        )
        T_left_raw = pose_to_se3(l_ret[0])
        T_right_raw = pose_to_se3(r_ret[0])
        eef_18d = np.concatenate(
            [raw_tf_to_torso_ros_sana_9d(T_left_raw), raw_tf_to_torso_ros_sana_9d(T_right_raw)],
            axis=0,
        )
        return eef_18d, {"tf_left": l_age, "tf_right": r_age}

    def _read_raw_wrench_12d_with_ages(self) -> tuple[np.ndarray, dict[str, float]]:
        left_fd = self._robot.get_force_sensor_data(self._sdk.GalbotOneFoxtrotSensor.LEFT_WRIST_FORCE)
        right_fd = self._robot.get_force_sensor_data(self._sdk.GalbotOneFoxtrotSensor.RIGHT_WRIST_FORCE)
        parsed_l = parse_wrench_6d_with_ts(left_fd)
        parsed_r = parse_wrench_6d_with_ts(right_fd)
        if parsed_l is None or parsed_r is None:
            raise RuntimeError(
                f"Wrist F/T sensor read failed: left={parsed_l is not None}, right={parsed_r is not None}"
            )
        w_l, ts_l = parsed_l
        w_r, ts_r = parsed_r
        l_age = self._ts_checker.check_timestamp("ft:left_wrist", ts_l, self.config.max_ft_age_s)
        r_age = self._ts_checker.check_timestamp("ft:right_wrist", ts_r, self.config.max_ft_age_s)
        return np.concatenate([w_l, w_r], axis=0), {"ft_left": l_age, "ft_right": r_age}

    def read_proprio_fast(self) -> tuple[np.ndarray, np.ndarray]:
        """Read 16D joints+grippers and 12D raw wrist F/T at 30 Hz with timestamp checks."""
        if not self._is_connected or self._robot is None:
            raise RuntimeError("GalbotG1Robot is not connected")
        try:
            state_16d, st_ages = self._read_state_16d_with_ages()
            try:
                wrench_12d, ft_ages = self._read_raw_wrench_12d_with_ages()
                self._consecutive_ft_failures = 0
                self._last_wrench_12d = wrench_12d
            except SensorTimeoutError:
                raise
            except Exception as exc:
                self._consecutive_ft_failures += 1
                if self._consecutive_ft_failures >= self.config.max_consecutive_sensor_failures:
                    raise SensorTimeoutError(
                        f"Wrist F/T failed for {self._consecutive_ft_failures} consecutive steps: {exc}"
                    ) from exc
                wrench_12d = self._last_wrench_12d
                ft_ages = {}
            self._last_state_16d = state_16d
            self._last_ages_ms.update(st_ages)
            self._last_ages_ms.update(ft_ages)
            return state_16d, wrench_12d
        except BaseException:
            self.hold(hard_stop_base=True)
            raise

    def read_observation(self) -> ObservationBundle:
        """Read 3 RGB images and assemble the 46D ``float64`` state vector."""
        if not self._is_connected or self._robot is None:
            raise RuntimeError("GalbotG1Robot is not connected")
        try:
            images: dict[str, np.ndarray] = {}
            ages_ms: dict[str, float] = {}
            for cam_name in CAMERA_NAMES:
                sensor = getattr(self._sdk.SensorType, _CAMERA_SENSOR_ATTRS[cam_name])
                rgb, ts_ns = decode_galbot_rgb(self._robot.get_rgb_data(sensor))
                ages_ms[f"cam_{cam_name}"] = self._ts_checker.check_camera(cam_name, ts_ns)
                images[cam_name] = rgb

            state_16d, st_ages = self._read_state_16d_with_ages()
            eef_18d, tf_ages = self._read_eef_18d_with_ages()
            wrench_12d, ft_ages = self._read_raw_wrench_12d_with_ages()
            self._consecutive_ft_failures = 0

            ages_ms.update(st_ages)
            ages_ms.update(tf_ages)
            ages_ms.update(ft_ages)

            state_46d = np.empty(STATE_DIM_46, dtype=np.float64)
            state_46d[0:16] = state_16d
            state_46d[16:34] = eef_18d
            state_46d[34:46] = wrench_12d
            if not np.all(np.isfinite(state_46d)):
                raise RuntimeError(f"Non-finite values in 46D state vector: {state_46d}")

            self._last_state_16d = state_16d
            self._last_wrench_12d = wrench_12d
            self._last_state_46d = state_46d
            self._last_ages_ms = dict(ages_ms)

            if self.config.dump_frames_dir:
                self._dump_rgb_frames(images)

            return ObservationBundle(images=images, state_46d=state_46d, ages_ms=ages_ms)
        except BaseException:
            self.hold(hard_stop_base=True)
            raise

    def _dump_rgb_frames(self, images: Mapping[str, np.ndarray]) -> None:
        self._dumped_frame_seq += 1
        out_dir = Path(self.config.dump_frames_dir).expanduser()
        out_dir.mkdir(parents=True, exist_ok=True)
        for cam_name, rgb in images.items():
            try:
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(out_dir / f"{self._dumped_frame_seq:04d}_{cam_name}.png"), bgr)
            except Exception:
                pass

    # -- Low-level actuation (protected by _actuation_lock) ------------------

    def _send_arm_positions_locked(self, arm_14: np.ndarray) -> None:
        cmds = []
        for pos in arm_14:
            cmd = self._sdk.JointCommand()
            cmd.position = float(pos)
            cmds.append(cmd)
        st = self._robot.set_joint_commands(
            cmds,
            joint_names=list(ARM_JOINT_NAMES_14),
            time_from_start_s=float(self.config.time_from_start_s),
        )
        if not _is_control_success(st, self._sdk.ControlStatus):
            self._safe_stop_all_locked()
            raise RuntimeError(f"GalbotRobot.set_joint_commands(arms) failed with status {st}")

    def _send_gripper_joint_commands_locked(
        self, left_plan: GripperCommandPlan, right_plan: GripperCommandPlan
    ) -> None:
        cmds = []
        groups = []
        for side, plan in (("left", left_plan), ("right", right_plan)):
            if not plan.should_send:
                continue
            cmd = self._sdk.JointCommand()
            cmd.position = float(plan.width_m)
            cmd.velocity = float(plan.velocity_mps)
            cmd.effort = float(plan.effort)
            cmds.append(cmd)
            group_attr = f"{side}_gripper"
            groups.append(getattr(self._sdk.G1JointGroup, group_attr, group_attr))
        if not cmds:
            return
        st = self._robot.set_joint_commands(
            cmds,
            joint_groups=groups,
            time_from_start_s=float(self.config.time_from_start_s),
        )
        if not _is_control_success(st, self._sdk.ControlStatus):
            self._safe_stop_all_locked()
            raise RuntimeError(f"GalbotRobot.set_joint_commands(grippers={groups}) failed with status {st}")

    def _send_chassis_velocity_locked(self, wz: float) -> None:
        if abs(wz) > 0.0:
            # Always pass duration_s=0.0: duration_s > 0 blocks the caller thread inside GalbotSDK.
            st = self._robot.set_base_velocity([0.0, 0.0, 0.0], [0.0, 0.0, float(wz)], 0.0)
            if not _is_control_success(st, self._sdk.ControlStatus):
                self._safe_stop_all_locked()
                raise RuntimeError(f"GalbotRobot.set_base_velocity(wz={wz:.3f}) failed with status {st}")
            self._chassis_moving = True
            self._last_chassis_cmd_mono = self._mono_s()
            return

        if not self._chassis_moving:
            return
        st = self._robot.set_base_velocity([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.0)
        if not _is_control_success(st, self._sdk.ControlStatus):
            self._safe_stop_all_locked()
            raise RuntimeError(f"GalbotRobot.set_base_velocity(wz=0.0) failed with status {st}")
        self._chassis_moving = False

    def _zero_chassis_locked(self, *, hard_stop: bool = False) -> None:
        if self._robot is None or self.config.dry_run or not self._controllers_started:
            self._chassis_moving = False
            return
        if not self.config.enable_chassis and not self._chassis_moving:
            return
        try:
            st = self._robot.set_base_velocity([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.0)
            if self._chassis_moving:
                logger.info("[GalbotG1] Zeroed chassis wz=0.0 -> %s", st)
        except Exception:
            logger.exception("[GalbotG1] set_base_velocity(0) raised an exception")
        if hard_stop:
            try:
                st_stop = self._robot.stop_base()
                if self._chassis_moving:
                    logger.info("[GalbotG1] stop_base() -> %s", st_stop)
            except Exception:
                logger.exception("[GalbotG1] stop_base() raised an exception")
        self._chassis_moving = False

    def _safe_stop_all_locked(self) -> None:
        self._zero_chassis_locked(hard_stop=True)
        if self._robot is None or self.config.dry_run or not self._controllers_started:
            return
        try:
            st = self._robot.stop_trajectory_execution()
            logger.warning("[GalbotG1] stop_trajectory_execution() -> %s", st)
        except Exception:
            logger.exception("[GalbotG1] stop_trajectory_execution() raised an exception")

    # -- Background chassis timeout monitor and arm linear interpolator ------

    def _start_chassis_timeout_monitor(self) -> None:
        if (
            self.config.dry_run
            or not self.config.enable_chassis
            or self.config.chassis_cmd_timeout_s <= 0.0
        ):
            return
        self._chassis_monitor_stop.clear()
        self._chassis_monitor_thread = threading.Thread(
            target=self._chassis_timeout_loop,
            name="sana-g1-chassis-timeout",
            daemon=True,
        )
        self._chassis_monitor_thread.start()

    def _stop_chassis_timeout_monitor(self) -> None:
        self._chassis_monitor_stop.set()
        th = self._chassis_monitor_thread
        self._chassis_monitor_thread = None
        if th is not None and th.is_alive():
            th.join(timeout=1.0)

    def _chassis_timeout_loop(self) -> None:
        timeout_s = float(self.config.chassis_cmd_timeout_s)
        poll_s = max(0.01, min(0.04, timeout_s / 4.0))
        while not self._chassis_monitor_stop.wait(poll_s):
            with self._actuation_lock:
                if (
                    self._robot is None
                    or not self._controllers_started
                    or not self._chassis_moving
                    or (self._mono_s() - self._last_chassis_cmd_mono) < timeout_s
                ):
                    continue
                logger.warning(
                    "[GalbotG1] No chassis command received for %.2fs; publishing wz=0.0",
                    timeout_s,
                )
                self._zero_chassis_locked(hard_stop=False)

    def _start_interp_thread(self) -> None:
        if self.config.dry_run or float(self.config.dispatch_hz) <= float(self.config.control_fps) + 1e-6:
            return
        self._interp_stop.clear()
        self._interp_thread = threading.Thread(
            target=self._interp_loop,
            name="sana-g1-arm-interp",
            daemon=True,
        )
        self._interp_thread.start()

    def _stop_interp_thread(self) -> None:
        self._interp_stop.set()
        th = self._interp_thread
        self._interp_thread = None
        if th is not None and th.is_alive():
            th.join(timeout=1.0)

    def _interp_loop(self) -> None:
        dt = 1.0 / float(self.config.dispatch_hz)
        next_tick = time.perf_counter() + dt
        while not self._interp_stop.is_set():
            sleep_s = next_tick - time.perf_counter()
            if sleep_s > 0.0:
                if self._interp_stop.wait(sleep_s):
                    break
            else:
                next_tick = time.perf_counter()
            next_tick += dt

            with self._interp_lock:
                seg = self._interp_segment
            if seg is None or seg.holding or seg.arm_end is None:
                continue

            alpha = (time.perf_counter() - seg.t_start) / max(seg.period_s, 1e-6)
            if alpha <= 0.0 or alpha > 1.25:
                continue
            if alpha >= 1.0:
                target_arm = seg.arm_end
            else:
                target_arm = (seg.arm_start + (seg.arm_end - seg.arm_start) * float(alpha)).astype(np.float32)

            with self._actuation_lock:
                if self._robot is None or not self._controllers_started or self._interp_stop.is_set():
                    break
                with self._interp_lock:
                    cur_seg = self._interp_segment
                    if cur_seg is None or cur_seg.holding:
                        continue
                try:
                    self._send_arm_positions_locked(target_arm)
                except BaseException as exc:
                    with self._interp_lock:
                        self._interp_error = exc
                    logger.error("[GalbotG1] Arm interpolation dispatch failed: %s", exc)
                    break

    # -- Control step execution and hold -------------------------------------

    def send_command(
        self,
        command_35d: np.ndarray,
        following_35d: np.ndarray | None = None,
        *,
        chunk_index: int = -1,
        step_in_chunk: int = -1,
    ) -> SafetyCheckResult:
        """Apply safety checks and limits to a 35D command and dispatch it to the robot."""
        if not self._is_connected or self._robot is None:
            raise RuntimeError("GalbotG1Robot is not connected")

        interp_err: BaseException | None = None
        with self._interp_lock:
            if self._interp_error is not None:
                interp_err = self._interp_error
                self._interp_error = None
        if interp_err is not None:
            self.hold(hard_stop_base=True)
            raise RuntimeError(f"Background arm interpolator failed: {interp_err}") from interp_err

        measured_16d, wrench_12d = self.read_proprio_fast()
        raw_force_norm_lr = (
            float(np.linalg.norm(wrench_12d[0:3])),
            float(np.linalg.norm(wrench_12d[6:9])),
        )

        try:
            result = self._safety.evaluate(
                command_35d,
                measured_16d,
                dry_run=self.config.dry_run,
                raw_force_norm_lr=raw_force_norm_lr,
            )
        except SafetyLimitError as exc:
            self.hold(hard_stop_base=True, stop_trajectory=True)
            self._record_tick(
                step=self._action_step_count + 1,
                chunk_index=chunk_index,
                step_in_chunk=step_in_chunk,
                measured_16d=measured_16d,
                command_35d=command_35d,
                result=None,
                raw_force_norm_lr=raw_force_norm_lr,
                safety_error=str(exc),
            )
            raise

        next_arm_preview = self._safety.preview_safe_next_arm(following_35d, result, measured_16d)

        if not self.config.dry_run:
            t_dispatch = time.perf_counter()
            with self._actuation_lock:
                self._send_arm_positions_locked(result.arm_cmd_14)
                self._send_gripper_joint_commands_locked(result.left_gripper_plan, result.right_gripper_plan)
                self._send_chassis_velocity_locked(result.chassis_wz)
            self._safety.commit(result, measured_16d)
            with self._interp_lock:
                self._interp_segment = _InterpSegment(
                    arm_start=result.arm_cmd_14.copy(),
                    arm_end=None if next_arm_preview is None else next_arm_preview.copy(),
                    t_start=t_dispatch,
                    period_s=1.0 / float(self.config.control_fps),
                    holding=False,
                )
        else:
            self._safety.commit(result, measured_16d)

        self._action_step_count += 1
        self._emit_console_diagnostics(measured_16d, command_35d, result, chunk_index=chunk_index)
        self._record_tick(
            step=self._action_step_count,
            chunk_index=chunk_index,
            step_in_chunk=step_in_chunk,
            measured_16d=measured_16d,
            command_35d=command_35d,
            result=result,
            raw_force_norm_lr=raw_force_norm_lr,
        )
        return result

    def hold(self, *, hard_stop_base: bool = False, stop_trajectory: bool = False) -> None:
        """Immediately stop chassis rotation (wz = 0.0) and hold dual arms at the last valid target."""
        with self._interp_lock:
            if self._interp_segment is not None:
                self._interp_segment = _InterpSegment(
                    arm_start=self._interp_segment.arm_start,
                    arm_end=None,
                    t_start=time.perf_counter(),
                    period_s=1.0 / float(self.config.control_fps),
                    holding=True,
                )
        if not self._is_connected or self._robot is None or self.config.dry_run:
            return
        with self._actuation_lock:
            self._zero_chassis_locked(hard_stop=hard_stop_base)
            if stop_trajectory:
                try:
                    self._robot.stop_trajectory_execution()
                except Exception:
                    logger.exception("[GalbotG1] stop_trajectory_execution() failed during hold")
            elif self._controllers_started:
                try:
                    measured_16d = self._last_state_16d
                    if measured_16d is None:
                        measured_16d, _ = self._read_state_16d_with_ages()
                    hold_arm = self._safety.hold_target(measured_16d)
                    self._send_arm_positions_locked(hold_arm)
                except Exception:
                    logger.exception("[GalbotG1] Failed to send arm hold target")

    def _emit_console_diagnostics(
        self,
        measured_16d: np.ndarray,
        command_35d: np.ndarray,
        result: SafetyCheckResult,
        *,
        chunk_index: int,
    ) -> None:
        phase_changed = self._prev_safety_phase is not None and self._prev_safety_phase != result.phase
        self._prev_safety_phase = result.phase
        flagged = (
            result.hit_joint_limit
            or result.hit_tracking_error_limit
            or result.hit_chassis_limit
            or result.hit_startup_threshold
        )
        should_log = (
            self._action_step_count == 1
            or phase_changed
            or flagged
            or (self.config.log_every_n_steps > 0 and self._action_step_count % self.config.log_every_n_steps == 0)
        )
        if not should_log:
            return

        def _gtag(plan: GripperCommandPlan) -> str:
            if plan.hold_active:
                return "HOLD_Q" if plan.quiet_skipped else "HOLD"
            return "TX" if plan.should_send else "SKIP"

        flags: list[str] = []
        if result.hit_startup_threshold:
            flags.append("START_JUMP")
        if result.hit_joint_limit:
            flags.append("JOINT_LIM")
        if result.hit_velocity_limit:
            flags.append("VEL_LIM")
        if result.hit_tracking_error_limit:
            flags.append(f"TRACK_LIM({result.consecutive_tracking_limits})")
        if result.hit_chassis_limit:
            flags.append("CHASSIS_LIM")
        if result.left_gripper_plan.hold_active or result.right_gripper_plan.hold_active:
            flags.append(
                f"GHOLD(L={int(result.left_gripper_plan.hold_active)},"
                f"R={int(result.right_gripper_plan.hold_active)})"
            )
        flag_str = f" flags=[{','.join(flags)}]" if flags else ""
        logger.info(
            "[GalbotG1 step=%d chunk=%d phase=%s] gap=%.3frad(%s) delta=%.3frad track_err=%.3frad | "
            "grip L=%.3f->%.3fm(%s) R=%.3f->%.3fm(%s) | wz=%.3f->%.3frad/s | |F_raw|=L%.1f/R%.1fN%s",
            self._action_step_count,
            chunk_index,
            result.phase,
            result.max_target_gap_rad,
            result.worst_joint_name,
            result.max_cmd_delta_rad,
            result.max_tracking_error_rad,
            float(measured_16d[7]),
            result.left_gripper_m,
            _gtag(result.left_gripper_plan),
            float(measured_16d[15]),
            result.right_gripper_m,
            _gtag(result.right_gripper_plan),
            float(command_35d[CHASSIS_WZ_INDEX_35]),
            result.chassis_wz,
            result.raw_force_norm_lr_n[0],
            result.raw_force_norm_lr_n[1],
            flag_str,
        )

    def _record_tick(
        self,
        *,
        step: int,
        chunk_index: int,
        step_in_chunk: int,
        measured_16d: np.ndarray,
        command_35d: np.ndarray,
        result: SafetyCheckResult | None,
        raw_force_norm_lr: tuple[float, float],
        safety_error: str = "",
    ) -> None:
        if self._telemetry_file is None:
            return
        ts_ns = int(self._wall_ns())
        record: dict[str, Any] = {
            "ts_wall_ns": ts_ns,
            "ts_iso": datetime.fromtimestamp(ts_ns / 1e9).astimezone().isoformat(timespec="milliseconds"),
            "step": int(step),
            "chunk": int(chunk_index),
            "step_in_chunk": int(step_in_chunk),
            "dry_run": bool(self.config.dry_run),
            "phase": "safety_stop" if result is None else result.phase,
            "measured_16d": [float(x) for x in measured_16d],
            "last_state_46d": None if self._last_state_46d is None else [float(x) for x in self._last_state_46d],
            "command_35d": [float(x) for x in np.asarray(command_35d, dtype=np.float64).reshape(-1)],
            "applied_arm_14": None if result is None else [float(x) for x in result.arm_cmd_14],
            "applied_grippers_m": (
                None if result is None else [float(result.left_gripper_m), float(result.right_gripper_m)]
            ),
            "applied_chassis_wz": None if result is None else float(result.chassis_wz),
            "raw_force_norm_lr_n": [float(raw_force_norm_lr[0]), float(raw_force_norm_lr[1])],
            "sensor_delays_ms": dict(self._last_ages_ms),
            "hit_joint_limit": False if result is None else result.hit_joint_limit,
            "hit_velocity_limit": False if result is None else result.hit_velocity_limit,
            "hit_tracking_error_limit": False if result is None else result.hit_tracking_error_limit,
            "hit_chassis_limit": False if result is None else result.hit_chassis_limit,
        }
        if safety_error:
            record["safety_error"] = safety_error
        self._telemetry_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._telemetry_file.flush()

    def disconnect(self) -> None:
        self._stop_interp_thread()
        self._stop_chassis_timeout_monitor()
        with self._actuation_lock:
            robot = self._robot
            sdk_initialized = self._sdk_initialized
            controllers_started = self._controllers_started
            was_chassis_moving = self._chassis_moving
            self._robot = None
            self._sdk_initialized = False
            self._controllers_started = False
            self._chassis_moving = False
            self._is_connected = False

        if robot is not None:
            if not self.config.dry_run and controllers_started:
                if self.config.enable_chassis or was_chassis_moving:
                    try:
                        robot.set_base_velocity([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.0)
                    except Exception:
                        logger.exception("[GalbotG1] disconnect set_base_velocity(0) failed")
                    try:
                        st_base = robot.stop_base()
                        logger.info("[GalbotG1] disconnect stop_base() -> %s", st_base)
                    except Exception:
                        logger.exception("[GalbotG1] disconnect stop_base() failed")
                try:
                    st_traj = robot.stop_trajectory_execution()
                    logger.info("[GalbotG1] disconnect stop_trajectory_execution() -> %s", st_traj)
                except Exception:
                    logger.exception("[GalbotG1] disconnect stop_trajectory_execution() failed")
            if sdk_initialized:
                # Hand SIGINT/SIGTERM back to GalbotSDK's C++ handlers right before
                # request_shutdown(), which internally raises SIGINT to wake wait_for_shutdown().
                self._restore_sdk_sigactions()
                for method_name in ("request_shutdown", "wait_for_shutdown", "destroy"):
                    try:
                        getattr(robot, method_name)()
                    except Exception:
                        logger.exception("[GalbotG1] %s() failed during disconnect", method_name)

        self._saved_sdk_sigactions.clear()

        if self._telemetry_file is not None:
            try:
                self._telemetry_file.close()
            except Exception:
                logger.exception("[GalbotG1] Failed to close JSONL telemetry file")
            self._telemetry_file = None
