# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
#
# SPDX-License-Identifier: Apache-2.0

"""Unit and integration tests for ``sana_robot.deploy.galbot_g1``."""

from __future__ import annotations

import socket
import threading
import time
import types
import unittest
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from sana_robot.deploy import client as base_client
from sana_robot.deploy.galbot_g1.client import TASK_PRESETS, resolve_task_instruction, run_sana_episode
from sana_robot.deploy.galbot_g1.protocol import (
    EXPECTED_COMMAND_FIELDS_35,
    EXPECTED_STATE_FIELDS_46,
    GalbotPolicyClient,
    encode_jpeg_rgb,
    validate_galbot_g1_description,
)
from sana_robot.deploy.galbot_g1.robot import (
    DEFAULT_START_POSE_LEFT_ARM,
    DEFAULT_START_POSE_RIGHT_ARM,
    SANA_FLANGE_AXES,
    TORSO_RAW_TO_ROS_SE3,
    GalbotG1Config,
    GalbotG1Robot,
    SafetyController,
    SafetyLimitError,
    SensorTimeoutError,
    SensorTimestampChecker,
    URDFTorsoRosSanaFK,
    decode_galbot_rgb,
    pose_to_se3,
    raw_tf_to_torso_ros_sana_9d,
)


class MockSanaServer:
    """In-process TCP mock server matching ``sana_robot.deploy.server`` and ``ChunkRunner``."""

    def __init__(
        self,
        *,
        async_delay_steps: int = 0,
        chunk_size: int = 32,
        stride: int = 4,
        fps: float = 30.0,
        next_plan_sleep_s: float = 0.0,
        push_frame_sleep_s: float = 0.0,
        command_offset_rad: float = 0.01,
        chassis_wz: float = 0.25,
        drop_on_next_plan: bool = False,
        drop_on_push_count: int = 0,
        advertise_jpeg: bool = True,
    ) -> None:
        self.async_delay_steps = int(async_delay_steps)
        self.chunk_size = int(chunk_size)
        self.n_action_steps = self.chunk_size - self.async_delay_steps
        self.stride = int(stride)
        self.fps = float(fps)
        self.next_plan_sleep_s = float(next_plan_sleep_s)
        self.push_frame_sleep_s = float(push_frame_sleep_s)
        self.command_offset_rad = float(command_offset_rad)
        self.chassis_wz = float(chassis_wz)
        self.drop_on_next_plan = bool(drop_on_next_plan)
        self.drop_on_push_count = int(drop_on_push_count)
        self.advertise_jpeg = bool(advertise_jpeg)

        self.events: list[tuple[str, dict]] = []
        self.received_start_arrays: dict[str, np.ndarray] | None = None
        self.decoded_start_images: dict[str, np.ndarray] = {}
        self.received_push_steps: list[int] = []

        self._sock = socket.create_server(("127.0.0.1", 0))
        self.port = int(self._sock.getsockname()[1])
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve_loop, daemon=True)
        self._thread.start()

    @staticmethod
    def _decode_camera_array(arrays: dict[str, np.ndarray], camera: str) -> np.ndarray:
        """Exact mirror of ``PolicyServer._decode_camera_array``."""
        raw_key = f"image/{camera}"
        if raw_key in arrays:
            return arrays[raw_key]
        jpeg_key = f"jpeg/{camera}"
        if jpeg_key in arrays:
            bgr = cv2.imdecode(np.asarray(arrays[jpeg_key], dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f"failed to decode JPEG frame for camera {camera!r}")
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        raise KeyError(f"missing frame for camera {camera!r}")

    def close(self) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        self._thread.join(timeout=2.0)

    def _make_commands(self, state_46d: np.ndarray, n_rows: int) -> np.ndarray:
        cmds = np.zeros((n_rows, 35), dtype=np.float32)
        for i in range(n_rows):
            frac = float(i + 1) / float(max(n_rows, 1))
            cmds[i, 0:7] = state_46d[0:7] + self.command_offset_rad * frac
            cmds[i, 7] = state_46d[7]
            cmds[i, 8:15] = state_46d[8:15] - self.command_offset_rad * frac
            cmds[i, 15] = state_46d[15]
            cmds[i, 16:34] = state_46d[16:34]
            cmds[i, 34] = self.chassis_wz
        return cmds

    def _serve_loop(self) -> None:
        self._sock.settimeout(0.1)
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with conn:
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self._handle_client(conn)

    def _handle_client(self, conn: socket.socket) -> None:
        runner_step = 0
        generated = 0
        running = 0
        plans: dict[int, tuple[int, np.ndarray]] = {}
        last_state = np.zeros(46, dtype=np.float64)

        while not self._stop.is_set():
            try:
                req, arrays = base_client.receive_message(conn)
            except (ConnectionError, OSError):
                return
            method = req["method"]
            args = req.get("arguments", {})
            self.events.append((method, dict(args)))

            if method == "describe":
                desc = {
                    "fps": self.fps,
                    "video_frame_stride": self.stride,
                    "cameras": {
                        "head_left": [384, 480],
                        "left_arm": [192, 256],
                        "right_arm": [192, 256],
                    },
                    "resize": "stretch",
                    "async_delay_steps": self.async_delay_steps,
                    "state_fields": EXPECTED_STATE_FIELDS_46,
                    "command_fields": EXPECTED_COMMAND_FIELDS_35,
                }
                if self.advertise_jpeg:
                    desc["image_encodings"] = ["raw", "jpeg"]
                base_client.send_message(conn, {"result": desc})
            elif method == "start":
                self.received_start_arrays = {k: v.copy() for k, v in arrays.items()}
                self.decoded_start_images = {
                    cam: self._decode_camera_array(arrays, cam) for cam in ("head_left", "left_arm", "right_arm")
                }
                last_state = np.asarray(arrays["state"], dtype=np.float64)
                runner_step = 0
                generated = 0
                running = 0
                n_rows = self.n_action_steps + self.async_delay_steps
                cmds = self._make_commands(last_state, n_rows)
                plans = {0: (0, cmds)}
                base_client.send_message(
                    conn,
                    {"result": {"chunk": 0, "generate_ms": 12.5}},
                    {"commands": cmds},
                )
            elif method == "push_frame":
                if self.drop_on_push_count > 0 and len(self.received_push_steps) + 1 >= self.drop_on_push_count:
                    return
                if self.push_frame_sleep_s > 0.0:
                    time.sleep(self.push_frame_sleep_s)
                for cam in ("head_left", "left_arm", "right_arm"):
                    self._decode_camera_array(arrays, cam)
                last_state = np.asarray(arrays["state"], dtype=np.float64)
                runner_step += self.stride
                self.received_push_steps.append(runner_step)
                if runner_step % self.n_action_steps == 0:
                    generated += 1
                    cmds = self._make_commands(last_state, self.n_action_steps)
                    plans[generated] = (generated, cmds)
                base_client.send_message(conn, {"result": {}})
            elif method == "next_plan":
                if self.drop_on_next_plan:
                    return
                if self.next_plan_sleep_s > 0.0:
                    time.sleep(self.next_plan_sleep_s)
                running += 1
                if running not in plans:
                    base_client.send_message(
                        conn,
                        {
                            "error": (
                                f"Protocol order error: next_plan({running}) called before chunk ready "
                                f"(runner_step={runner_step}, generated={generated})"
                            )
                        },
                    )
                    continue
                chunk_idx, cmds = plans[running]
                base_client.send_message(
                    conn,
                    {"result": {"chunk": chunk_idx, "generate_ms": 15.0}},
                    {"commands": cmds},
                )
            else:
                base_client.send_message(conn, {"error": f"unknown method {method}"})


@dataclass
class _MockGripperState:
    width: float
    timestamp_ns: int
    velocity: float = 0.0
    effort: float = 0.0
    is_moving: bool = False


class _MockJointCommand:
    def __init__(self) -> None:
        self.position = 0.0
        self.velocity = 0.0
        self.effort = 0.0
        self.acceleration = 0.0


def _make_png_bgr(r: int, g: int, b: int, h: int = 480, w: int = 640) -> bytes:
    bgr = np.zeros((h, w, 3), dtype=np.uint8)
    bgr[:, :, 0] = b
    bgr[:, :, 1] = g
    bgr[:, :, 2] = r
    ok, buf = cv2.imencode(".png", bgr)
    assert ok
    return buf.tobytes()


class MockGalbotRobotBackend:
    def __init__(self, wall_ns_fn=time.time_ns) -> None:
        self._wall_ns = wall_ns_fn
        self.q14 = list(DEFAULT_START_POSE_LEFT_ARM) + list(DEFAULT_START_POSE_RIGHT_ARM)
        self.left_grip_m = 0.095
        self.right_grip_m = 0.095
        self.left_ft = [10.0, -2.0, 15.0, 0.1, -0.2, 0.3]
        self.right_ft = [8.0, 1.5, 12.0, -0.1, 0.2, -0.3]
        self.cam_bytes = {
            "HEAD_LEFT_CAMERA": _make_png_bgr(200, 40, 20),
            "LEFT_ARM_CAMERA": _make_png_bgr(20, 210, 30),
            "RIGHT_ARM_CAMERA": _make_png_bgr(30, 50, 220),
        }
        self.camera_age_offset_ns: dict[str, int] = {}
        self.tf_age_offset_ns: int = 0
        self.ft_age_offset_ns: int = 0
        self.state_age_offset_ns: int = 0
        self.cam_ts_bump: int = 0

        self.arm_cmds: list[list[float]] = []
        self.gripper_cmds: list[tuple[list[str], list[float]]] = []
        self.base_vels: list[float] = []
        self.stop_base_calls: int = 0
        self.stop_traj_calls: int = 0
        self.controllers_started: bool = False
        self.follow_arm_cmds: bool = True

    def init(self, sensor_set=None) -> bool:
        return True

    def start_controller(self, group: str) -> str:
        self.controllers_started = True
        return "ControlStatus.SUCCESS"

    def get_rgb_data(self, sensor: str) -> dict:
        self.cam_ts_bump += 1
        ts = self._wall_ns() - self.camera_age_offset_ns.get(sensor, 0) + self.cam_ts_bump
        return {
            "header": {"frame_id": sensor, "timestamp_ns": ts},
            "format": "rgb8",
            "data": self.cam_bytes[sensor],
        }

    def get_joint_positions(self, groups, names) -> list[float]:
        return list(self.q14)

    def get_gripper_state(self, group) -> _MockGripperState:
        w = self.left_grip_m if "left" in str(group) else self.right_grip_m
        return _MockGripperState(width=w, timestamp_ns=self._wall_ns() - self.state_age_offset_ns)

    def get_transform(self, target: str, source: str):
        ts = self._wall_ns() - self.tf_age_offset_ns
        if "left" in source:
            pose = [0.50, -0.10, 0.30, 0.0, 0.0, 0.0, 1.0]
        else:
            pose = [-0.50, -0.10, 0.30, 0.0, 0.0, 0.0, 1.0]
        return pose, ts

    def get_force_sensor_data(self, sensor: str) -> dict:
        vals = self.left_ft if "LEFT" in str(sensor) else self.right_ft
        return {
            "timestamp_ns": self._wall_ns() - self.ft_age_offset_ns,
            "force": {"x": vals[0], "y": vals[1], "z": vals[2]},
            "torque": {"x": vals[3], "y": vals[4], "z": vals[5]},
        }

    def set_joint_commands(self, cmds, joint_groups=None, joint_names=None, time_from_start_s=0.0):
        if joint_names:
            pos = [c.position for c in cmds]
            self.arm_cmds.append(pos)
            if self.follow_arm_cmds:
                self.q14 = list(pos)
        elif joint_groups:
            self.gripper_cmds.append((list(joint_groups), [c.position for c in cmds]))
        return "ControlStatus.SUCCESS"

    def set_base_velocity(self, lin, ang, duration_s=0.0):
        assert duration_s == 0.0, "Must stream with duration_s=0.0 (non-blocking)"
        self.base_vels.append(float(ang[2]))
        return "ControlStatus.SUCCESS"

    def stop_base(self):
        self.stop_base_calls += 1
        return "ControlStatus.SUCCESS"

    def stop_trajectory_execution(self):
        self.stop_traj_calls += 1
        return "ControlStatus.SUCCESS"

    def set_gripper_command(self, *args, **kwargs):
        return "ControlStatus.SUCCESS"

    def set_joint_positions(self, *args, **kwargs):
        return "ControlStatus.SUCCESS"

    def request_shutdown(self):
        pass

    def wait_for_shutdown(self):
        pass

    def destroy(self):
        pass


def _make_mock_sdk(backend: MockGalbotRobotBackend):
    sdk = types.SimpleNamespace()
    sdk.GalbotRobot = lambda: backend
    sdk.JointCommand = _MockJointCommand
    sdk.ControlStatus = types.SimpleNamespace(SUCCESS="ControlStatus.SUCCESS")
    sdk.SensorType = types.SimpleNamespace(
        HEAD_LEFT_CAMERA="HEAD_LEFT_CAMERA",
        LEFT_ARM_CAMERA="LEFT_ARM_CAMERA",
        RIGHT_ARM_CAMERA="RIGHT_ARM_CAMERA",
    )
    sdk.G1JointGroup = types.SimpleNamespace(left_gripper="left_gripper", right_gripper="right_gripper")
    sdk.GalbotOneFoxtrotSensor = types.SimpleNamespace(
        LEFT_WRIST_FORCE="LEFT_WRIST_FORCE",
        RIGHT_WRIST_FORCE="RIGHT_WRIST_FORCE",
    )
    return sdk


class TestProtocolAndKinematics(unittest.TestCase):
    def test_eef_rotations_match_training_convention(self):
        rng = np.random.default_rng(7)
        for _ in range(10):
            q = rng.normal(size=4)
            q /= np.linalg.norm(q)
            t = rng.uniform(-0.5, 0.5, size=3)
            T_raw = pose_to_se3(np.concatenate([t, q]))
            got = raw_tf_to_torso_ros_sana_9d(T_raw)

            T_ros = TORSO_RAW_TO_ROS_SE3 @ T_raw
            pos_ref = T_ros[:3, 3]
            R_ref = T_ros[:3, :3] @ SANA_FLANGE_AXES
            r6_ref = R_ref[:, :2].T.reshape(6)
            np.testing.assert_allclose(got[:3], pos_ref, atol=1e-12)
            np.testing.assert_allclose(got[3:9], r6_ref, atol=1e-12)

        T_id = np.eye(4, dtype=np.float64)
        T_id[:3, 3] = [0.5, -0.1, 0.3]
        out = raw_tf_to_torso_ros_sana_9d(T_id)
        np.testing.assert_allclose(out[:3], [0.3, 0.5, -0.1], atol=1e-12)

    def test_decode_galbot_rgb_preserves_rgb_channel_order(self):
        png_bytes = _make_png_bgr(200, 40, 20, h=32, w=48)
        rgb, ts = decode_galbot_rgb({"header": {"timestamp_ns": 123456}, "format": "rgb8", "data": png_bytes})
        self.assertEqual(ts, 123456)
        self.assertEqual(rgb.shape, (32, 48, 3))
        self.assertEqual(tuple(int(v) for v in rgb[0, 0]), (200, 40, 20))

    def test_task_presets_match_training_verbatim(self):
        self.assertEqual(
            resolve_task_instruction(1, None)[1],
            "Use the right arm to pick up the soft parcel, rotate left, and place it onto the left conveyor belt",
        )
        self.assertEqual(
            resolve_task_instruction(2, None)[1],
            "Use both arms to lift the cardboard box, rotate left, and place it onto the left conveyor belt",
        )
        self.assertEqual(
            resolve_task_instruction(3, None)[1],
            "Use the left arm to pick up the soft parcel and place it onto the left conveyor belt",
        )
        self.assertEqual(resolve_task_instruction(None, "custom cmd")[1], "custom cmd")
        with self.assertRaises(ValueError):
            resolve_task_instruction(None, None)

    def test_urdf_fk_sanity(self):
        urdf = Path("/home/galbot/jiangxirui/galbot_one_golf_description/urdf/galbot_one_golf.urdf")
        if urdf.is_file():
            fk = URDFTorsoRosSanaFK(urdf)
            q14 = list(DEFAULT_START_POSE_LEFT_ARM) + list(DEFAULT_START_POSE_RIGHT_ARM)
            eef18 = fk.compute_dual_arm_18d(q14)
            self.assertEqual(eef18.shape, (18,))
            self.assertGreater(eef18[0], 0.1)
            self.assertGreater(eef18[1], 0.2)
            self.assertGreater(eef18[9], 0.1)
            self.assertLess(eef18[10], -0.2)


class TestSafetyAndTimeoutChecks(unittest.TestCase):
    def _base_state(self) -> np.ndarray:
        s = np.zeros(16, dtype=np.float64)
        s[0:7] = DEFAULT_START_POSE_LEFT_ARM
        s[7] = 0.095
        s[8:15] = DEFAULT_START_POSE_RIGHT_ARM
        s[15] = 0.095
        return s

    def _cmd_from_state(self, s16: np.ndarray, delta: float = 0.0, wz: float = 0.0) -> np.ndarray:
        c = np.zeros(35, dtype=np.float32)
        c[0:7] = s16[0:7] + delta
        c[7] = s16[7]
        c[8:15] = s16[8:15]
        c[15] = s16[15]
        c[34] = wz
        return c

    def test_startup_jump_reject_and_smooth_ramp(self):
        s16 = self._base_state()
        big_cmd = self._cmd_from_state(s16, delta=0.40, wz=0.30)

        ctrl_rej = SafetyController(GalbotG1Config(startup_policy="reject", startup_jump_threshold_rad=0.25))
        with self.assertRaises(SafetyLimitError):
            ctrl_rej.evaluate(big_cmd, s16, dry_run=False)

        ctrl_sm = SafetyController(
            GalbotG1Config(
                startup_policy="smooth",
                startup_jump_threshold_rad=0.25,
                startup_approach_speed_rad_s=0.30,
                control_fps=30.0,
            )
        )
        res = ctrl_sm.evaluate(big_cmd, s16, dry_run=False)
        self.assertEqual(res.phase, "startup_ramp")
        self.assertTrue(res.hit_startup_threshold)
        self.assertAlmostEqual(res.max_cmd_delta_rad, 0.01, places=5)
        self.assertEqual(res.chassis_wz, 0.0)

    def test_chassis_limit_deadzone_and_gripper_range(self):
        s16 = self._base_state()
        cfg = GalbotG1Config(
            startup_policy="reject",
            chassis_max_angular_vel_z=0.60,
            chassis_deadzone_rad_s=0.02,
            gripper_hold_enabled=False,
        )
        ctrl = SafetyController(cfg)

        c1 = self._cmd_from_state(s16, delta=0.0, wz=0.015)
        c1[7] = -0.05
        c1[15] = 0.25
        r1 = ctrl.evaluate(c1, s16, dry_run=False)
        self.assertEqual(r1.chassis_wz, 0.0)
        self.assertEqual(r1.left_gripper_m, 0.0)
        self.assertEqual(r1.right_gripper_m, 0.10)

        c2 = self._cmd_from_state(s16, delta=0.0, wz=1.2)
        r2 = ctrl.evaluate(c2, s16, dry_run=False)
        self.assertAlmostEqual(r2.chassis_wz, 0.60, places=6)
        self.assertTrue(r2.hit_chassis_limit)

    def test_raw_wrist_force_limit(self):
        s16 = self._base_state()
        ctrl = SafetyController(GalbotG1Config(startup_policy="reject", hard_raw_force_limit_n=120.0))
        c = self._cmd_from_state(s16)
        with self.assertRaises(SafetyLimitError):
            ctrl.evaluate(c, s16, dry_run=False, raw_force_norm_lr=(125.0, 20.0))

    def test_timestamp_checker_rejects_expired_and_stalled_frames(self):
        now_ns = [1_700_000_000_000_000_000]
        now_mono = [100.0]
        checker = SensorTimestampChecker(
            GalbotG1Config(max_camera_age_s=0.5, max_camera_unchanged_s=1.0, max_ft_age_s=0.25),
            wall_ns_fn=lambda: now_ns[0],
            mono_s_fn=lambda: now_mono[0],
        )
        age = checker.check_camera("head_left", now_ns[0] - 50_000_000)
        self.assertAlmostEqual(age, 50.0, places=1)
        with self.assertRaises(SensorTimeoutError):
            checker.check_timestamp("ft:left_wrist", now_ns[0] - 300_000_000, 0.25)

        fixed_ts = now_ns[0]
        checker.check_camera("left_arm", fixed_ts)
        now_mono[0] += 1.2
        now_ns[0] += 100_000_000
        with self.assertRaises(SensorTimeoutError):
            checker.check_camera("left_arm", fixed_ts)


class TestEndToEndWithMockServer(unittest.TestCase):
    def _run_case(
        self,
        *,
        async_delay_steps: int,
        dry_run: bool,
        dispatch_hz: float = 120.0,
        next_plan_sleep_s: float = 0.0,
        push_frame_sleep_s: float = 0.0,
        advertise_jpeg: bool = True,
        image_encoding: str = "auto",
        async_push: bool = True,
    ):
        srv = MockSanaServer(
            async_delay_steps=async_delay_steps,
            chunk_size=32,
            stride=4,
            fps=30.0,
            next_plan_sleep_s=next_plan_sleep_s,
            push_frame_sleep_s=push_frame_sleep_s,
            command_offset_rad=0.01,
            chassis_wz=0.25,
            advertise_jpeg=advertise_jpeg,
        )
        backend = MockGalbotRobotBackend()
        sdk = _make_mock_sdk(backend)
        try:
            with GalbotPolicyClient("127.0.0.1", srv.port, image_encoding=image_encoding) as policy:
                warnings = validate_galbot_g1_description(policy.description)
                self.assertEqual(warnings, [])
                cfg = GalbotG1Config(
                    dry_run=dry_run,
                    control_fps=float(policy.description["fps"]),
                    dispatch_hz=dispatch_hz,
                    sdk_init_wait_s=0.0,
                    reset_start_pose=False,
                    confirm_before_motion=False,
                    startup_policy="reject",
                    record_jsonl=False,
                )
                robot = GalbotG1Robot(cfg, sdk_loader=lambda: sdk)
                robot.connect()
                try:
                    res = run_sana_episode(
                        policy,
                        robot,
                        TASK_PRESETS[1][1],
                        control_steps=64,
                        paced=(dispatch_hz > 30.0 and not dry_run)
                        or (next_plan_sleep_s > 0.0)
                        or (push_frame_sleep_s > 0.0),
                        next_plan_stop_s=0.04,
                        async_push=async_push,
                    )
                finally:
                    robot.disconnect()
            return res, srv, backend
        finally:
            srv.close()

    def test_sync_dry_run_raw_payloads_and_zero_actuation(self):
        # Legacy server without JPEG advertisement -> auto falls back to raw RGB
        res, srv, backend = self._run_case(
            async_delay_steps=0,
            dry_run=True,
            dispatch_hz=30.0,
            advertise_jpeg=False,
            image_encoding="auto",
        )
        self.assertIsNone(res["failure"])
        self.assertEqual(res["control_steps"], 64)
        self.assertEqual(res["chunks"], 2)
        self.assertFalse(backend.controllers_started)
        self.assertEqual(len(backend.arm_cmds), 0)
        self.assertEqual(len(backend.base_vels), 0)

        arrs = srv.received_start_arrays
        assert arrs is not None
        self.assertEqual(arrs["image/head_left"].shape, (384, 480, 3))
        self.assertEqual(arrs["image/left_arm"].shape, (192, 256, 3))
        self.assertEqual(arrs["image/right_arm"].shape, (192, 256, 3))
        self.assertEqual(arrs["image/head_left"].dtype, np.uint8)
        self.assertEqual(arrs["state"].shape, (46,))
        self.assertEqual(arrs["state"].dtype, np.float64)
        self.assertEqual(tuple(int(v) for v in arrs["image/head_left"][10, 10]), (200, 40, 20))
        self.assertEqual(tuple(int(v) for v in arrs["image/left_arm"][10, 10]), (20, 210, 30))
        self.assertEqual(tuple(int(v) for v in arrs["image/right_arm"][10, 10]), (30, 50, 220))
        np.testing.assert_allclose(arrs["state"][34:40], backend.left_ft, atol=1e-6)
        np.testing.assert_allclose(arrs["state"][40:46], backend.right_ft, atol=1e-6)
        self.assertEqual(srv.received_push_steps, list(range(4, 64, 4)))

    def test_jpeg_wire_encoding_roundtrip_and_async_push_hides_latency(self):
        # Server advertises JPEG + 60 ms push_frame latency: async_push keeps 64 steps near 30 Hz (~2.13 s)!
        res, srv, backend = self._run_case(
            async_delay_steps=8,
            dry_run=True,
            dispatch_hz=30.0,
            push_frame_sleep_s=0.06,
            advertise_jpeg=True,
            image_encoding="auto",
            async_push=True,
        )
        self.assertIsNone(res["failure"])
        self.assertEqual(res["control_steps"], 64)
        self.assertEqual(res["chunks"], 3)
        arrs = srv.received_start_arrays
        assert arrs is not None
        self.assertIn("jpeg/head_left", arrs)
        self.assertIn("jpeg/left_arm", arrs)
        self.assertIn("jpeg/right_arm", arrs)
        self.assertNotIn("image/head_left", arrs)
        # Decoded RGB on server preserves channel order (not BGR-swapped!)
        self.assertEqual(srv.decoded_start_images["head_left"].shape, (384, 480, 3))
        self.assertEqual(srv.decoded_start_images["left_arm"].shape, (192, 256, 3))
        self.assertEqual(srv.decoded_start_images["right_arm"].shape, (192, 256, 3))
        np.testing.assert_allclose(srv.decoded_start_images["head_left"][10, 10], [200, 40, 20], atol=3)
        np.testing.assert_allclose(srv.decoded_start_images["left_arm"][10, 10], [20, 210, 30], atol=3)
        np.testing.assert_allclose(srv.decoded_start_images["right_arm"][10, 10], [30, 50, 220], atol=3)
        # 64 steps at 30 Hz = 2.13s; with async_push, 15 * 60ms = 0.9s network RTT is completely hidden!
        self.assertLess(res["seconds"], 2.7)
        self.assertEqual(srv.received_push_steps, list(range(4, 64, 4)))

    def test_explicit_jpeg_fails_fast_on_legacy_server(self):
        srv = MockSanaServer(advertise_jpeg=False)
        try:
            with self.assertRaises(ValueError):
                GalbotPolicyClient("127.0.0.1", srv.port, image_encoding="jpeg")
        finally:
            srv.close()

    def test_async_push_connection_drop_stops_robot_safely(self):
        srv = MockSanaServer(async_delay_steps=8, drop_on_push_count=2, chassis_wz=0.30)
        backend = MockGalbotRobotBackend()
        sdk = _make_mock_sdk(backend)
        try:
            with GalbotPolicyClient("127.0.0.1", srv.port) as policy:
                cfg = GalbotG1Config(
                    dry_run=False,
                    control_fps=30.0,
                    dispatch_hz=30.0,
                    sdk_init_wait_s=0.0,
                    reset_start_pose=False,
                    confirm_before_motion=False,
                    startup_policy="reject",
                    record_jsonl=False,
                )
                robot = GalbotG1Robot(cfg, sdk_loader=lambda: sdk)
                robot.connect()
                try:
                    res = run_sana_episode(
                        policy, robot, TASK_PRESETS[1][1], control_steps=40, paced=True, async_push=True
                    )
                finally:
                    robot.disconnect()
            self.assertIsNotNone(res["failure"])
            self.assertEqual(backend.base_vels[-1], 0.0)
            self.assertGreaterEqual(backend.stop_base_calls, 1)
        finally:
            srv.close()

    def test_async_memory_rtc_interpolation_and_delay_stop(self):
        res, srv, backend = self._run_case(
            async_delay_steps=8, dry_run=False, dispatch_hz=120.0, next_plan_sleep_s=0.08
        )
        self.assertIsNone(res["failure"])
        self.assertEqual(res["control_steps"], 64)
        self.assertEqual(res["chunks"], 3)
        self.assertTrue(backend.controllers_started)
        self.assertGreater(len(backend.arm_cmds), 100)
        self.assertIn(0.0, backend.base_vels)
        self.assertEqual(backend.base_vels[-1], 0.0)
        self.assertGreaterEqual(backend.stop_base_calls, 1)

    def test_disconnect_zeros_chassis(self):
        srv = MockSanaServer(async_delay_steps=0, drop_on_next_plan=True, chassis_wz=0.30)
        backend = MockGalbotRobotBackend()
        sdk = _make_mock_sdk(backend)
        try:
            with GalbotPolicyClient("127.0.0.1", srv.port) as policy:
                cfg = GalbotG1Config(
                    dry_run=False,
                    control_fps=30.0,
                    dispatch_hz=30.0,
                    sdk_init_wait_s=0.0,
                    reset_start_pose=False,
                    confirm_before_motion=False,
                    startup_policy="reject",
                    record_jsonl=False,
                )
                robot = GalbotG1Robot(cfg, sdk_loader=lambda: sdk)
                robot.connect()
                try:
                    res = run_sana_episode(policy, robot, TASK_PRESETS[1][1], control_steps=40, paced=False)
                finally:
                    robot.disconnect()
            self.assertIsNotNone(res["failure"])
            self.assertEqual(backend.base_vels[-1], 0.0)
            self.assertGreaterEqual(backend.stop_base_calls, 1)
        finally:
            srv.close()

    def test_sensor_timeout_stops_robot(self):
        srv = MockSanaServer(async_delay_steps=0, chassis_wz=0.30)
        backend = MockGalbotRobotBackend()
        sdk = _make_mock_sdk(backend)
        try:
            with GalbotPolicyClient("127.0.0.1", srv.port) as policy:
                cfg = GalbotG1Config(
                    dry_run=False,
                    control_fps=30.0,
                    dispatch_hz=30.0,
                    sdk_init_wait_s=0.0,
                    reset_start_pose=False,
                    confirm_before_motion=False,
                    startup_policy="reject",
                    max_ft_age_s=0.25,
                    record_jsonl=False,
                )
                robot = GalbotG1Robot(cfg, sdk_loader=lambda: sdk)
                robot.connect()
                backend.ft_age_offset_ns = 500_000_000
                try:
                    res = run_sana_episode(policy, robot, TASK_PRESETS[1][1], control_steps=10, paced=False)
                finally:
                    robot.disconnect()
            self.assertIsNotNone(res["failure"])
            self.assertIn("SensorTimeoutError", res["reason"])
            self.assertGreaterEqual(backend.stop_base_calls, 1)
        finally:
            srv.close()

    def test_ctrl_c_interrupts_blocking_next_plan(self):
        srv = MockSanaServer(async_delay_steps=0, next_plan_sleep_s=5.0, chassis_wz=0.30)
        backend = MockGalbotRobotBackend()
        sdk = _make_mock_sdk(backend)
        stop_event = threading.Event()
        try:
            with GalbotPolicyClient("127.0.0.1", srv.port) as policy:
                cfg = GalbotG1Config(
                    dry_run=False,
                    control_fps=30.0,
                    dispatch_hz=30.0,
                    sdk_init_wait_s=0.0,
                    reset_start_pose=False,
                    confirm_before_motion=False,
                    startup_policy="reject",
                    record_jsonl=False,
                )
                robot = GalbotG1Robot(cfg, sdk_loader=lambda: sdk)
                robot.connect()

                def _trigger_stop():
                    time.sleep(0.15)
                    stop_event.set()

                threading.Thread(target=_trigger_stop, daemon=True).start()
                t0 = time.monotonic()
                try:
                    res = run_sana_episode(
                        policy,
                        robot,
                        TASK_PRESETS[1][1],
                        control_steps=64,
                        paced=False,
                        stop_event=stop_event,
                    )
                finally:
                    robot.disconnect()
                elapsed = time.monotonic() - t0
            self.assertEqual(res["reason"], "interrupted")
            self.assertIsNone(res["failure"])
            self.assertLess(elapsed, 1.5)
            self.assertEqual(backend.base_vels[-1], 0.0)
            self.assertGreaterEqual(backend.stop_base_calls, 1)
        finally:
            srv.close()

    def test_background_interp_error_stops_without_deadlock(self):
        """Regression test: surfacing _interp_error inside send_command() must not self-deadlock on _interp_lock."""
        backend = MockGalbotRobotBackend()
        sdk = _make_mock_sdk(backend)
        cfg = GalbotG1Config(
            dry_run=False,
            control_fps=30.0,
            dispatch_hz=120.0,
            sdk_init_wait_s=0.0,
            reset_start_pose=False,
            confirm_before_motion=False,
            startup_policy="reject",
            record_jsonl=False,
        )
        robot = GalbotG1Robot(cfg, sdk_loader=lambda: sdk)
        robot.connect()
        try:
            obs = robot.read_observation()
            cmd = np.zeros(35, dtype=np.float32)
            cmd[0:16] = obs.state_46d[0:16].astype(np.float32)
            cmd[34] = 0.20
            robot.send_command(cmd, cmd)

            # Simulate a background 120 Hz arm interpolation publish error (e.g. PUBLISH_FAIL).
            with robot._interp_lock:
                robot._interp_error = RuntimeError("simulated PUBLISH_FAIL")

            t0 = time.monotonic()
            with self.assertRaises(RuntimeError) as ctx:
                robot.send_command(cmd, cmd)
            self.assertLess(time.monotonic() - t0, 1.0)
            self.assertIn("simulated PUBLISH_FAIL", str(ctx.exception))
            self.assertEqual(backend.base_vels[-1], 0.0)
            self.assertGreaterEqual(backend.stop_base_calls, 1)
        finally:
            robot.disconnect()


if __name__ == "__main__":
    unittest.main(verbosity=2)
