# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
#
# SPDX-License-Identifier: Apache-2.0

"""TCP binary RPC client for ``sana_robot.deploy.server`` with JPEG wire encoding and async frame pushing.

Reuses the ``SANAROBT`` protocol constants, ``Plan``, ``resize_frame``, and ``episode_summary``
from ``sana_robot.deploy.client``, while adding:
  - cooperative ``stop_event`` cancellation and periodic wait callbacks;
  - optional JPEG wire encoding (``jpeg/<camera>``) negotiated via ``describe()["image_encodings"]``;
  - an ordered single-thread ``AsyncFramePusher`` so ``push_frame`` never blocks the 30 Hz control loop.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
import json
import socket
import threading
import time
from typing import Any

import cv2
import numpy as np

from sana_robot.deploy.client import MAGIC, PREFIX, Plan, episode_summary, resize_frame

EXPECTED_CAMERAS_GALBOT_G1: dict[str, tuple[int, int]] = {
    "head_left": (384, 480),
    "left_arm": (192, 256),
    "right_arm": (192, 256),
}

EXPECTED_STATE_FIELDS_46: list[list[Any]] = [
    ["left_joints", 7],
    ["left_gripper", 1],
    ["right_joints", 7],
    ["right_gripper", 1],
    ["left_eef_position", 3],
    ["left_eef_rotation", 6],
    ["right_eef_position", 3],
    ["right_eef_rotation", 6],
    ["left_wrist_effort", 6],
    ["right_wrist_effort", 6],
]

EXPECTED_COMMAND_FIELDS_35: list[list[Any]] = [
    ["left_joints", 7],
    ["left_gripper", 1],
    ["right_joints", 7],
    ["right_gripper", 1],
    ["left_eef_position", 3],
    ["left_eef_rotation", 6],
    ["right_eef_position", 3],
    ["right_eef_rotation", 6],
    ["chassis_wz", 1],
]


def encode_jpeg_rgb(rgb_frame: np.ndarray, quality: int = 92) -> np.ndarray:
    """Encode a uint8 RGB image ``[H, W, 3]`` into a 1D uint8 JPEG byte array."""
    q = int(quality)
    if not (1 <= q <= 100):
        raise ValueError(f"jpeg_quality must be in [1, 100], got {quality}")
    bgr = cv2.cvtColor(np.asarray(rgb_frame, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if not ok:
        raise RuntimeError("cv2.imencode('.jpg', ...) failed")
    return np.ascontiguousarray(encoded.reshape(-1), dtype=np.uint8)


def _send_all(
    connection: socket.socket,
    data: bytes | bytearray | memoryview,
    *,
    timeout: float | None = None,
    stop_event: threading.Event | None = None,
    poll_interval_s: float = 0.05,
) -> None:
    """Write all bytes to the socket while checking ``stop_event`` and enforcing ``timeout``."""
    view = memoryview(data)
    if view.format != "B":
        view = view.cast("B")
    total = len(view)
    if total == 0:
        return

    prev_timeout = connection.gettimeout()
    eff_timeout = prev_timeout if timeout is None else float(timeout)
    deadline = None if eff_timeout is None else (time.monotonic() + eff_timeout)
    sent = 0
    try:
        while sent < total:
            if stop_event is not None and stop_event.is_set():
                raise InterruptedError("Stopped while sending message to policy server")
            if deadline is not None:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    raise TimeoutError("Timed out while sending message to policy server")
                step_timeout = min(poll_interval_s, rem) if stop_event is not None else rem
            else:
                step_timeout = poll_interval_s if stop_event is not None else None
            connection.settimeout(step_timeout)
            try:
                count = connection.send(view[sent:])
            except socket.timeout:
                continue
            if count == 0:
                raise ConnectionError("the connection was closed during send")
            sent += count
    finally:
        try:
            connection.settimeout(prev_timeout)
        except OSError:
            pass


def send_message(
    connection: socket.socket,
    header: dict[str, Any],
    arrays: Mapping[str, np.ndarray] | None = None,
    *,
    timeout: float | None = None,
    stop_event: threading.Event | None = None,
) -> int:
    """Send a JSON header and named contiguous NumPy arrays as one ``SANAROBT`` message.

    Returns total payload bytes transmitted.
    """
    contiguous = {name: np.ascontiguousarray(array) for name, array in (arrays or {}).items()}
    layout = [
        {"name": name, "dtype": array.dtype.str, "shape": list(array.shape)}
        for name, array in contiguous.items()
    ]
    head = json.dumps({**header, "arrays": layout}).encode("utf-8")
    total_array_bytes = sum(int(array.nbytes) for array in contiguous.values())
    prefix_and_head = PREFIX.pack(MAGIC, len(head), total_array_bytes) + head
    _send_all(connection, prefix_and_head, timeout=timeout, stop_event=stop_event)
    for array in contiguous.values():
        _send_all(connection, memoryview(array).cast("B"), timeout=timeout, stop_event=stop_event)
    return len(prefix_and_head) + total_array_bytes


def receive_bytes(
    connection: socket.socket,
    size: int,
    *,
    timeout: float | None = None,
    stop_event: threading.Event | None = None,
    poll_interval_s: float = 0.05,
    on_wait_tick: Callable[[float], None] | None = None,
    wait_started_mono: float | None = None,
) -> bytearray:
    """Read exactly ``size`` bytes while checking ``stop_event`` and calling ``on_wait_tick``."""
    data = bytearray(size)
    if size == 0:
        return data
    view = memoryview(data)
    prev_timeout = connection.gettimeout()
    eff_timeout = prev_timeout if timeout is None else float(timeout)
    started = time.monotonic() if wait_started_mono is None else wait_started_mono
    deadline = None if eff_timeout is None else (started + eff_timeout)
    need_poll = (stop_event is not None) or (on_wait_tick is not None)
    received = 0
    try:
        while received < size:
            if stop_event is not None and stop_event.is_set():
                raise InterruptedError("Stopped while waiting for policy server reply")
            now = time.monotonic()
            if deadline is not None:
                rem = deadline - now
                if rem <= 0.0:
                    raise TimeoutError(f"Timed out waiting for policy server reply after {now - started:.2f}s")
                step_timeout = min(poll_interval_s, rem) if need_poll else rem
            else:
                step_timeout = poll_interval_s if need_poll else None
            connection.settimeout(step_timeout)
            try:
                count = connection.recv_into(view[received:])
            except socket.timeout:
                if on_wait_tick is not None:
                    on_wait_tick(time.monotonic() - started)
                continue
            if count == 0:
                raise ConnectionError("the connection was closed")
            received += count
    finally:
        try:
            connection.settimeout(prev_timeout)
        except OSError:
            pass
    return data


def receive_message(
    connection: socket.socket,
    *,
    timeout: float | None = None,
    stop_event: threading.Event | None = None,
    poll_interval_s: float = 0.05,
    on_wait_tick: Callable[[float], None] | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Receive one ``SANAROBT`` message and return ``(header, arrays)``."""
    started = time.monotonic()
    prefix_raw = receive_bytes(
        connection,
        PREFIX.size,
        timeout=timeout,
        stop_event=stop_event,
        poll_interval_s=poll_interval_s,
        on_wait_tick=on_wait_tick,
        wait_started_mono=started,
    )
    magic, head_size, arrays_size = PREFIX.unpack(prefix_raw)
    if magic != MAGIC:
        raise ConnectionError(f"Peer does not speak the SANAROBT protocol (got magic={magic!r})")
    head_raw = receive_bytes(
        connection,
        head_size,
        timeout=timeout,
        stop_event=stop_event,
        poll_interval_s=poll_interval_s,
        on_wait_tick=on_wait_tick,
        wait_started_mono=started,
    )
    header = json.loads(head_raw.decode("utf-8"))
    data = receive_bytes(
        connection,
        arrays_size,
        timeout=timeout,
        stop_event=stop_event,
        poll_interval_s=poll_interval_s,
        on_wait_tick=on_wait_tick,
        wait_started_mono=started,
    )
    arrays: dict[str, np.ndarray] = {}
    offset = 0
    for entry in header.pop("arrays", []):
        dtype = np.dtype(entry["dtype"])
        shape = [int(dim) for dim in entry["shape"]]
        count = int(np.prod(shape)) if shape else 1
        arr = np.frombuffer(data, dtype=dtype, count=count, offset=offset).reshape(shape)
        arrays[entry["name"]] = arr.copy()
        offset += count * dtype.itemsize
    if offset != arrays_size:
        raise ConnectionError(
            f"SANAROBT payload size mismatch: unpacked {offset} bytes, header promised {arrays_size}"
        )
    return header, arrays


class GalbotPolicyClient:
    """Thread-safe TCP client for ``sana_robot.deploy.server`` over one ``TCP_NODELAY`` socket."""

    def __init__(
        self,
        host: str,
        port: int,
        *,
        timeout: float = 600.0,
        connect_timeout: float = 15.0,
        rpc_timeout: float = 30.0,
        image_encoding: str = "auto",
        jpeg_quality: int = 92,
    ) -> None:
        if image_encoding not in ("auto", "jpeg", "raw"):
            raise ValueError(f"image_encoding must be 'auto', 'jpeg', or 'raw', got {image_encoding!r}")
        if not (1 <= int(jpeg_quality) <= 100):
            raise ValueError(f"jpeg_quality must be in [1, 100], got {jpeg_quality}")

        self.host = str(host)
        self.port = int(port)
        self.start_timeout = float(timeout)
        self.rpc_timeout = float(rpc_timeout)
        self.requested_image_encoding = str(image_encoding)
        self.jpeg_quality = int(jpeg_quality)
        self.last_tx_bytes: int = 0
        self._rpc_lock = threading.Lock()

        self.connection = socket.create_connection((self.host, self.port), timeout=float(connect_timeout))
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.connection.settimeout(self.start_timeout)
        self._closed = False
        try:
            self.description = self.describe(timeout=float(connect_timeout))
            self.image_encoding = self._resolve_image_encoding(self.requested_image_encoding, self.description)
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _resolve_image_encoding(requested: str, description: Mapping[str, Any]) -> str:
        advertised = set(description.get("image_encodings") or ("raw",))
        if requested == "auto":
            return "jpeg" if "jpeg" in advertised else "raw"
        if requested == "jpeg" and "jpeg" not in advertised:
            raise ValueError(
                "Requested --image-encoding jpeg, but the remote server did not advertise JPEG support in describe(). "
                "Update and restart sana_robot/deploy/server.py on the GPU server, or pass --image-encoding raw."
            )
        return requested

    def __enter__(self) -> GalbotPolicyClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def call(
        self,
        method: str,
        arguments: dict[str, Any] | None = None,
        arrays: Mapping[str, np.ndarray] | None = None,
        *,
        timeout: float | None = None,
        stop_event: threading.Event | None = None,
        on_wait_tick: Callable[[float], None] | None = None,
    ) -> tuple[Any, dict[str, np.ndarray]]:
        eff_timeout = self.rpc_timeout if timeout is None else float(timeout)
        with self._rpc_lock:
            self.last_tx_bytes = send_message(
                self.connection,
                {"method": method, "arguments": arguments or {}},
                arrays,
                timeout=eff_timeout,
                stop_event=stop_event,
            )
            reply, reply_arrays = receive_message(
                self.connection,
                timeout=eff_timeout,
                stop_event=stop_event,
                on_wait_tick=on_wait_tick,
            )
        if "error" in reply:
            raise RuntimeError(f"Policy server failed in {method}:\n{reply['error']}")
        return reply["result"], reply_arrays

    def describe(self, *, timeout: float | None = None) -> dict[str, Any]:
        result, _ = self.call("describe", timeout=timeout)
        return dict(result)

    def observation(
        self, images: Mapping[str, np.ndarray], state: np.ndarray | Sequence[float]
    ) -> dict[str, np.ndarray]:
        """Resize RGB images to server sizes, optionally JPEG-encode them, and pack float64 state."""
        sizes = self.description["cameras"]
        resize = str(self.description["resize"])
        missing = [cam for cam in sizes if cam not in images]
        if missing:
            raise KeyError(f"Observation images missing required server cameras: {missing}")
        arrays: dict[str, np.ndarray] = {}
        for camera, target_size in sizes.items():
            img = np.asarray(images[camera], dtype=np.uint8)
            resized = resize_frame(img, target_size, resize)
            if self.image_encoding == "jpeg":
                arrays[f"jpeg/{camera}"] = encode_jpeg_rgb(resized, self.jpeg_quality)
            else:
                arrays[f"image/{camera}"] = resized
        state_arr = np.ascontiguousarray(state, dtype=np.float64)
        if not np.all(np.isfinite(state_arr)):
            raise ValueError(f"Observation state contains non-finite values: {state_arr}")
        arrays["state"] = state_arr
        return arrays

    def start(
        self,
        instruction: str,
        images: Mapping[str, np.ndarray],
        state: np.ndarray | Sequence[float],
        *,
        timeout: float | None = None,
        stop_event: threading.Event | None = None,
        on_wait_tick: Callable[[float], None] | None = None,
    ) -> Plan:
        eff_timeout = self.start_timeout if timeout is None else float(timeout)
        result, arrays = self.call(
            "start",
            {"instruction": str(instruction)},
            self.observation(images, state),
            timeout=eff_timeout,
            stop_event=stop_event,
            on_wait_tick=on_wait_tick,
        )
        cmds = np.asarray(arrays["commands"], dtype=np.float32)
        return Plan(commands=cmds, chunk=int(result["chunk"]), generate_ms=float(result["generate_ms"]))

    def push_frame(
        self,
        images: Mapping[str, np.ndarray],
        state: np.ndarray | Sequence[float],
        *,
        timeout: float | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        self.call(
            "push_frame",
            arrays=self.observation(images, state),
            timeout=timeout,
            stop_event=stop_event,
        )

    def next_plan(
        self,
        *,
        timeout: float | None = None,
        stop_event: threading.Event | None = None,
        on_wait_tick: Callable[[float], None] | None = None,
    ) -> Plan:
        result, arrays = self.call(
            "next_plan",
            timeout=timeout,
            stop_event=stop_event,
            on_wait_tick=on_wait_tick,
        )
        cmds = np.asarray(arrays["commands"], dtype=np.float32)
        return Plan(commands=cmds, chunk=int(result["chunk"]), generate_ms=float(result["generate_ms"]))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.connection.close()
        except OSError:
            pass


class AsyncFramePusher:
    """Single-worker FIFO sender that runs ``resize + JPEG encode + push_frame`` off the control thread.

    Preserves strict frame ordering and provides ``flush()`` so the control loop ensures all prior
    ``push_frame`` RPCs have completed on the socket before invoking ``next_plan()``.
    """

    def __init__(
        self,
        policy: GalbotPolicyClient,
        *,
        max_pending: int = 4,
        rpc_timeout_s: float = 30.0,
        stop_event: threading.Event | None = None,
    ) -> None:
        if max_pending < 1:
            raise ValueError(f"max_pending must be >= 1, got {max_pending}")
        self._policy = policy
        self._max_pending = int(max_pending)
        self._rpc_timeout_s = float(rpc_timeout_s)
        self._stop_event = stop_event

        self._cond = threading.Condition()
        self._queue: deque[tuple[dict[str, np.ndarray], np.ndarray]] = deque()
        self._in_flight: bool = False
        self._closed: bool = False
        self._error: BaseException | None = None

        self.push_ms: list[float] = []
        self.tx_bytes: list[int] = []

        self._thread = threading.Thread(target=self._worker_loop, name="sana-push-frame", daemon=True)
        self._thread.start()

    def check_error(self) -> None:
        with self._cond:
            err = self._error
        if err is not None:
            raise err

    def submit(
        self,
        images: Mapping[str, np.ndarray],
        state: np.ndarray,
        *,
        timeout: float | None = None,
        stop_event: threading.Event | None = None,
        on_wait_tick: Callable[[float], None] | None = None,
    ) -> float:
        """Enqueue one observation for background ``push_frame`` transmission.

        Applies bounded backpressure when ``max_pending`` frames are already pending,
        returning the wait duration in seconds.
        """
        eff_timeout = self._rpc_timeout_s if timeout is None else float(timeout)
        eff_stop = stop_event if stop_event is not None else self._stop_event
        started = time.monotonic()
        deadline = started + eff_timeout
        waited = 0.0
        with self._cond:
            while (
                (len(self._queue) + (1 if self._in_flight else 0)) >= self._max_pending
                and self._error is None
                and not self._closed
            ):
                if eff_stop is not None and eff_stop.is_set():
                    raise InterruptedError("Stopped while waiting for async push_frame queue slot")
                now = time.monotonic()
                waited = now - started
                rem = deadline - now
                if rem <= 0.0:
                    raise TimeoutError(
                        f"Timed out waiting for async push_frame queue slot ({self._max_pending}/{self._max_pending} "
                        f"pending after {waited:.2f}s)"
                    )
                self._cond.wait(timeout=min(0.05, rem))
                waited = time.monotonic() - started
                if (
                    (len(self._queue) + (1 if self._in_flight else 0)) >= self._max_pending
                    and on_wait_tick is not None
                ):
                    on_wait_tick(waited)
            if self._error is not None:
                raise self._error
            if self._closed:
                raise RuntimeError("AsyncFramePusher is closed")
            self._queue.append((dict(images), np.asarray(state, dtype=np.float64)))
            self._cond.notify_all()
        return waited

    def flush(
        self,
        *,
        timeout: float = 30.0,
        stop_event: threading.Event | None = None,
        on_wait_tick: Callable[[float], None] | None = None,
    ) -> None:
        """Wait until all previously submitted ``push_frame`` calls have finished on the wire."""
        started = time.monotonic()
        deadline = started + float(timeout)
        eff_stop = stop_event if stop_event is not None else self._stop_event
        with self._cond:
            while (self._queue or self._in_flight) and self._error is None and not self._closed:
                if eff_stop is not None and eff_stop.is_set():
                    raise InterruptedError("Stopped while flushing pending push_frame requests")
                now = time.monotonic()
                rem = deadline - now
                if rem <= 0.0:
                    raise TimeoutError(f"Timed out flushing pending push_frame requests after {now - started:.2f}s")
                self._cond.wait(timeout=min(0.05, rem))
                if (self._queue or self._in_flight) and on_wait_tick is not None:
                    on_wait_tick(time.monotonic() - started)
            if self._error is not None:
                raise self._error

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._queue.clear()
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while not self._queue and not self._closed:
                    self._cond.wait(timeout=0.1)
                if self._closed:
                    return
                images, state = self._queue.popleft()
                self._in_flight = True

            t0 = time.perf_counter()
            err: BaseException | None = None
            try:
                self._policy.push_frame(
                    images,
                    state,
                    timeout=self._rpc_timeout_s,
                    stop_event=self._stop_event,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                tx_b = self._policy.last_tx_bytes
            except BaseException as exc:
                err = exc
                elapsed_ms = 0.0
                tx_b = 0

            with self._cond:
                self._in_flight = False
                if err is not None:
                    if self._error is None:
                        self._error = err
                    self._queue.clear()
                    self._cond.notify_all()
                    return
                self.push_ms.append(elapsed_ms)
                self.tx_bytes.append(tx_b)
                self._cond.notify_all()


def validate_galbot_g1_description(description: Mapping[str, Any]) -> list[str]:
    """Verify that the server's ``describe()`` output matches Galbot G1's 46D state and 35D command layout.

    Returns non-fatal warning messages (e.g. non-default image resolution); raises ``ValueError``
    if camera names or state/command dimensions do not match.
    """
    warnings: list[str] = []
    required_keys = (
        "fps",
        "video_frame_stride",
        "cameras",
        "resize",
        "async_delay_steps",
        "state_fields",
        "command_fields",
    )
    missing_keys = [k for k in required_keys if k not in description]
    if missing_keys:
        raise ValueError(f"Server describe() missing required keys: {missing_keys}")

    fps = float(description["fps"])
    stride = int(description["video_frame_stride"])
    async_delay = int(description["async_delay_steps"])
    if fps <= 0.0:
        raise ValueError(f"Invalid server fps={fps}")
    if stride <= 0:
        raise ValueError(f"Invalid server video_frame_stride={stride}")
    if async_delay < 0:
        raise ValueError(f"Invalid server async_delay_steps={async_delay}")

    cameras = dict(description["cameras"])
    expected_cam_set = set(EXPECTED_CAMERAS_GALBOT_G1)
    if set(cameras.keys()) != expected_cam_set:
        raise ValueError(
            f"Server cameras mismatch: got {sorted(cameras.keys())}, expected {sorted(expected_cam_set)}"
        )
    for cam, expected_hw in EXPECTED_CAMERAS_GALBOT_G1.items():
        got_hw = tuple(int(v) for v in cameras[cam])
        if got_hw != expected_hw:
            warnings.append(
                f"Server camera {cam!r} resolution is {list(got_hw)} "
                f"(nominal {list(expected_hw)}; following server setting)"
            )

    resize = str(description["resize"])
    if resize not in ("stretch", "crop"):
        raise ValueError(f"Unsupported server resize mode: {resize!r}")
    if resize != "stretch":
        warnings.append(f"Server resize mode is {resize!r} (nominal 'stretch'; following server setting)")

    state_fields = [[str(n), int(w)] for n, w in description["state_fields"]]
    command_fields = [[str(n), int(w)] for n, w in description["command_fields"]]
    state_dim = sum(w for _, w in state_fields)
    cmd_dim = sum(w for _, w in command_fields)

    if state_fields != EXPECTED_STATE_FIELDS_46:
        raise ValueError(
            f"Server state_fields mismatch (dim={state_dim}):\n"
            f"  got:      {state_fields}\n"
            f"  expected: {EXPECTED_STATE_FIELDS_46}"
        )
    if command_fields != EXPECTED_COMMAND_FIELDS_35:
        raise ValueError(
            f"Server command_fields mismatch (dim={cmd_dim}):\n"
            f"  got:      {command_fields}\n"
            f"  expected: {EXPECTED_COMMAND_FIELDS_35}"
        )
    if abs(fps - 30.0) > 1e-3:
        warnings.append(f"Server fps={fps:g} differs from nominal 30.0 Hz (following server setting)")
    if stride != 4:
        warnings.append(f"Server video_frame_stride={stride} differs from nominal 4 (following server setting)")
    return warnings


__all__ = [
    "AsyncFramePusher",
    "EXPECTED_CAMERAS_GALBOT_G1",
    "EXPECTED_COMMAND_FIELDS_35",
    "EXPECTED_STATE_FIELDS_46",
    "GalbotPolicyClient",
    "MAGIC",
    "PREFIX",
    "Plan",
    "encode_jpeg_rgb",
    "episode_summary",
    "receive_bytes",
    "receive_message",
    "resize_frame",
    "send_message",
    "validate_galbot_g1_description",
]
