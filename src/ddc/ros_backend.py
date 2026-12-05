"""Read-only ROS 2 adapter: camera frames and arm state from the teammate's L0/L1 nodes.

``RosCamera`` implements ``ddc.interfaces.Camera`` on the Orbbec ROS driver topics (colour rgb8,
depth 16UC1 mm already aligned to colour, colour camera_info). ``RosArmState`` reads the arm driver's
``/feedback/*`` topics. Both only subscribe: this module must never publish or call services/actions,
because the arm is driven by the teammate's stack.

rclpy exists only on the board (``source /root/agx_arm_ws/wrist_camera/env.sh``), so it is imported
lazily; the pure conversion helpers below are importable and tested anywhere.
"""

from __future__ import annotations

import threading
import time
from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation

from . import robot
from .interfaces import CameraIntrinsics, RGBDFrame
from .real.camera import depth_to_metres

JOINT_NAMES = tuple(f"joint{i}" for i in range(1, 7))


def stamp_s(header) -> float:
    return header.stamp.sec + header.stamp.nanosec * 1e-9


def image_to_rgb(msg) -> np.ndarray:
    """sensor_msgs/Image rgb8 or bgr8 -> (H, W, 3) uint8 RGB (copied, honours row padding)."""
    if msg.encoding not in ("rgb8", "bgr8"):
        raise ValueError(f"unsupported colour encoding {msg.encoding!r}")
    rows = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
    img = rows[:, : msg.width * 3].reshape(msg.height, msg.width, 3)
    return np.ascontiguousarray(img[..., ::-1] if msg.encoding == "bgr8" else img)


def depth_image_to_metres(msg, min_m: float, max_m: float) -> np.ndarray:
    """sensor_msgs/Image 16UC1 (mm, 0 = invalid) -> (H, W) float32 metres."""
    if msg.encoding != "16UC1":
        raise ValueError(f"unsupported depth encoding {msg.encoding!r}")
    dtype = np.dtype(np.uint16).newbyteorder(">" if msg.is_bigendian else "<")
    rows = np.frombuffer(msg.data, dtype).reshape(msg.height, msg.step // 2)
    return depth_to_metres(rows[:, : msg.width], 1.0, min_m, max_m)


def intrinsics_from_camera_info(msg) -> CameraIntrinsics:
    """sensor_msgs/CameraInfo -> CameraIntrinsics. ROS D (plumb_bob 5 / rational_polynomial 8) is
    already in OpenCV order, so it is kept as is; all-zero D means no distortion."""
    k, d = msg.k, tuple(float(c) for c in msg.d)
    return CameraIntrinsics(int(msg.width), int(msg.height), float(k[0]), float(k[4]), float(k[2]), float(k[5]), d if any(d) else ())


def pose_to_matrix(pose) -> np.ndarray:
    """geometry_msgs/Pose -> 4x4."""
    q, p = pose.orientation, pose.position
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    T[:3, 3] = p.x, p.y, p.z
    return T


def joints_from_msg(msg) -> np.ndarray:
    """sensor_msgs/JointState -> joint1..joint6 positions (rad), by name so publisher order doesn't matter."""
    by_name = dict(zip(msg.name, msg.position))
    return np.array([by_name[n] for n in JOINT_NAMES], dtype=float)


def status_from_diagnostics(msg) -> dict:
    """/feedback/arm_status (diagnostic_msgs/DiagnosticArray; S100P 2026-12-05: status[0].values
    holds ``arm_status``, ``motion_status``... as decimal strings) -> ``arm_status`` / ``motion_status`` names."""
    values = {kv.key: kv.value for kv in msg.status[0].values} if msg.status else {}

    def name(key, table):
        try:
            return table.get(int(values[key]), "UNKNOWN")
        except (KeyError, ValueError):
            return "UNKNOWN"

    return {"arm_status": name("arm_status", robot.ARM_STATUS), "motion_status": name("motion_status", robot.MOTION_STATUS)}


def closest_pair(colour_stamps, depth_stamps, max_dt: float, newer_than: float = -np.inf):
    """Index pair (colour, depth) for the newest colour stamp > ``newer_than`` that has a depth stamp
    within ``max_dt`` seconds; None if there is none."""
    for i in sorted(range(len(colour_stamps)), key=lambda i: colour_stamps[i], reverse=True):
        if colour_stamps[i] <= newer_than or not depth_stamps:
            break
        j = min(range(len(depth_stamps)), key=lambda j: abs(depth_stamps[j] - colour_stamps[i]))
        if abs(depth_stamps[j] - colour_stamps[i]) <= max_dt:
            return i, j
    return None


class _SubscriberNode:
    """A private rclpy context + node spun by a daemon thread. Subscriptions only."""

    def __init__(self, name: str):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node

        self._ctx = rclpy.Context()
        self._ctx.init()  # own context: does not clash with a caller that also uses rclpy
        self.node = Node(name, context=self._ctx)
        self._executor = SingleThreadedExecutor(context=self._ctx)
        self._executor.add_node(self.node)
        self._thread = threading.Thread(target=self._spin, name=f"{name}-spin", daemon=True)
        self._thread.start()

    def _spin(self):
        from rclpy.executors import ExternalShutdownException

        try:
            self._executor.spin()
        except ExternalShutdownException:
            pass

    def subscribe(self, msg_type, topic: str, callback):
        from rclpy.qos import qos_profile_sensor_data

        # Best-effort matches both reliable and best-effort publishers, and never back-pressures them.
        return self.node.create_subscription(msg_type, topic, callback, qos_profile_sensor_data)

    def close(self):
        self._executor.shutdown(timeout_sec=1.0)
        self.node.destroy_node()
        self._ctx.try_shutdown()
        self._thread.join(timeout=2.0)


def _wait(get, timeout: float, what: str):
    """Poll ``get()`` until it returns non-None. Callers default to 5 s: the first message after
    construction waits for DDS discovery, measured 0.05-2.3 s on the S100P under load."""
    deadline = time.monotonic() + timeout
    while (value := get()) is None:
        if time.monotonic() > deadline:
            raise TimeoutError(f"no {what} within {timeout:.1f} s")
        time.sleep(0.005)
    return value


class RosCamera:
    """``ddc.interfaces.Camera`` over an Orbbec ROS driver namespace (``/wrist``; later e.g. ``/top``)."""

    def __init__(self, name: str = "wrist", prefix: str = "/wrist", max_dt: float = 0.05, min_depth: float = 0.0, max_depth: float = 3.0):
        from sensor_msgs.msg import CameraInfo, Image

        self.name = name
        self.max_dt, self.min_depth, self.max_depth = max_dt, min_depth, max_depth
        self._lock = threading.Lock()
        self._colour: deque = deque(maxlen=4)
        self._depth: deque = deque(maxlen=4)
        self._info = None
        self._last = -np.inf  # colour stamp of the last frame returned by read()
        self._topics = ((Image, f"{prefix}/color/image_raw", self._push(self._colour)), (Image, f"{prefix}/depth/image_raw", self._push(self._depth)),
                        (CameraInfo, f"{prefix}/color/camera_info", self._on_info))
        self._subs: list = []
        self._ros = _SubscriberNode(f"ddc_{name}_camera_reader")
        self.resume()

    def pause(self) -> None:
        """Drop the subscriptions: 30 fps colour + depth callbacks cost CPU even when nobody reads them.
        read() then times out until resume(); the cached camera_info is kept."""
        for sub in self._subs:
            self._ros.node.destroy_subscription(sub)
        self._subs = []
        with self._lock:  # frames from before the pause are stale
            self._colour.clear()
            self._depth.clear()

    def resume(self) -> None:
        """(Re)subscribe; the first frame after this waits for DDS discovery (read()'s timeout covers it)."""
        if not self._subs:
            self._subs = [self._ros.subscribe(*t) for t in self._topics]

    def _push(self, buf: deque):
        def cb(msg):
            with self._lock:
                buf.append(msg)

        return cb

    def _on_info(self, msg):
        self._info = msg

    def intrinsics(self, timeout: float = 5.0) -> CameraIntrinsics:
        return intrinsics_from_camera_info(_wait(lambda: self._info, timeout, f"{self.name} camera_info"))

    def _take_pair(self):
        with self._lock:
            ij = closest_pair([stamp_s(m.header) for m in self._colour], [stamp_s(m.header) for m in self._depth], self.max_dt, self._last)
            return None if ij is None else (self._colour[ij[0]], self._depth[ij[1]])

    def read(self, timeout: float = 5.0) -> RGBDFrame:
        """Newest colour/depth pair (stamps within ``max_dt``) not returned before; blocks up to ``timeout``."""
        intr = self.intrinsics(timeout)
        c, d = _wait(self._take_pair, timeout, f"{self.name} colour/depth pair within {self.max_dt * 1000:.0f} ms")
        self._last = stamp_s(c.header)
        self.last_pair_dt = stamp_s(d.header) - self._last  # depth minus colour stamp, s
        return RGBDFrame(image_to_rgb(c), depth_image_to_metres(d, self.min_depth, self.max_depth), intr, self._last)

    def close(self):
        self._ros.close()


class RosArmState:
    """Read-only arm state from the arm driver's ``/feedback/joint_states``, ``/feedback/tcp_pose``
    and ``/feedback/arm_status``.

    tcp_pose is the flange pose while the driver's tcp_offset is 0 (as configured now); its empty
    frame_id is taken as base_link.
    """

    def __init__(self, prefix: str = "/feedback"):
        from diagnostic_msgs.msg import DiagnosticArray
        from geometry_msgs.msg import PoseStamped
        from sensor_msgs.msg import JointState

        self._joints = self._pose = self._status = None
        self._ros = _SubscriberNode("ddc_arm_state_reader")
        self._ros.subscribe(JointState, f"{prefix}/joint_states", lambda m: setattr(self, "_joints", m))
        self._ros.subscribe(PoseStamped, f"{prefix}/tcp_pose", lambda m: setattr(self, "_pose", m))
        self._ros.subscribe(DiagnosticArray, f"{prefix}/arm_status", lambda m: setattr(self, "_status", m))

    def status(self) -> dict:
        """Latest arm_status / motion_status (UNKNOWN before the first message). Gripper values are None:
        shortcut: the driver runs with effector_type=none, so there is no /feedback/gripper_status to
        read; parse it here once the teammate enables agx_gripper."""
        st = status_from_diagnostics(self._status) if self._status is not None else {"arm_status": "UNKNOWN", "motion_status": "UNKNOWN"}
        return {**st, "gripper_width": None, "gripper_force": None}

    def joint_angles(self, timeout: float = 5.0) -> np.ndarray:
        return joints_from_msg(_wait(lambda: self._joints, timeout, "joint_states"))

    def flange_pose(self, timeout: float = 5.0) -> np.ndarray:
        """``T_base_flange`` (4x4)."""
        return pose_to_matrix(_wait(lambda: self._pose, timeout, "tcp_pose").pose)

    def close(self):
        self._ros.close()


class ReadOnlyArm:
    """``ddc.interfaces.Arm`` that reads the real arm's state and refuses every motion.

    For the ``ros-readonly`` backend: the teammate's stack owns the arm, so every move/gripper call
    returns False without doing anything, and stop()/resume() only flip the local flag.
    """

    def __init__(self, state):
        self.state = state  # RosArmState, or a stand-in with joint_angles() / flange_pose() / status()
        self.halted = False

    def joint_angles(self) -> np.ndarray:
        return self.state.joint_angles()

    def flange_pose(self) -> np.ndarray:
        return self.state.flange_pose()

    def move_j(self, joints, timeout: float = 10.0) -> bool:
        return False

    def move_p(self, T_base_flange, timeout: float = 10.0) -> bool:
        return False

    def move_l(self, T_base_flange, timeout: float = 10.0) -> bool:
        return False

    def set_gripper(self, width_m: float, force: float = 1.0, timeout: float = 3.0) -> bool:
        return False

    def gripper_width(self) -> float:
        return 0.0

    def status(self) -> dict:
        return self.state.status()

    def stop(self) -> None:
        self.halted = True

    def resume(self) -> None:
        self.halted = False

    def close(self) -> None:
        self.state.close()
