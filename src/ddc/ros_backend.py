"""Read-only ROS 2 adapter: camera frames and arm state from the teammate's L0/L1 nodes.

``RosCamera`` implements ``ddc.interfaces.Camera`` on the Orbbec ROS driver topics (colour rgb8,
depth 16UC1 mm already aligned to colour, colour camera_info). ``RosArmState`` reads the arm driver's
``/feedback/*`` topics. ``RosCamera``, ``RosArmState`` and ``ReadOnlyArm`` only subscribe. ``RosArm`` is
the one class that publishes (``/control/move_j``) and calls the driver's services, and only the
``ros`` backend builds it, after an explicit confirmation (see ``docs/real-arm.md``).

rclpy exists only on the board (``source /root/agx_arm_ws/wrist_camera/env.sh``), so it is imported
lazily; the pure conversion helpers below are importable and tested anywhere.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import signal
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from . import calib, kinematics, robot
from .geometry import pose6_to_matrix
from .interfaces import CameraIntrinsics, RGBDFrame
from .real.arm import ArmError
from .real.camera import depth_to_metres
from .skills import Workspace, env_m

log = logging.getLogger(__name__)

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


def gripper_from_msg(msg):
    """(width m, force N) of the ``gripper`` joint in /feedback/joint_states (driver effector_type
    agx_gripper: position = total opening, effort = force); None without it."""
    if "gripper" not in msg.name:
        return None
    i = list(msg.name).index("gripper")
    return float(msg.position[i]), float(msg.effort[i]) if len(msg.effort) > i else None


def diag_values(msg) -> dict:
    """First status' key/values of a DiagnosticArray (``/feedback/arm_status`` has one status)."""
    return {kv.key: kv.value for kv in msg.status[0].values} if msg.status else {}


def motors_enabled(msg) -> bool:
    """/feedback/motor_status: every joint1..6 status reports ``enabled: true``."""
    on = {s.name for s in msg.status if any(kv.key == "enabled" and kv.value == "true" for kv in s.values)}
    return all(n in on for n in JOINT_NAMES)


def status_from_diagnostics(msg) -> dict:
    """/feedback/arm_status (diagnostic_msgs/DiagnosticArray; S100P 2026-12-05: status[0].values
    holds ``arm_status``, ``motion_status``... as decimal strings) -> ``arm_status`` / ``motion_status`` names."""
    values = diag_values(msg)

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
    """A private rclpy context + node spun by a daemon thread. Subscriptions only, except in ``RosArm``."""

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

    # -- RosArm only: commands --------------------------------------------------------------------
    def publisher(self, msg_type, topic: str):
        return self.node.create_publisher(msg_type, topic, 1)  # the driver subscribes reliable, depth 1

    def call(self, srv_type, name: str, request, timeout: float = 3.0):
        """Blocking service call (the spin thread completes the future); raises TimeoutError."""
        client = self.node.create_client(srv_type, name)
        try:
            if not client.wait_for_service(timeout_sec=timeout):
                raise TimeoutError(f"service {name} not available")
            fut = client.call_async(request)
            deadline = time.monotonic() + timeout
            while not fut.done():
                if time.monotonic() > deadline:
                    raise TimeoutError(f"service {name} did not answer within {timeout:.1f} s")
                time.sleep(0.005)
            return fut.result()
        finally:
            self.node.destroy_client(client)

    def other_publishers(self, topic: str) -> list[str]:
        """Names of the other nodes publishing on ``topic`` (DDS graph, as ``ros2 topic info``)."""
        me = self.node.get_name()
        return [i.node_name for i in self.node.get_publishers_info_by_topic(topic) if i.node_name != me]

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
    """Read-only arm state from the arm driver's ``/feedback/joint_states`` (arm joints and, with
    effector_type agx_gripper, the ``gripper`` width), ``/feedback/tcp_pose``, ``/feedback/arm_status``
    and ``/feedback/motor_status``.

    tcp_pose is the flange pose while the driver's tcp_offset is 0 (as configured now); its empty
    frame_id is taken as base_link.
    """

    def __init__(self, prefix: str = "/feedback"):
        from diagnostic_msgs.msg import DiagnosticArray
        from geometry_msgs.msg import PoseStamped
        from sensor_msgs.msg import JointState

        self._joints = self._pose = self._status = self._motors = None
        self.joints_at = -np.inf  # time.monotonic() of the last joint_states
        self._ros = _SubscriberNode("ddc_arm_state_reader")
        self._ros.subscribe(JointState, f"{prefix}/joint_states", self._on_joints)
        self._ros.subscribe(PoseStamped, f"{prefix}/tcp_pose", lambda m: setattr(self, "_pose", m))
        self._ros.subscribe(DiagnosticArray, f"{prefix}/arm_status", lambda m: setattr(self, "_status", m))
        self._ros.subscribe(DiagnosticArray, f"{prefix}/motor_status", lambda m: setattr(self, "_motors", m))

    def _on_joints(self, msg):
        self._joints, self.joints_at = msg, time.monotonic()

    def status(self) -> dict:
        """Latest arm_status / motion_status (UNKNOWN before the first message) and gripper width / force
        (None without a ``gripper`` joint)."""
        st = status_from_diagnostics(self._status) if self._status is not None else {"arm_status": "UNKNOWN", "motion_status": "UNKNOWN"}
        grip = gripper_from_msg(self._joints) if self._joints is not None else None
        return {**st, "gripper_width": grip and grip[0], "gripper_force": grip and grip[1]}

    def values(self) -> dict:
        """Raw /feedback/arm_status values (``ctrl_mode``, ``teach_status``... as strings); {} before the first."""
        return diag_values(self._status) if self._status is not None else {}

    def motors_enabled(self) -> bool:
        return self._motors is not None and motors_enabled(self._motors)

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

    def fk(self, joints) -> np.ndarray:
        return fk(joints)  # the planner's reach checks (grasp_options) need it, read-only too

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


# -- RosArm: the real arm through the agx_arm_ros driver --------------------------------------------

BOX_PATH = Path("calib/ros_box.json")  # {"min": [x, y, z], "max": [x, y, z]} m, base frame
ZONE_PATH = Path("calib/zone.json")  # copy of the owner's palm-follow zone (S100P /root/su-palm/zone.json)
TABLE_Z = -0.008  # table height in the base frame (teammate's grasp_anything, 2026-12-05): recover's floor until measured
# First-run box for every checked point (fingertips, flange, wrist camera), in front of the base: the widened
# standard the board ran on since 12-06 (owner 12-06: hard limits at the widened standard, "这个范围可以调大一些"). Its floor is the fingertips': the table less 3 mm (table height and calibration error; the planner
# keeps them above it: grasp_heights >= 0.005, Workspace.min_z TCP 0.01 = tips -0.01). Once the table is measured
# (robot.TABLE_PLANE) the fingertips' floor is robot.dig_floor instead: 5 mm under it, where the planner aims 0.5 mm
# over it (owner 12-06 「去改吧」: skim the table, a light touch allowed, never digging in). Until 12-06 the floor was
# table + 2 cm (0.012) for every point, which refused the grip of every low object (1.8 cm tall: tips at ~0.005).
# Top 0.55: after a power cycle the arm rested with the wrist camera at z 0.457 (12-06), above the old 0.40.
DEFAULT_BOX = (np.array([0.05, -0.45, -0.005]), np.array([0.58, 0.45, 0.55]))
BODY_MARGIN = 0.023  # m flange and wrist camera stay above the box floor (table + 2 cm with the default box)
MAX_RADIUS = env_m("DDC_MAX_RADIUS", 0.58, Workspace().r_max)  # m from the base axis, every checked point; never inside the reach
FINGER_PAD = 0.01  # m: a fingertip's outer face beyond half the opening
MARK = "ddc_ros_arm"  # header.frame_id of our /control/move_j messages: anything else is someone else's command
# Other nodes publishing here are driving the arm: palm following, grasp_anything, a teleop...
CONTROL_TOPICS = ("/control/move_j", "/control/move_js", "/control/move_p", "/control/move_l", "/control/move_c",
                  "/control/move_cpv", "/control/move_mit")
# Units / processes that drive the arm without going through us (palm following: palm.sh starts follow.py as
# ddc-su-follow; plan_palm: ddc-palm-follow; grasp_anything: rrt_grasp.py).
OWNER_UNITS = ("ddc-su-follow", "ddc-palm-follow")
OWNER_PROCESSES = ("rrt_grasp.py", "follow.py", "palm.sh")


def _dig(p) -> float:
    """recover's floor for a point at ``p``: ``robot.dig_floor`` once the table is measured, else ``TABLE_Z``."""
    return TABLE_Z if (z := robot.dig_floor(p[:2])) is None else z


def load_box(path: Path = BOX_PATH) -> tuple[np.ndarray, np.ndarray]:
    if not Path(path).exists():
        return DEFAULT_BOX
    c = json.loads(Path(path).read_text())
    return np.array(c["min"], float), np.array(c["max"], float)


class Zone:
    """The safety zone the owner drew for palm following by dragging the flange (su-palm ``zone.json``,
    2026-12-05): per ``sector_deg`` of azimuth around the base an outer radius (None = open) and a z range,
    sectors nobody dragged through (None) forbidden, nothing closer than ``r_min`` to the base axis. Same
    reading as su-palm ``zone.py``; like follow.py it limits the flange and the wrist camera."""

    def __init__(self, d: dict):
        self.sec, self.sectors, self.r_min = float(d["sector_deg"]), d["sectors"], float(d["r_min"])

    @classmethod
    def load(cls, path) -> Zone | None:
        return cls(json.loads(Path(path).read_text())) if path is not None and Path(path).exists() else None

    def why_not(self, p) -> str | None:
        x, y, z = map(float, p)
        r = math.hypot(x, y)
        k = int((math.degrees(math.atan2(y, x)) + 180.0) // self.sec) % len(self.sectors)
        s = self.sectors[k]
        if s is None:
            return f"sector {k * self.sec - 180:.0f} deg was never dragged through"
        if r < self.r_min:
            return f"r {r:.3f} < {self.r_min}"
        if s["rmax"] is not None and r > s["rmax"]:
            return f"r {r:.3f} > {s['rmax']} (sector {s['az0']:.0f})"
        if not s["zmin"] <= z <= s["zmax"]:
            return f"z {z:.3f} outside {s['zmin']}..{s['zmax']} (sector {s['az0']:.0f})"
        return None

    def excess(self, p) -> float:
        """How far (m) ``p`` is outside the zone, 0 inside: to the nearest dragged sector (arc), its radii and z."""
        x, y, z = map(float, p)
        r, a = math.hypot(x, y), math.degrees(math.atan2(y, x)) + 180.0
        best = math.inf
        for k, s in enumerate(self.sectors):
            if s is not None:
                gap = max(0.0, abs((a - (k + 0.5) * self.sec + 180.0) % 360.0 - 180.0) - self.sec / 2)
                out = r * math.radians(gap) + max(0.0, z - s["zmax"], s["zmin"] - z)
                best = min(best, out + (max(0.0, r - s["rmax"]) if s["rmax"] is not None else 0.0))
        return best + max(0.0, self.r_min - r)


def fk(joints) -> np.ndarray:
    """``T_base_flange`` from the PiPER-X modified-DH model (pyAgxArm's, what the firmware uses)."""
    from pyAgxArm.utiles.mdh_kinematics import fk_from_mdh, get_mdh

    return pose6_to_matrix(fk_from_mdh(list(get_mdh("piper_x")), [float(v) for v in joints]))


def quintic(s: np.ndarray) -> np.ndarray:
    """0..1 -> 0..1 with zero speed and acceleration at both ends; peak slope 1.875."""
    return s ** 3 * (10 - 15 * s + 6 * s ** 2)


def process_owners(run=subprocess.run) -> list[str]:
    """Who else drives the arm, from systemd and the process table (``ros2 topic info`` misses a node
    that has not been discovered yet)."""
    busy = [f"{u} is active" for u in OWNER_UNITS
            if run(["systemctl", "is-active", "--quiet", u], check=False).returncode == 0]
    busy += [f"{p} is running" for p in OWNER_PROCESSES
             if run(["pgrep", "-f", f"[ /]{re.escape(p)}( |$)"], check=False, capture_output=True).returncode == 0]
    return busy


class RosArm(ReadOnlyArm):
    """``ddc.interfaces.Arm`` that moves the real arm through the agx_arm_ros driver.

    Motion goes to the driver's own ``/control/move_j`` (not MoveIt's ``ExecuteTrajectory``): it needs
    neither move_group nor the ros2_control ``arm_controller`` (which must stay inactive, or it streams
    /control/joint_states over ours), and it is what palm following and the gripper already use.
    The driver has no per-move speed (``speed_percent`` is a launch parameter, 0 now), so ``move_j``
    streams a quintic joint path at most ``RATE`` Hz whose fastest joint peaks at ``speed_scale`` x
    ``JOINT_SPEED_MAX``; every streamed point is checked against the safety region first (``_why_outside``).

    Construction only checks nobody else drives the arm (``ArmBusy``) and touches no service. Nothing moves
    until ``take_over()`` (also what ``resume()`` does, i.e. the console's 恢复): it enables the drives, opens
    the driver's control gate and sends the measured joints so the arm is under CAN control (ctrl_mode 1)
    without jumping. ``stop()`` calls ``/emergency_stop`` (this driver holds the current position) and
    needs a new take-over; ``close()`` closes the gate again.
    """

    RATE = 50.0  # Hz, as palm following
    JOINT_SPEED_MAX = 3.0  # rad/s, PiPER joint limit order of magnitude (pyAgxArm demos: 3.14-3.5)
    MAX_SPEED_SCALE = 0.3
    joint_tolerance = 0.02  # rad at arrival (teammate's trajectories ended 0.3-0.45 deg off)
    track_limit = 0.12  # rad between commanded and measured joints while streaming: blocked or collided
    gripper_tolerance = 0.004  # m
    stale = 0.5  # s without joint_states, or since someone else's command -> refuse
    LINE_STEP_M, LINE_STEP_RAD = 0.03, 0.1  # move_l segment (a 10 cm line in one IK step was SEED_TOO_FAR, 12-06)
    # rad from the previous joints to a full move_l segment's IK solution, scaled down for a shorter one (a full
    # segment needed <= 0.2 rad at ready / low / reach-edge poses, sim 12-06; a branch flip is > 1 rad)
    SEED_LIMIT = 0.3

    def __init__(self, state, ros=None, box=None, zone=ZONE_PATH, camera=None, speed_scale: float = 0.25,
                 grip_force=(0.5, 1.5), owners=process_owners, listen: float = 2.5):
        """``box``: (min, max) m, default ``calib/ros_box.json`` or ``DEFAULT_BOX``. ``zone``: a ``Zone`` or
        the path of the owner's zone.json (missing file / None: no zone). ``camera``: wrist camera origin
        in the flange frame (default ``T_flange_wrist`` from calib/handeye.json)."""
        if not 0 < speed_scale <= self.MAX_SPEED_SCALE:
            raise ValueError(f"speed_scale must be in (0, {self.MAX_SPEED_SCALE}], got {speed_scale}")
        from sensor_msgs.msg import JointState
        from std_srvs.srv import Empty, SetBool

        super().__init__(state)
        self._JointState, self._Empty, self._SetBool = JointState, Empty, SetBool
        self.box = load_box() if box is None else box
        self.zone = zone if zone is None or isinstance(zone, Zone) else Zone.load(zone)
        self.camera = np.asarray(calib.load()["T_flange_wrist"][:3, 3] if camera is None else camera, float)
        self.max_speed = speed_scale * self.JOINT_SPEED_MAX
        self.grip_force = grip_force
        self._refused: str | None = None
        self.detail = ""  # why the last command was refused, for logs
        self._taken = self._gate = False
        self._child: subprocess.Popen | None = None  # lend(): the program the arm is lent to
        self._lock = threading.Lock()  # stop() vs a streaming publish
        self._ctrl_at = -np.inf  # last /control/joint_states (arm_controller) or foreign /control/move_j
        self._ros = ros or _SubscriberNode("ddc_ros_arm")
        try:
            self._ros.subscribe(JointState, "/control/joint_states", self._on_foreign)
            self._ros.subscribe(JointState, "/control/move_j", lambda m: m.header.frame_id != MARK and self._on_foreign(m))
            time.sleep(listen)  # DDS discovery (0.05-2.3 s measured on the S100P), then a running controller shows
            if busy := owners() + self._graph_owners():
                raise ArmBusy("arm in use: " + "; ".join(busy))
            self._pub = self._ros.publisher(JointState, "/control/move_j")
        except Exception:
            self._ros.close()
            raise

    def _on_foreign(self, msg):
        self._ctrl_at = time.monotonic()

    def _service(self, srv_type, name: str, request, timeout: float = 3.0):
        res = self._ros.call(srv_type, name, request, timeout)
        if hasattr(res, "success") and not res.success:
            raise ArmError(f"{name}: {res.message}", f"驱动拒绝了 {name}：{res.message}（控制闸门或使能被拒）")
        return res

    def _graph_owners(self) -> list[str]:
        busy = [f"{n} publishes {t}" for t in CONTROL_TOPICS for n in self._ros.other_publishers(t)]
        if time.monotonic() - self._ctrl_at < self.stale:
            busy.append("someone else's command on /control/joint_states or /control/move_j (arm_controller, a teleop...)")
        return busy

    def _release_arm_controller(self, why: str) -> bool:
        """Deactivate ros2_control's ``arm_controller`` if it is active (a lent program killed mid-run could not release
        it: 12-07 02:56 its context was gone, the controller kept streaming /control/joint_states and every take-over
        was ARM_BUSY). Same as ``ros2 service call /controller_manager/switch_controller ... strictness: 1``.
        True when it was active and is now deactivated; any failure is logged, never raised."""
        try:
            from controller_manager_msgs.srv import ListControllers, SwitchController

            res = self._ros.call(ListControllers, "/controller_manager/list_controllers", ListControllers.Request(), 2.0)
            if not any(c.name == "arm_controller" and c.state == "active" for c in res.controller):
                return False
            log.warning("%s: arm_controller still active, deactivating it", why)
            res = self._ros.call(SwitchController, "/controller_manager/switch_controller",
                                 SwitchController.Request(deactivate_controllers=["arm_controller"], strictness=1), 3.0)
            if not res.ok:
                log.warning("%s: switch_controller refused to deactivate arm_controller", why)
            return bool(res.ok)
        except Exception as e:  # noqa: BLE001 - no controller_manager (or its msgs): nothing to release
            log.warning("%s: could not check arm_controller: %r", why, e)
            return False

    def take_over(self, timeout: float = 3.0) -> None:
        """Explicit step, someone at the e-stop: refuse while someone else drives or drags the arm or it
        reports a fault; enable the drives (always: the driver drops commands while its own enable flag is
        false), open the control gate, send the measured joints 5 times (su-palm hold.py: leaving teach mode
        otherwise jumps to the last CAN target) and wait for ctrl_mode 1. Raises ``ArmError`` with the reason."""
        if self._child is not None:
            raise ArmBusy("arm lent to another program (lend)", "机械臂借给队友的脚本在用，等它结束后再点恢复")
        if busy := self._graph_owners():
            raise ArmBusy("arm in use: " + "; ".join(busy), "机械臂正被别的程序控制：" + "; ".join(busy))
        if time.monotonic() - self.state.joints_at > self.stale:
            raise ArmError("no /feedback/joint_states", "收不到机械臂反馈（/feedback/joint_states），检查驱动和 CAN 线")
        if (st := self.state.status()["arm_status"]) != "NORMAL":
            raise ArmError(f"arm_status {st}", f"机械臂报故障（arm_status={st}），先排除故障再点恢复")
        if (v := self.state.values()).get("teach_status") == "1":
            raise ArmError("someone is dragging the arm (teach_status 1): finish teaching first",
                           "有人正在拖动机械臂（teach_status=1），松手并退出示教后再点恢复")
        self._service(self._SetBool, "/enable_agx_arm", self._SetBool.Request(data=True), timeout=8.0)
        self._service(self._SetBool, "/control_enable", self._SetBool.Request(data=True))
        self._gate = True
        was_halted, self.halted = self.halted, False
        q = self.joint_angles()
        for _ in range(5):
            self._send(q)
            time.sleep(0.1)
        deadline = time.monotonic() + timeout
        while (v := self.state.values()).get("ctrl_mode") != "1":
            if time.monotonic() > deadline:
                self.halted = was_halted
                raise ArmError(f"ctrl_mode stays {v.get('ctrl_mode')} (teach_status {v.get('teach_status')}) after the hold",
                               "机械臂在示教模式（ctrl_mode=2），请在臂上按示教键退出后再点恢复" if v.get("ctrl_mode") == "2"
                               else f"机械臂没进入 CAN 控制（ctrl_mode={v.get('ctrl_mode')}），检查臂上模式后再点恢复")
            time.sleep(0.02)
        self._taken, self._refused, self.detail = True, None, ""

    # -- state -----------------------------------------------------------------------------------
    def flange_pose(self) -> np.ndarray:
        return fk(self.joint_angles())  # same model as the IK and the safety check

    def gripper_width(self) -> float:
        w = self.state.status()["gripper_width"]
        if w is None:
            raise ArmError("no gripper width in /feedback/joint_states (driver effector_type?)")
        return w

    def status(self) -> dict:
        st = self.state.status()
        if self.halted:
            st["arm_status"] = "EMERGENCY_STOP"
        elif st["arm_status"] == "NORMAL":  # why our next command would be refused (NOT_TAKEN_OVER whatever ctrl_mode
            why = self._not_ready()          # someone else's script left, NOT_CAN_CONTROL...), else our last refusal
            st["arm_status"] = why[0] if why else self._refused or "NORMAL"
        return st

    def _refuse(self, reason: str, detail: str = "") -> bool:
        log.warning("refused %s: %s", reason, detail)
        self._refused, self.detail = reason, detail
        return False

    def _not_ready(self) -> tuple[str, str] | None:
        """(reason, detail) why no command may go out now, else None."""
        if self.halted:
            return "EMERGENCY_STOP", "stopped: resume() (take_over) first"
        if self._child is not None:
            return "ARM_LENT", "another program drives the arm (lend)"
        if not self._taken:
            return "NOT_TAKEN_OVER", "take_over() (console: 恢复) first"
        return self._abort(None)

    def _abort(self, commanded) -> tuple[str, str] | None:
        """(reason, detail) to stop now, else None; ``commanded``: joints last sent (None: not moving)."""
        if self.halted:
            return "EMERGENCY_STOP", "stopped while moving"
        if busy := self._graph_owners():
            return "ARM_BUSY", "; ".join(busy)
        if time.monotonic() - self.state.joints_at > self.stale:
            return "NO_FEEDBACK", f"no /feedback/joint_states for {self.stale} s"
        if (st := self.state.status()["arm_status"]) != "NORMAL":
            return st, f"arm_status {st}"
        if (v := self.state.values()).get("ctrl_mode") != "1":  # 2 = teach: our last command becomes its jump target
            return "NOT_CAN_CONTROL", f"ctrl_mode {v.get('ctrl_mode')} (teach_status {v.get('teach_status')}): take_over() again"
        if not self.state.motors_enabled():
            return "NOT_ENABLED", "a joint motor is not enabled (/feedback/motor_status)"
        if commanded is not None and (err := np.max(np.abs(self.joint_angles() - commanded))) > self.track_limit:
            return "TRACKING_ERROR", f"measured joints {err:.2f} rad off the command (blocked?)"
        return None

    def _opening(self, target: float = 0.0) -> float:
        w = self.state.status()["gripper_width"]
        return max(robot.GRIPPER_MAX_WIDTH if w is None else w, target)

    def _points(self, joints, opening: float) -> dict:
        T = fk(joints)
        R, o = T[:3, :3], T[:3, 3]
        half = opening / 2 + FINGER_PAD
        return {"fingertip +x": o + R @ [half, 0.0, robot.FINGERTIP_Z], "fingertip -x": o + R @ [-half, 0.0, robot.FINGERTIP_Z],
                "flange": o, "camera": o + R @ self.camera}

    def _why_outside(self, joints, opening: float) -> str | None:
        """Both fingertips (half the opening + pad, at the actual wrist yaw/tilt), the flange origin and the
        wrist camera must be inside the box (flange and camera ``BODY_MARGIN`` above its floor) and within
        MAX_RADIUS; flange and camera also inside the zone."""
        pts = self._points(joints, opening)
        hi = self.box[1]
        for name, p in pts.items():
            if np.any(p < (low := self._floor(name, p))) or np.any(p > hi):
                return f"{name} {np.round(p, 3).tolist()} outside the box {np.round(low, 3).tolist()}..{hi.tolist()}"
            if math.hypot(p[0], p[1]) > MAX_RADIUS:
                return f"{name} {math.hypot(p[0], p[1]):.3f} m from the base axis > {MAX_RADIUS}"
        for name in ("flange", "camera") if self.zone else ():
            if why := self.zone.why_not(pts[name]):
                return f"{name} outside the owner's zone: {why}"
        return None

    def _floor(self, name: str, p) -> np.ndarray:
        """The box's min corner for a checked point at ``p``: fingertips down to the box floor (``robot.dig_floor``
        under them once the table is measured), the rest ``BODY_MARGIN`` above."""
        if not name.startswith("fingertip"):
            return self.box[0] + [0.0, 0.0, BODY_MARGIN]
        return self.box[0] if (z := robot.dig_floor(p[:2])) is None else np.array([*self.box[0][:2], z])

    def _violation(self, joints, opening: float) -> np.ndarray:
        """How far (m) each of ``_why_outside``'s points is outside the safety region, per term: box x, y, z,
        radius, and the zone for flange and camera; all 0 inside."""
        hi = self.box[1]
        pts = self._points(joints, opening)
        v = [t for n, p in pts.items() for t in (*(np.maximum(self._floor(n, p) - p, 0) + np.maximum(p - hi, 0)), max(0.0, math.hypot(p[0], p[1]) - MAX_RADIUS))]
        return np.array(v + ([self.zone.excess(pts[n]) for n in ("flange", "camera")] if self.zone else []))

    def _send(self, joints) -> bool:
        msg = self._JointState(name=list(JOINT_NAMES), position=[float(v) for v in joints])
        msg.header.frame_id = MARK
        with self._lock:
            if self.halted:
                return False
            self._pub.publish(msg)
            return True

    def _hold(self) -> None:
        self._send(self.joint_angles())

    # -- motion ----------------------------------------------------------------------------------
    def recover(self, joints, timeout: float = 10.0) -> bool:
        """From a pose outside the safety region (which ``move_j`` refuses) back in towards READY or park (only
        those: ``Skills.recover``, which then goes on with ``go_pose``): ``move_j`` along the joint line to them,
        only as far as its first point inside. Every streamed point: no term of ``_violation`` grows (a point
        inside stays inside), their total shrinks, and no checked point is below the table. Refused when already
        inside (``go_pose`` was refused for its own path, e.g. the rise to transit height: no shortcut round it)."""
        q0, opening, target = self.joint_angles(), self._opening(), np.asarray(joints, float)
        if self._why_outside(q0, opening) is None:
            return self._refuse("OUTSIDE_SAFETY_BOX", "recover() is only for an arm outside the safety region")
        for s in np.linspace(0.0, 1.0, 201)[1:]:
            if self._why_outside(q := q0 + s * (target - q0), opening) is None:
                return self.move_j(q, timeout, _recover=True)
        return self._refuse("OUTSIDE_SAFETY_BOX", "recovering: the way to the target never gets back inside")

    def move_j(self, joints, timeout: float = 10.0, _recover: bool = False) -> bool:
        """Stream a low-speed joint path to ``joints``; True once within ``joint_tolerance``. ``timeout``
        counts after the path is sent (the path itself takes as long as the speed limit needs)."""
        target, lim = np.asarray(joints, float), robot.JOINT_LIMITS
        if (target.shape != (6,) or not np.all(np.isfinite(target))
                or np.any(target < lim[:, 0] - 1e-6) or np.any(target > lim[:, 1] + 1e-6)):
            return self._refuse("TARGET_POS_EXCEEDS_LIMIT", f"joints {np.round(target, 3).tolist()}")
        if why := self._not_ready():
            return self._refuse(*why)
        q0, opening = self.joint_angles(), self._opening()
        n = max(1, math.ceil(1.875 * np.max(np.abs(target - q0)) / self.max_speed * self.RATE))
        path = [q0 + s * (target - q0) for s in quintic(np.arange(1, n + 1) / n)]
        prev = self._violation(q0, opening) if _recover else None
        for q in path:
            why = self._why_outside(q, opening)
            if prev is not None:  # recovering (recover(): the path ends at its first point inside)
                v = self._violation(q, opening)
                if (low := next((p for p in self._points(q, opening).values() if p[2] < _dig(p)), None)) is not None:
                    why = f"recovering: a checked point at z {low[2]:.3f} below the table"
                elif np.any(v > prev + 1e-9 * (prev > 0)):  # a hair of float noise only on terms already outside
                    why = f"recovering: a point gets further out ({why})"
                elif why and v.sum() >= prev.sum():
                    why = f"recovering: {v.sum():.4f} m outside, not less than {prev.sum():.4f} m ({why})"
                else:
                    why = None
                prev = v
            if why:
                return self._refuse("OUTSIDE_SAFETY_BOX", why)
        self._refused, self.detail = None, ""
        for q in path:
            if (why := self._abort(q)) or not self._send(q):
                self._hold()
                return self._refuse(*(why or ("EMERGENCY_STOP", "stopped while moving")))
            time.sleep(1.0 / self.RATE)  # a late tick only slows the path: never several points back-to-back
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if why := self._abort(target):
                self._hold()
                return self._refuse(*why)
            if np.max(np.abs(self.joint_angles() - target)) < self.joint_tolerance:
                return True
            time.sleep(0.02)
        return self._refuse("TIMEOUT", f"not within {self.joint_tolerance} rad of the target after {timeout} s")

    def move_p(self, T_base_flange: np.ndarray, timeout: float = 10.0) -> bool:
        q0 = self.joint_angles()
        q = kinematics.solve_ik(fk, T_base_flange, q0)
        if q is None:
            return self._refuse("NO_SOLUTION", "no IK solution")
        if np.linalg.norm(q - q0) > 1.5:
            return self._refuse("IK_TOO_FAR", f"nearest IK solution {np.linalg.norm(q - q0):.2f} rad from the current joints")
        return self.move_j(q, timeout)

    def move_l(self, T_base_flange: np.ndarray, timeout: float = 10.0) -> bool:
        """Straight line in segments of at most ``LINE_STEP_M`` / ``LINE_STEP_RAD`` (position linear, rotation
        slerped), each a ``move_j`` (safety region checked as always) to the IK solution seeded by the previous
        segment's joints, refused if that is more than ``SEED_LIMIT`` from them (no branch jump). All segments are
        solved before anything moves; one failing on the way stops there, the segment named in ``detail``."""
        T1, q = np.asarray(T_base_flange, float), self.joint_angles()
        T0 = fk(q)
        turn = Rotation.from_matrix(T0[:3, :3].T @ T1[:3, :3]).magnitude()
        steps = max(np.linalg.norm(T1[:3, 3] - T0[:3, 3]) / self.LINE_STEP_M, turn / self.LINE_STEP_RAD)
        n = max(1, math.ceil(steps))
        limit = max(0.05, self.SEED_LIMIT * steps / n)  # floor: dls stops within its tolerance, not on the spot
        rot = Slerp([0.0, 1.0], Rotation.from_matrix([T0[:3, :3], T1[:3, :3]]))
        path = []
        for i in range(1, n + 1):
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = rot(i / n).as_matrix(), T0[:3, 3] + i / n * (T1[:3, 3] - T0[:3, 3])
            qi = kinematics.dls(fk, T, q)
            if qi is None:
                return self._refuse("NO_SOLUTION", f"no IK solution for segment {i}/{n}")
            if np.linalg.norm(qi - q) > limit:
                return self._refuse("SEED_TOO_FAR", f"segment {i}/{n}: IK solution {np.linalg.norm(qi - q):.2f} rad from the previous joints > {limit:.2f}")
            path.append(q := qi)
        for i, qi in enumerate(path, 1):
            if not self.move_j(qi, timeout):
                self.detail = f"segment {i}/{n}: {self.detail}"
                return False
        return True

    def set_gripper(self, width_m: float, force: float = 1.0, timeout: float = 3.0) -> bool:
        """True once the fingers stop: at the target, or (closing) stalled on an object; the width they
        stopped at is ``gripper_width()``. Force is clamped to ``grip_force``; opening uses at least
        1 N so a pinched object lets go (teammate's finding)."""
        if not (math.isfinite(width_m) and math.isfinite(force)):
            return self._refuse("TARGET_POS_EXCEEDS_LIMIT", f"gripper width {width_m}, force {force}")
        if why := self._not_ready():
            return self._refuse(*why)
        target = float(np.clip(width_m, 0.0, robot.GRIPPER_MAX_WIDTH))
        if why := self._why_outside(self.joint_angles(), self._opening(target)):
            return self._refuse("OUTSIDE_SAFETY_BOX", why)
        start = self.gripper_width()
        closing = target < start
        f = float(np.clip(force if closing else max(force, 1.0), *self.grip_force))
        msg = self._JointState(name=["gripper"], position=[target], effort=[f])  # arm joints absent: the arm is not commanded
        msg.header.frame_id = MARK
        self._refused, self.detail = None, ""
        t0 = time.monotonic()
        last, still_since = start, None
        while time.monotonic() - t0 < timeout:
            with self._lock:
                if self.halted:
                    return self._refuse("EMERGENCY_STOP", "stopped while gripping")
                self._pub.publish(msg)
            time.sleep(0.04)
            w = self.gripper_width()
            if abs(w - target) < self.gripper_tolerance:
                return True
            if closing and abs(w - start) > 0.003 and abs(w - last) < 8e-4:  # moved, now not moving: on the object
                still_since = still_since or time.monotonic()
                if time.monotonic() - still_since > 0.22:
                    return True
            else:
                still_since = None
            last = w
        return self._refuse("TIMEOUT", f"gripper at {w:.4f} m, target {target:.4f} m after {timeout} s")

    def lend(self, cmd: list[str], timeout: float, on_line=None, settle: float = 1.0, retake: float = 5.0) -> int | None:
        """Lend the arm to another program that drives it itself (the teammate's task.sh): send nothing while
        ``cmd`` runs (its output lines to ``on_line``), then wait ``settle`` s and ``take_over()`` again (retried
        for ``retake`` s while its controller is still seen). Returns its exit code; None when it ran past
        ``timeout`` and was killed. ``stop()`` kills it too (and then nothing is taken over: resume() is the
        person's). A failed take-over after it leaves the arm NOT_TAKEN_OVER, why in ``detail``."""
        with self._lock:
            if self.halted:
                raise ArmError("stopped: resume() (take_over) first")
            self._taken = False
            self._child = child = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                                   errors="replace", start_new_session=True)
        late = threading.Event()
        timer = threading.Timer(timeout, lambda: (late.set(), _kill(child)))
        timer.daemon = True
        timer.start()
        try:
            for line in child.stdout:
                if on_line:
                    on_line(line.rstrip("\n"))
            code = child.wait()
        finally:
            timer.cancel()
            if child.poll() is not None:  # it is gone (normal, timeout, e-stop kill): it must not leave arm_controller active
                self._release_arm_controller("lend")
            with self._lock:
                self._child = None
        if self.halted:
            return None if late.is_set() else code
        time.sleep(settle)  # its controller's last /control/joint_states must age past ``stale``
        deadline = time.monotonic() + retake
        while True:
            try:
                self.take_over()
                break
            except ArmBusy as e:
                if time.monotonic() <= deadline:
                    time.sleep(0.5)
                    continue
                self.detail = f"take-over after lend: {e}"
            except ArmError as e:
                self.detail = f"take-over after lend: {e}"
            log.warning(self.detail)  # status() says NOT_TAKEN_OVER: the console's 恢复
            break
        return None if late.is_set() else code

    def stop(self) -> None:
        """Halt (any thread): no further point is streamed, the driver holds the current position
        (its /emergency_stop), and moves are refused until resume() takes over again. A program the arm
        is lent to (``lend``) is killed too."""
        with self._lock:
            self.halted, self._taken = True, False
            if self._child is not None:
                _kill(self._child)
        try:
            self._ros.call(self._Empty, "/emergency_stop", self._Empty.Request(), 1.0)
        except Exception:  # the service did not answer: hold with our own command
            msg = self._JointState(name=list(JOINT_NAMES), position=[float(v) for v in self.joint_angles()])
            msg.header.frame_id = MARK
            self._pub.publish(msg)

    def resume(self) -> None:
        """Leave stop() = ``take_over()`` (raises ``ArmError`` if it cannot)."""
        self.take_over()

    def close(self) -> None:
        try:
            if self._gate:
                self._ros.call(self._SetBool, "/control_enable", self._SetBool.Request(data=False), 2.0)
        finally:
            self._ros.close()
            self.state.close()


class ArmBusy(ArmError):
    pass


def _kill(child: subprocess.Popen, grace: float = 3.0) -> None:
    """SIGINT to its process group (its ``finally`` releases arm_controller and closes the gate, or our take-over
    would see the controller forever), SIGKILL after ``grace`` s; returns at once."""
    def go():
        for sig in (signal.SIGINT, signal.SIGKILL):
            try:
                os.killpg(child.pid, sig)
            except ProcessLookupError:
                return
            try:
                child.wait(grace)
                return
            except subprocess.TimeoutExpired:
                pass
    threading.Thread(target=go, name="lend-kill", daemon=True).start()
