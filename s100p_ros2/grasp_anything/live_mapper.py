"""Asynchronous real-time 3D occupancy voxel mapper for MoveIt obstacle avoidance on RDK S100P.

Runs continuously as a standalone ROS 2 daemon (`ddc-live-mapper.service`), decoupled from planning:
  - Subscribes to `/wrist/depth/image_raw`, `/wrist/color/camera_info`, `/feedback/joint_states`
  - Interpolates robot joint state to the exact depth frame timestamp (skips high-speed motion blur)
  - Excludes robot arm links, flange, gripper (+ optional finger extension), and 30-deg wrist camera
  - Fuses depth frames into a persistent 3 cm log-odds 3D occupancy voxel grid:
      * Fast confirmation of newly observed obstacles (1-2 frames)
      * Fast in-FOV free-space clearing (~0.6 s) when objects move or drawers open/close
      * Slow out-of-FOV persistence (~45 s) so obstacles outside current wrist view stay remembered!
  - Continuously publishes PlanningScene diffs directly to `/planning_scene` (non-blocking) for MoveIt,
    plus `/live_mapper/cloud` (PointCloud2) and `/live_mapper/status` (JSON heartbeat).
  - Accepts temporary target exclusion bubbles / attach_gripper overrides on `/live_mapper/control`.
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import rclpy
from cv_bridge import CvBridge
from moveit_msgs.msg import PlanningScene
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, JointState, PointCloud2
from std_msgs.msg import String

sys.path.insert(0, "/root/agx_arm_ws/grasp_anything")
sys.path.insert(0, "/root/agx_arm_ws/drawer_pull")

from cloud_scene import (
    FINGER_EXT_M,
    build_planning_scene,
    estimate_table_z,
    make_pointcloud2,
)
from fast_kdl import FastKDL

HANDEYE_PATH = Path("/root/ddc2026/calib/handeye.json")
JOINTS = [f"joint{i}" for i in range(1, 7)]
BASE_FRAME = "world"
FINGERTIP_Z = 0.1425 + FINGER_EXT_M


def _load_handeye() -> np.ndarray:
    data = json.loads(HANDEYE_PATH.read_text())
    return np.asarray(data["T_flange_wrist"], dtype=float)


def _in_self_envelope_flange(pts_f: np.ndarray) -> np.ndarray:
    r_xy = np.hypot(pts_f[:, 0], pts_f[:, 1])
    in_gripper = (pts_f[:, 2] >= -0.05) & (pts_f[:, 2] <= FINGERTIP_Z + 0.035) & (r_xy <= 0.105)
    in_cam = (
        (np.abs(pts_f[:, 0]) <= 0.038)
        & (pts_f[:, 1] >= -0.118) & (pts_f[:, 1] <= -0.025)
        & (pts_f[:, 2] >= 0.040) & (pts_f[:, 2] <= 0.125)
    )
    return in_gripper | in_cam


class LiveOccupancyMapper(Node):
    def __init__(self, voxel_size: float = 0.035, map_hz: float = 4.0):
        super().__init__("ddc_live_mapper")
        self.vs = float(voxel_size)
        self.br = CvBridge()
        self.kdl = FastKDL()
        self.T_fw = _load_handeye()

        # Fixed workspace 3D grid bounds (meters)
        self.x_min, self.x_max = 0.06, 0.69
        self.y_min, self.y_max = -0.45, 0.45
        self.z_min, self.z_max = -0.03, 0.48
        self.nx = int(math.ceil((self.x_max - self.x_min) / self.vs))
        self.ny = int(math.ceil((self.y_max - self.y_min) / self.vs))
        self.nz = int(math.ceil((self.z_max - self.z_min) / self.vs))

        # Precompute voxel center coordinates (nx, ny, nz, 3) for fast in-FOV projection & clearing
        xs = self.x_min + (np.arange(self.nx, dtype=np.float32) + 0.5) * self.vs
        ys = self.y_min + (np.arange(self.ny, dtype=np.float32) + 0.5) * self.vs
        zs = self.z_min + (np.arange(self.nz, dtype=np.float32) + 0.5) * self.vs
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        self.grid_centers = np.stack([gx, gy, gz], axis=-1)  # (nx, ny, nz, 3)

        # Log-odds occupancy grid: L >= 1.0 is occupied; range [-1.5, +4.0]
        self.log_odds = np.zeros((self.nx, self.ny, self.nz), dtype=np.float32)
        self.table_z = -0.002
        self._table_init = False

        # Sensor buffers
        self.q_hist: deque[tuple[float, np.ndarray]] = deque(maxlen=60)
        self.cam_info: np.ndarray | None = None
        self.cam_wh: tuple[int, int] = (848, 530)
        self._latest_depth_msg: Image | None = None
        self._last_processed_stamp: float = 0.0

        # Active planner interaction mask (with watchdog TTL)
        self.exclude_bubbles: list[tuple[float, float, float, float, float]] = []  # (x, y, z, r_xy, z_pad)
        self.attach_gripper: bool = True
        self.mask_expire_at: float = 0.0
        self._scene_dirty: bool = True
        self.mask_seq: int = 0
        self._last_attached_published: bool = False

        # Telemetry
        self.frames_integrated = 0
        self.last_occupied_count = 0
        self.last_tick_ms = 0.0
        self._t_start = time.monotonic()

        img_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
        self.create_subscription(Image, "/wrist/depth/image_raw", self._on_depth, img_qos)
        self.create_subscription(CameraInfo, "/wrist/color/camera_info", self._on_info, qos_profile_sensor_data)
        self.create_subscription(JointState, "/feedback/joint_states", self._on_js, qos_profile_sensor_data)
        self.create_subscription(String, "/live_mapper/control", self._on_control, 10)

        scene_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
        self.pub_scene = self.create_publisher(PlanningScene, "/planning_scene", scene_qos)
        cloud_qos = QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL
        )
        self.pub_cloud = self.create_publisher(PointCloud2, "/live_mapper/cloud", cloud_qos)
        self.pub_status = self.create_publisher(String, "/live_mapper/status", 10)

        self.create_timer(1.0 / max(1.0, map_hz), self._map_tick)
        self.create_timer(0.5, self._publish_status)
        self.get_logger().info(
            f"LiveOccupancyMapper started ({self.nx}x{self.ny}x{self.nz} @ {self.vs*100:.0f}cm, {map_hz:.1f} Hz)"
        )

    def _on_info(self, msg: CameraInfo):
        self.cam_info = np.array(msg.k, dtype=np.float32).reshape(3, 3)
        self.cam_wh = (int(msg.width), int(msg.height))

    def _on_js(self, msg: JointState):
        d = dict(zip(msg.name, msg.position))
        if all(j in d for j in JOINTS):
            t = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
            if t <= 0.0:
                t = time.time()
            q = np.array([d[j] for j in JOINTS], dtype=float)
            self.q_hist.append((t, q))

    def _on_depth(self, msg: Image):
        self._latest_depth_msg = msg

    def _on_control(self, msg: String):
        try:
            cmd = json.loads(msg.data)
        except Exception:
            return
        act = cmd.get("cmd", "set_mask")
        if act == "reset_map":
            self.log_odds.fill(0.0)
            self._scene_dirty = True
            self.get_logger().info("Reset 3D occupancy map by control command")
        elif act == "clear_mask":
            self.mask_seq = int(cmd.get("seq", self.mask_seq + 1))
            self.exclude_bubbles = []
            self.attach_gripper = True
            self.mask_expire_at = 0.0
            self._scene_dirty = True
            self._publish_scene_now()
            self._publish_status()
        elif act == "set_mask":
            self.mask_seq = int(cmd.get("seq", self.mask_seq + 1))
            raw_exc = cmd.get("exclude", [])
            bubbles = []
            for item in raw_exc:
                if len(item) >= 4:
                    z_pad = float(item[4]) if len(item) >= 5 else 0.22
                    bubbles.append((float(item[0]), float(item[1]), float(item[2]), float(item[3]), z_pad))
            self.exclude_bubbles = bubbles
            self.attach_gripper = bool(cmd.get("attach_gripper", True))
            ttl = float(cmd.get("ttl_s", 20.0))
            self.mask_expire_at = time.monotonic() + max(1.0, ttl) if (bubbles or not self.attach_gripper) else 0.0
            self._scene_dirty = True
            self._publish_scene_now()
            self._publish_status()

    def _lookup_q_and_vel(self, stamp_s: float) -> tuple[np.ndarray | None, float]:
        """Interpolate joint state at exact depth timestamp and estimate angular velocity (rad/s)."""
        if not self.q_hist:
            return None, 99.0
        hist = list(self.q_hist)
        # If clock domains differ, fall back to latest sample
        if abs(stamp_s - hist[-1][0]) > 1.0:
            q_now = hist[-1][1]
            vel = 0.0
            if len(hist) >= 2:
                dt = max(1e-3, hist[-1][0] - hist[-2][0])
                vel = float(np.max(np.abs(hist[-1][1] - hist[-2][1])) / dt)
            return q_now, vel

        # Find bracketing pair
        for i in range(len(hist) - 1, 0, -1):
            t0, q0 = hist[i - 1]
            t1, q1 = hist[i]
            if t0 <= stamp_s <= t1:
                dt = max(1e-4, t1 - t0)
                a = (stamp_s - t0) / dt
                q = (1.0 - a) * q0 + a * q1
                vel = float(np.max(np.abs(q1 - q0)) / dt)
                return q, vel

        # Nearest endpoint (reject if stale > 0.15 s)
        t_last, q_last = hist[-1]
        if abs(stamp_s - t_last) > 0.15:
            return None, 99.0
        vel = 0.0
        if len(hist) >= 2:
            dt = max(1e-3, hist[-1][0] - hist[-2][0])
            vel = float(np.max(np.abs(hist[-1][1] - hist[-2][1])) / dt)
        return q_last, vel

    def _integrate_depth_frame(self, msg: Image):
        if self.cam_info is None or not self.q_hist:
            return
        stamp_s = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
        if stamp_s <= self._last_processed_stamp + 1e-6:
            return

        q, max_vel = self._lookup_q_and_vel(stamp_s)
        if q is None or max_vel > 0.45:
            # Skip frames during fast motion to avoid motion-blur trails in 3D map
            return

        self._last_processed_stamp = stamp_s
        depth_mm = self.br.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        H, W = depth_mm.shape[:2]
        fx, fy = float(self.cam_info[0, 0]), float(self.cam_info[1, 1])
        cx, cy = float(self.cam_info[0, 2]), float(self.cam_info[1, 2])

        T_bf = self.kdl.fk(q)
        T_bc = T_bf @ self.T_fw
        R_bc = T_bc[:3, :3].astype(np.float32)
        t_bc = T_bc[:3, 3].astype(np.float32)
        R_bf = T_bf[:3, :3].astype(np.float32)
        p_fl = T_bf[:3, 3].astype(np.float32)

        # Subsampled fast back-projection (stride=4 -> ~28k pixels -> ~1.5 ms!)
        stride = 5
        vs = np.arange(0, H, stride)
        us = np.arange(0, W, stride)
        uu, vv = np.meshgrid(us, vs)
        z = depth_mm[vv, uu].astype(np.float32) * 0.001
        valid = (z >= 0.14) & (z <= 0.88)
        if not np.any(valid):
            return

        zv = z[valid]
        xv = (uu[valid].astype(np.float32) - cx) * zv / fx
        yv = (vv[valid].astype(np.float32) - cy) * zv / fy
        pts_c = np.stack([xv, yv, zv], axis=1)
        pts_w = pts_c @ R_bc.T + t_bc

        # Exclude robot self-envelope (flange + gripper + extension + 30-deg cam) & base cylinder
        pts_f = (pts_w - p_fl) @ R_bf
        r_base = np.hypot(pts_w[:, 0], pts_w[:, 1])
        self_mask = _in_self_envelope_flange(pts_f) | (r_base < 0.135) | (np.linalg.norm(pts_w - p_fl, axis=1) <= 0.115)
        pts_w = pts_w[~self_mask]
        if len(pts_w) < 40:
            return

        # Smoothly track tabletop z only when desk surface is clearly visible
        desk_pts = pts_w[(pts_w[:, 2] >= -0.035) & (pts_w[:, 2] <= 0.025) & (pts_w[:, 0] >= 0.14) & (pts_w[:, 0] <= 0.62)]
        if len(desk_pts) >= 120:
            tz_obs = estimate_table_z(pts_w, default_z=self.table_z)
            if -0.030 <= tz_obs <= 0.020:
                self.table_z = tz_obs if not self._table_init else (0.85 * self.table_z + 0.15 * tz_obs)
                self._table_init = True

        # Keep obstacle points strictly above tabletop and within workspace grid
        m_obs = (
            (pts_w[:, 0] >= self.x_min) & (pts_w[:, 0] < self.x_max)
            & (pts_w[:, 1] >= self.y_min) & (pts_w[:, 1] < self.y_max)
            & (pts_w[:, 2] >= self.table_z + 0.016) & (pts_w[:, 2] < self.z_max)
        )
        pts_obs = pts_w[m_obs]

        # 1. Gentle global persistence decay (~45 s half-life for out-of-FOV memory)
        self.log_odds *= 0.992

        # 2. Fast in-FOV dynamic free-space clearing for currently occupied voxels
        occ_idx = np.argwhere(self.log_odds > 0.05)
        if len(occ_idx) > 0:
            ctrs_w = self.grid_centers[occ_idx[:, 0], occ_idx[:, 1], occ_idx[:, 2]]
            # Transform voxel centers into current camera frame
            ctrs_c = (ctrs_w - t_bc) @ R_bc
            zc = ctrs_c[:, 2]
            in_z = (zc >= 0.16) & (zc <= 0.85)
            if np.any(in_z):
                idx_z = occ_idx[in_z]
                c_z = ctrs_c[in_z]
                u_proj = np.rint(c_z[:, 0] * fx / c_z[:, 2] + cx).astype(np.int32)
                v_proj = np.rint(c_z[:, 1] * fy / c_z[:, 2] + cy).astype(np.int32)
                in_img = (u_proj >= 10) & (u_proj < W - 10) & (v_proj >= 10) & (v_proj < H - 10)
                if np.any(in_img):
                    idx_im = idx_z[in_img]
                    zc_im = c_z[in_img, 2]
                    d_meas = depth_mm[v_proj[in_img], u_proj[in_img]].astype(np.float32) * 0.001
                    # Voxel is strictly IN FRONT of the observed depth surface (> 4.5 cm clear) -> object moved away!
                    carved = (d_meas >= 0.14) & (d_meas <= 0.95) & (zc_im < d_meas - 0.045)
                    if np.any(carved):
                        ci = idx_im[carved]
                        self.log_odds[ci[:, 0], ci[:, 1], ci[:, 2]] -= 1.2

        # 3. Integrate current obstacle hits (require >= 6 points in a 3 cm voxel to suppress stereo noise)
        if len(pts_obs) > 0:
            ix = np.floor((pts_obs[:, 0] - self.x_min) / self.vs).astype(np.int32)
            iy = np.floor((pts_obs[:, 1] - self.y_min) / self.vs).astype(np.int32)
            iz = np.floor((pts_obs[:, 2] - self.z_min) / self.vs).astype(np.int32)
            valid_i = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny) & (iz >= 0) & (iz < self.nz)
            ix, iy, iz = ix[valid_i], iy[valid_i], iz[valid_i]
            flat = (ix * self.ny + iy) * self.nz + iz
            uniq, counts = np.unique(flat, return_counts=True)
            hits = uniq[counts >= 7]
            if len(hits) > 0:
                hi_x = hits // (self.ny * self.nz)
                rem = hits % (self.ny * self.nz)
                hi_y = rem // self.nz
                hi_z = rem % self.nz
                self.log_odds[hi_x, hi_y, hi_z] += 1.6

        np.clip(self.log_odds, -1.0, 4.0, out=self.log_odds)
        self.frames_integrated += 1
        self._scene_dirty = True

    def _get_occupied_voxels(self, max_voxels: int = 200) -> np.ndarray:
        occ = np.argwhere(self.log_odds >= 1.0)
        if len(occ) == 0:
            return np.zeros((0, 3), dtype=np.float32)

        ctrs = self.grid_centers[occ[:, 0], occ[:, 1], occ[:, 2]]
        # Keep only voxels above current table_z + 16 mm
        keep = ctrs[:, 2] >= (self.table_z + 0.016)

        # Exclude robot's current self-envelope (so arm never sits inside a stale voxel!)
        if self.q_hist:
            T_bf = self.kdl.fk(self.q_hist[-1][1])
            R_bf = T_bf[:3, :3].astype(np.float32)
            p_fl = T_bf[:3, 3].astype(np.float32)
            ctrs_f = (ctrs - p_fl) @ R_bf
            keep &= ~_in_self_envelope_flange(ctrs_f)

        # Apply temporary interaction exclusion bubbles (target object / drawer handle)
        for bx, by, bz, brad, zpad in self.exclude_bubbles:
            dxy = np.hypot(ctrs[:, 0] - bx, ctrs[:, 1] - by)
            keep &= ~((dxy <= brad) & (ctrs[:, 2] <= bz + zpad))

        ctrs = ctrs[keep]
        if len(ctrs) > max_voxels:
            scores = self.log_odds[occ[keep, 0], occ[keep, 1], occ[keep, 2]]
            top = np.argsort(scores)[::-1][:max_voxels]
            ctrs = ctrs[top]
        return ctrs.astype(np.float32)

    def _publish_scene_now(self):
        voxels = self._get_occupied_voxels()
        self.last_occupied_count = int(len(voxels))
        scene = build_planning_scene(
            self.table_z,
            voxels,
            voxel_size=self.vs,
            attach_gripper=self.attach_gripper,
            frame_id=BASE_FRAME,
        )
        # Only send REMOVE agx_gripper_proxy once on True->False transition (prevents MoveIt error spam)
        if (not self.attach_gripper) and (not self._last_attached_published):
            scene.robot_state.attached_collision_objects.clear()
            scene.world.collision_objects = [
                co for co in scene.world.collision_objects if co.id != "agx_gripper_proxy"
            ]
        self._last_attached_published = bool(self.attach_gripper)
        self.pub_scene.publish(scene)
        if len(voxels) > 0:
            self.pub_cloud.publish(make_pointcloud2(voxels, BASE_FRAME, self.get_clock().now().to_msg()))
        self._scene_dirty = False

    def _map_tick(self):
        t0 = time.monotonic()
        # Expire temporary exclusion mask if planner exited without clearing
        if self.mask_expire_at > 0.0 and time.monotonic() > self.mask_expire_at:
            self.exclude_bubbles = []
            self.attach_gripper = True
            self.mask_expire_at = 0.0
            self._scene_dirty = True

        msg = self._latest_depth_msg
        if msg is not None:
            self._integrate_depth_frame(msg)

        if self._scene_dirty:
            self._publish_scene_now()
            self._publish_status()
        self.last_tick_ms = (time.monotonic() - t0) * 1000.0

    def _publish_status(self):
        elapsed = max(0.1, time.monotonic() - self._t_start)
        payload = {
            "alive": True,
            "table_z": round(float(self.table_z), 4),
            "occupied_voxels": int(self.last_occupied_count),
            "frames_integrated": int(self.frames_integrated),
            "tick_ms": round(float(self.last_tick_ms), 2),
            "attach_gripper": bool(self.attach_gripper),
            "exclude_count": int(len(self.exclude_bubbles)),
            "mask_seq": int(self.mask_seq),
            "uptime_s": round(elapsed, 1),
        }
        self.pub_status.publish(String(data=json.dumps(payload)))


def main():
    rclpy.init()
    node = LiveOccupancyMapper(voxel_size=0.035, map_hz=4.0)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
