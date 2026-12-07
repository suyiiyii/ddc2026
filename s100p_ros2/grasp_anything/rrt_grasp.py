"""End-to-end Grasp-Anything + Bi-directional RRT (RRTConnect) + Depth Point-Cloud Obstacle Avoidance on PiPER-X.

Fast planning & gentle gripper edition:
  - Gripper force capped safely (default 0.8 N, hard max 1.2 N) with early stall detection.
  - Persistent ROS 2 clients & cached BPU YOLOE + Grasp-Anything models (no repeated reloads or CLI spawns).
  - Close-up target re-localization uses 3D->2D projection + local BPU YOLOE (~25 ms), skipping a 2nd VLM call.
  - Joint velocity scaling (--vel 0.15) stays unchanged for safe physical motion.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from controller_manager_msgs.srv import ListControllers, ListHardwareComponents, SwitchController
from cv_bridge import CvBridge
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus
from geometry_msgs.msg import Pose, PoseStamped
from builtin_interfaces.msg import Duration
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.msg import RobotTrajectory
from trajectory_msgs.msg import JointTrajectoryPoint
from moveit_msgs.msg import Constraints, JointConstraint, MoveItErrorCodes, RobotState
from moveit_msgs.srv import ApplyPlanningScene, GetMotionPlan, GetPositionFK, GetPositionIK, GetStateValidity
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image, JointState, PointCloud2
from std_msgs.msg import String
from std_srvs.srv import SetBool

sys.path.insert(0, "/root/agx_arm_ws/grasp_anything")
sys.path.insert(0, "/root/agx_arm_ws/drawer_pull")
sys.path.insert(0, "/root/ddc-wt/console/src")

from cloud_scene import (
    FINGER_EXT_M,
    apply_scene,
    build_planning_scene,
    clear_planning_scene,
    depth_to_world_cloud,
    estimate_table_z,
    make_pointcloud2,
    voxelize_obstacles,
)
from depth_anything_align import DEFAULT_ONNX_PATH as DA2_ONNX_PATH, DepthAnythingV2Aligner
from depth_complete import complete_depth_rgbd, ip_basic_complete
from fast_kdl import FastKDL
from grasp_model import GraspAnythingNet, draw_grasp_overlay
from traj_smooth import smooth_joint_trajectory
from work_zone import (
    WORK_ZONE_PATH,
    clear_work_zone_items,
    is_work_zone_target,
    load_work_zone,
    plan_work_zone_place,
    record_work_zone_item,
    save_work_zone,
)
from push_declutter import (
    detect_interfering_neighbor,
    draw_declutter_overlay,
    execute_push_declutter,
    plan_push_aside,
)

RUNTIME = Path("/run/ddc-grasp-anything")
HANDEYE_PATH = Path("/root/ddc2026/calib/handeye.json")
JOINTS = [f"joint{i}" for i in range(1, 7)]
BASE_FRAME = "world"
TIP_LINK = "tcp_link"

# PiPER-X + AgileX gripper + seated finger extension (+50.0 mm from 2026-12-06-finger-extension)
BASE_FINGERTIP_Z = 0.1425
FINGERTIP_Z = BASE_FINGERTIP_Z + FINGER_EXT_M  # 0.1925 m with +50 mm extension
GRASP_PAD_Z = FINGERTIP_Z - 0.020             # 0.1725 m: pad grasp center (20 mm behind extended tip)

# Real-time joint torque (N·m) and motor bus current (A) safety watchdog thresholds (PiPER-X)
EFFORT_ABS_LIMIT = np.array([12.0, 22.0, 20.0, 7.5, 6.5, 5.5], dtype=float)     # N·m absolute ceiling
EFFORT_SPIKE_LIMIT = np.array([7.0, 11.5, 10.5, 4.8, 4.2, 3.6], dtype=float)    # N·m sudden delta vs EMA
CURRENT_LIMIT_A = np.array([4.5, 6.5, 6.5, 3.5, 3.0, 3.0], dtype=float)         # A bus current ceiling

# End-effector physical extremities in flange frame (used to guarantee zero tabletop collision when tilted)
_EE_TIP_PTS = np.array(
    [
        [+0.045, +0.013, FINGERTIP_Z],
        [+0.045, -0.013, FINGERTIP_Z],
        [-0.045, +0.013, FINGERTIP_Z],
        [-0.045, -0.013, FINGERTIP_Z],
    ],
    dtype=float,
)
_EE_BODY_PTS = np.array(
    [
        [+0.048, +0.028, 0.085],
        [+0.048, -0.028, 0.085],
        [-0.048, +0.028, 0.085],
        [-0.048, -0.028, 0.085],
    ],
    dtype=float,
)
_EE_CAM_PTS = np.array(
    [
        [+0.025, -0.104, 0.056],
        [-0.025, -0.104, 0.056],
        [+0.025, -0.104, 0.085],
        [-0.025, -0.104, 0.085],
    ],
    dtype=float,
)


class TorqueOverloadError(RuntimeError):
    """Raised when joint torque, bus current, or motor collision flag trips during execution (after retracting)."""

    def __init__(self, message: str, reason: str = "", retracted: bool = False):
        super().__init__(message)
        self.reason = reason
        self.retracted = retracted


def _ee_table_clearance_ok(T_bf: np.ndarray, table_z: float, tip_tol_m: float = -0.009) -> tuple[bool, float]:
    """Verify that ALL 12 physical extremities (open fingertips, gripper body, 30-deg Gemini 305 camera)
    stay strictly clear of the tabletop at flange pose T_bf.
    Allows upright 0 deg grasps down to hard_floor_z (table_z + 14 mm -> tip at -6 mm) while rejecting
    steep tilted approaches whose lower finger or wrist camera stabs into the table!"""
    R = T_bf[:3, :3]
    t = T_bf[:3, 3]
    if float(t[2]) < float(table_z) + 0.055:
        return False, float(t[2] - table_z)
    z_tips = (_EE_TIP_PTS @ R[2, :]) + float(t[2])
    z_body = (_EE_BODY_PTS @ R[2, :]) + float(t[2])
    z_cam = (_EE_CAM_PTS @ R[2, :]) + float(t[2])
    min_tip = float(np.min(z_tips)) - float(table_z)
    min_body = float(np.min(z_body)) - float(table_z)
    min_cam = float(np.min(z_cam)) - float(table_z)
    ok = (min_tip >= tip_tol_m) and (min_body >= 0.008) and (min_cam >= 0.014)
    return ok, min(min_tip, min_body, min_cam)
GRIPPER_MAX_WIDTH = 0.10

# Hard gripper force safety bounds (N)
MIN_GRIP_FORCE = 0.5
MAX_GRIP_FORCE = 1.2
DEFAULT_GRIP_FORCE = 0.8

# High overhead look-down pose over the desk
DEFAULT_SCAN_DEG = [-1.4, 40.0, -46.0, 61.7, 0.0, 2.6]


def load_handeye() -> np.ndarray:
    data = json.loads(HANDEYE_PATH.read_text())
    return np.asarray(data["T_flange_wrist"], dtype=float)


def _in_self_envelope_flange(pts_f: np.ndarray) -> np.ndarray:
    """Boolean mask for points (N, 3) in flange frame belonging to our own gripper + extension + wrist cam."""
    r_xy = np.hypot(pts_f[:, 0], pts_f[:, 1])
    in_gripper = (pts_f[:, 2] >= -0.04) & (pts_f[:, 2] <= FINGERTIP_Z + 0.035) & (r_xy <= 0.105)
    in_cam = (
        (np.abs(pts_f[:, 0]) <= 0.036)
        & (pts_f[:, 1] >= -0.115) & (pts_f[:, 1] <= -0.025)
        & (pts_f[:, 2] >= 0.042) & (pts_f[:, 2] <= 0.120)
    )
    return in_gripper | in_cam


def mask_self_depth(depth_mm: np.ndarray, k_mat: np.ndarray, T_fw: np.ndarray) -> np.ndarray:
    """Zero out depth pixels whose 3D point falls inside the robot's own gripper/extension/wrist-cam."""
    out = depth_mm.copy()
    ys, xs = np.nonzero((out > 0) & (out < 450))
    if ys.size == 0:
        return out
    fx, fy = float(k_mat[0, 0]), float(k_mat[1, 1])
    cx, cy = float(k_mat[0, 2]), float(k_mat[1, 2])
    z = out[ys, xs].astype(np.float32) * 0.001
    pts_c = np.stack([(xs.astype(np.float32) - cx) * z / fx, (ys.astype(np.float32) - cy) * z / fy, z], axis=1)
    R_fw = T_fw[:3, :3].astype(np.float32)
    t_fw = T_fw[:3, 3].astype(np.float32)
    pts_f = pts_c @ R_fw.T + t_fw
    bad = _in_self_envelope_flange(pts_f)
    if np.any(bad):
        out[ys[bad], xs[bad]] = 0
    return out


def filter_self_points(pts_world: np.ndarray, T_bf: np.ndarray) -> np.ndarray:
    """Remove world-frame 3D points lying inside our own flange/gripper/+50mm extension/wrist-cam."""
    if len(pts_world) == 0:
        return pts_world
    R_bf = T_bf[:3, :3].astype(np.float32)
    p_fl = T_bf[:3, 3].astype(np.float32)
    pts_f = (pts_world.astype(np.float32) - p_fl) @ R_bf
    keep = (~_in_self_envelope_flange(pts_f)) & (np.linalg.norm(pts_world - p_fl, axis=1) > 0.11)
    return pts_world[keep]


def pose_to_matrix(pose: Pose) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(
        [pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w]
    ).as_matrix()
    T[:3, 3] = [pose.position.x, pose.position.y, pose.position.z]
    return T


def matrix_to_pose(T: np.ndarray) -> Pose:
    q = Rotation.from_matrix(T[:3, :3]).as_quat()
    p = Pose()
    p.position.x, p.position.y, p.position.z = float(T[0, 3]), float(T[1, 3]), float(T[2, 3])
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = (
        float(q[0]), float(q[1]), float(q[2]), float(q[3])
    )
    return p



def _bbox_iou(a, b) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    ua = max(1, (a[2] - a[0]) * (a[3] - a[1])) + max(1, (b[2] - b[0]) * (b[3] - b[1])) - inter
    return inter / float(ua)



def compute_grasp_opening_and_angle(
    g2d: Grasp2D,
    det,
    depth_m: float,
    fx: float,
) -> tuple[float, float, float, float]:
    """Compute true rotated object width along the grasp opening axis (via cv2.minAreaRect on mask)
    and generous gripper pre-opening width (up to 95 mm for wide objects like phones/boxes).

    If Grasp-Anything's predicted angle spans an ungraspable diagonal/long axis (> 78 mm) while the
    object's rotated short axis IS graspable (<= 84 mm), snaps the opening angle to the short axis!
    Returns (angle_rad, width_m_effective, open_width_m, obj_span_m).
    """
    ang = float(g2d.angle_rad)
    ga_w_m = float(g2d.width_px * depth_m / fx)
    span_open_m = ga_w_m

    if det is not None and det.mask is not None and int(np.count_nonzero(det.mask)) >= 80:
        ys, xs = np.nonzero(det.mask > 0)
        pts = np.stack([xs, ys], axis=1).astype(np.float64)
        # Outlier-robust PCA gives the exact true short & long axes even if mask has edge noise!
        ctr = np.mean(pts, axis=0)
        centered = pts - ctr
        cov = (centered.T @ centered) / max(1, len(pts))
        eigvals, eigvecs = np.linalg.eigh(cov)
        v_short = eigvecs[:, 0]  # smallest variance -> narrow graspable short axis
        v_long = eigvecs[:, 1]   # largest variance -> long axis
        short_px = float(np.percentile(centered @ v_short, 97) - np.percentile(centered @ v_short, 3))
        long_px = float(np.percentile(centered @ v_long, 97) - np.percentile(centered @ v_long, 3))
        short_m = short_px * depth_m / fx
        aspect_ratio = long_px / max(1.0, short_px)
        # Convert image vector (dx, dy) [y down] to Grasp-Anything angle_rad = atan2(-dy, dx) in [-pi/2, pi/2]
        short_ang = math.atan2(-float(v_short[1]), float(v_short[0]))
        if short_ang > 0.5 * math.pi:
            short_ang -= math.pi
        elif short_ang < -0.5 * math.pi:
            short_ang += math.pi

        # Measure true object span along Grasp-Anything's current opening axis
        u_ga = np.array([math.cos(ang), -math.sin(ang)], dtype=np.float32)
        proj = pts @ u_ga
        span_ga_px = float(np.percentile(proj, 97) - np.percentile(proj, 3))
        span_ga_m = span_ga_px * depth_m / fx

        # Angular diff (mod pi) between Grasp-Anything angle and true minAreaRect short axis
        ang_diff = abs(math.atan2(math.sin(ang - short_ang), math.cos(ang - short_ang)))
        ang_diff = min(ang_diff, math.pi - ang_diff)

        # Snap to true rotated short axis whenever:
        #   (a) object is elongated (aspect >= 1.30) and GA angle deviates > 18 deg from short axis (e.g. smooth phone/box), OR
        #   (b) GA angle spans > 68 mm (diagonal/long axis) while short axis is narrower and graspable (<= 94 mm)!
        if short_m <= 0.094 and (
            (aspect_ratio >= 1.30 and ang_diff > math.radians(18.0))
            or (span_ga_m > 0.068 and short_m < span_ga_m - 0.010)
        ):
            ang = short_ang
            span_open_m = short_m
            g2d.angle_rad = ang
            g2d.width_px = max(float(g2d.width_px), short_px)
        else:
            span_open_m = max(span_ga_m, short_m if span_ga_m < 0.015 else span_ga_m)
            g2d.width_px = max(float(g2d.width_px), span_open_m * fx / max(0.05, depth_m))
    elif det is not None and det.bbox is not None:
        bw = max(1, det.bbox[2] - det.bbox[0])
        bh = max(1, det.bbox[3] - det.bbox[1])
        span_open_m = float(min(bw, bh) * depth_m / fx)

    width_eff_m = max(ga_w_m, span_open_m)
    # Give >= 26-32 mm clearance over true object width, allowing full 95 mm opening of agx_gripper!
    open_width_m = float(np.clip(max(ga_w_m + 0.032, span_open_m + 0.026), 0.062, 0.095))
    return ang, width_eff_m, open_width_m, span_open_m


DUAL_PROMPT_NORM1000 = """You are a visual grounding model for a robot arm on a workbench.
The image is {w}x{h} pixels.
Locate TWO DIFFERENT objects on the desk:
1. "pick": the object to pick up: "{pick_query}"
2. "place": the destination container/box to put it into: "{box_query}" (must NOT be the pick object itself, and prefer an open small box/container over closed drawer cabinets if both exist).
Coordinates are integers normalised to 0-1000 on both axes (0,0 top-left, 1000,1000 bottom-right).
Output JSON only, no prose:
{{"pick": {{"label": "<short name>", "bbox_2d": [x1, y1, x2, y2], "confidence": <0..1>}}, "place": {{"label": "<short name>", "bbox_2d": [x1, y1, x2, y2], "confidence": <0..1>}}}}
If either object is not visible, set its value to null."""


class PerceptionCache:
    """Loads BPU YOLOE, VLM, and Grasp-Anything ONNX once per process."""

    def __init__(self):
        self._yoloe = None
        self._vlm = None
        self._hybrid = None
        self._ga = None

    @property
    def ga(self) -> GraspAnythingNet:
        if self._ga is None:
            self._ga = GraspAnythingNet()
        return self._ga

    def _init_detectors(self):
        if self._yoloe is None:
            from ddc.vlm import VLMDetector
            from ddc.yoloe import HybridDetector, YoloeDetector

            self._yoloe = YoloeDetector()
            self._vlm = VLMDetector.from_env() if os.environ.get("DDC_VLM_API_KEY") else None
            self._hybrid = HybridDetector(self._yoloe, self._vlm) if self._vlm is not None else None

    def detect_coarse(self, rgb: np.ndarray, query: str):
        if not query:
            return None
        self._init_detectors()
        if self._hybrid is not None:
            dets = self._hybrid.detect(rgb, query)
            if dets:
                return dets[0]
            print(f"      [detect] HybridDetector missed '{query}', trying direct VLM grounding...", flush=True)
            dets = self._vlm.detect(rgb, query)
            return dets[0] if dets else None
        dets = self._yoloe.detect(rgb, query)
        return dets[0] if dets else None

    def detect_closeup_fast(
        self,
        rgb: np.ndarray,
        query: str,
        proj_uv: tuple[float, float] | None,
        expected_short_px: float | None = None,
        expected_area_px: float | None = None,
    ):
        """Fast (~25 ms) BPU-only YOLOE re-localization near projected 3D target with size-consistency
        filtering (rejects tiny stickers/logos inside larger objects); falls back to VLM if needed."""
        self._init_detectors()
        dets = self._yoloe.infer(rgb)
        if dets and proj_uv is not None:
            pu, pv = proj_uv
            H, W = rgb.shape[:2]
            best, best_score = None, 1e9
            for d in dets:
                x0, y0, x1, y1 = d.bbox
                bw, bh = max(1, x1 - x0), max(1, y1 - y0)
                area = bw * bh
                if area > 0.70 * W * H:
                    continue
                # Reject tiny sub-parts / stickers / logos that are way smaller than the coarse target!
                if expected_short_px is not None and max(bw, bh) < 0.45 * expected_short_px:
                    continue
                if expected_area_px is not None and area < 0.20 * expected_area_px:
                    continue
                cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                dist = math.hypot(cx - pu, cy - pv)
                inside = (x0 - 15 <= pu <= x1 + 15) and (y0 - 15 <= pv <= y1 + 15)
                if dist > 140.0 and not inside:
                    continue
                scale_pen = 0.0
                if expected_area_px is not None and expected_area_px > 100.0:
                    ratio = max(area / expected_area_px, expected_area_px / max(area, 1.0))
                    scale_pen = 22.0 * math.log(max(1.0, ratio))
                score = dist + scale_pen - (25.0 if inside else 0.0)
                if score < best_score:
                    best_score, best = score, d
            if best is not None:
                return best, f"bpu_proj(s={best_score:.0f})"
        # Fallback to VLM if BPU only saw tiny sub-parts or missed the whole object
        det = self.detect_coarse(rgb, query)
        return det, "vlm_fallback"



    def detect_pick_and_box(self, rgb: np.ndarray, pick_query: str, box_query: str):
        """Single-VLM-call dual visual grounding for both pick target and destination box,
        enriched with fast local BPU YOLOE masks."""
        import re
        from ddc.perception import Detection

        self._init_detectors()
        H, W = rgb.shape[:2]
        yoloe_dets = self._yoloe.infer(rgb)

        def attach_mask(det):
            if det is None or det.mask is not None:
                return det
            best_m, best_iou = None, 0.30
            for yd in yoloe_dets:
                if yd.mask is None:
                    continue
                iou = _bbox_iou(det.bbox, yd.bbox)
                if iou > best_iou:
                    best_iou, best_m = iou, yd.mask
            if best_m is not None:
                return Detection(det.label, det.bbox, det.score, best_m)
            return det

        def parse_item(item):
            if not isinstance(item, dict) or not item.get("bbox_2d"):
                return None
            x0, y0, x1, y1 = item["bbox_2d"]
            if os.environ.get("DDC_VLM_COORDS", "norm1000") == "norm1000":
                x0, x1 = int(round(x0 * W / 1000.0)), int(round(x1 * W / 1000.0))
                y0, y1 = int(round(y0 * H / 1000.0)), int(round(y1 * H / 1000.0))
            else:
                x0, y0, x1, y1 = int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))
            x0, x1 = max(0, min(x0, W - 1)), max(1, min(x1, W))
            y0, y1 = max(0, min(y0, H - 1)), max(1, min(y1, H))
            if x1 <= x0 + 4 or y1 <= y0 + 4:
                return None
            return Detection(str(item.get("label", "")), (x0, y0, x1, y1), float(item.get("confidence", 0.8)), None)

        det_pick, det_box = None, None
        if self._vlm is not None:
            prompt = DUAL_PROMPT_NORM1000.format(w=W, h=H, pick_query=pick_query, box_query=box_query)
            raw = self._vlm._ask(rgb, prompt)
            m = re.search(r"\{[\s\S]*\}", raw)
            if m:
                try:
                    obj = json.loads(m.group(0))
                    det_pick = attach_mask(parse_item(obj.get("pick")))
                    det_box = attach_mask(parse_item(obj.get("place")))
                except Exception as e:
                    print(f"      [detect] dual VLM parse warning: {e}", flush=True)

        # Fallback if either was missing or overlapped
        if det_pick is None:
            det_pick = self.detect_coarse(rgb, pick_query)
        if det_box is None or (det_pick is not None and _bbox_iou(det_pick.bbox, det_box.bbox) > 0.30):
            if self._vlm is not None:
                cands = self._vlm.detect(rgb, f"{box_query}（不是{pick_query}）")
                for c in cands:
                    if det_pick is None or _bbox_iou(det_pick.bbox, c.bbox) < 0.30:
                        det_box = attach_mask(c)
                        break
        return det_pick, det_box


class RRTGraspNode(Node):
    def __init__(self):
        super().__init__("ddc_grasp_anything_rrt")
        self.br = CvBridge()
        self.T_fw = load_handeye()
        self.T_wf = np.linalg.inv(self.T_fw)
        self.q = None
        self.q_at = 0.0
        self.effort = np.zeros(6, dtype=float)
        self.effort_at = 0.0
        self.bus_current = np.zeros(6, dtype=float)
        self.motor_overload_flag: str | None = None
        self.gripper_pos = None
        self.ctrl_mode = None
        self.teach_status = None
        self.arm_ok = False
        self.motors_ok = False
        self.gripper_status = {}
        self._color_msg = None
        self._color_decoded_msg = None
        self._color_cache = None
        self.color_at = 0.0
        self._depth_msg = None
        self._depth_decoded_msg = None
        self._depth_cache = None
        self.depth_at = 0.0
        self.cam_info = None
        self.owns_controller = False
        self.gate_opened = False
        self._hw_verified = False
        self._depth_aligner = None
        self.mapper_status = {}
        self.mapper_at = 0.0
        self._last_mapper_mask = None
        self._mask_seq = 0

        # Large uncompressed images over UDP drop whole frames on single-packet loss
        # under BEST_EFFORT; RELIABLE + depth=1 keeps only the newest complete frame.
        img_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
        )
        self.create_subscription(JointState, "/feedback/joint_states", self._on_js, qos_profile_sensor_data)
        self.create_subscription(DiagnosticArray, "/feedback/arm_status", self._on_arm, qos_profile_sensor_data)
        self.create_subscription(DiagnosticArray, "/feedback/motor_status", self._on_motor, qos_profile_sensor_data)
        self.create_subscription(DiagnosticArray, "/feedback/gripper_status", self._on_grip, qos_profile_sensor_data)
        self.create_subscription(Image, "/wrist/color/image_raw", self._on_color, img_qos)
        self.create_subscription(Image, "/wrist/depth/image_raw", self._on_depth, img_qos)
        self.create_subscription(CameraInfo, "/wrist/color/camera_info", self._on_info, qos_profile_sensor_data)

        self.pub_move_j = self.create_publisher(JointState, "/control/move_j", 1)
        cloud_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.pub_cloud = self.create_publisher(PointCloud2, "/grasp_anything/cloud", cloud_qos)
        self.create_subscription(String, "/live_mapper/status", self._on_mapper_status, 10)
        self.pub_mapper_ctrl = self.create_publisher(String, "/live_mapper/control", 10)

        # Persistent service clients (avoid repeated DDS discovery overhead)
        self.cli_enable = self.create_client(SetBool, "/enable_agx_arm")
        self.cli_gate = self.create_client(SetBool, "/control_enable")
        self.cli_fk = self.create_client(GetPositionFK, "/compute_fk")
        self.kdl = FastKDL()
        self.cli_ik = self.create_client(GetPositionIK, "/compute_ik")
        self.cli_valid = self.create_client(GetStateValidity, "/check_state_validity")
        self.cli_plan = self.create_client(GetMotionPlan, "/plan_kinematic_path")
        self.cli_scene = self.create_client(ApplyPlanningScene, "/apply_planning_scene")
        self.cli_switch = self.create_client(SwitchController, "/controller_manager/switch_controller")
        self.cli_list_ctrl = self.create_client(ListControllers, "/controller_manager/list_controllers")
        self.cli_list_hw = self.create_client(ListHardwareComponents, "/controller_manager/list_hardware_components")
        self.act_exec = ActionClient(self, ExecuteTrajectory, "/execute_trajectory")

    def _on_js(self, m: JointState):
        d = dict(zip(m.name, m.position))
        if all(j in d for j in JOINTS):
            self.q = np.array([d[j] for j in JOINTS], dtype=float)
            self.q_at = time.time()
        if m.effort and len(m.effort) == len(m.name):
            de = dict(zip(m.name, m.effort))
            if all(j in de for j in JOINTS):
                self.effort = np.array([float(de[j]) for j in JOINTS], dtype=float)
                self.effort_at = time.time()
        if "gripper" in d:
            self.gripper_pos = float(d["gripper"])

    def _on_arm(self, m: DiagnosticArray):
        if len(m.status) == 1:
            vals = {kv.key: kv.value for kv in m.status[0].values}
            self.ctrl_mode = vals.get("ctrl_mode")
            self.teach_status = vals.get("teach_status")
            self.arm_ok = m.status[0].level == DiagnosticStatus.OK

    def _on_motor(self, m: DiagnosticArray):
        ok = set()
        fault_msg = None
        for st in m.status:
            vals = {kv.key: kv.value for kv in st.values}
            if st.level == DiagnosticStatus.OK and vals.get("enabled", "").lower() == "true":
                ok.add(st.name)
            if st.name in JOINTS:
                idx = JOINTS.index(st.name)
                try:
                    self.bus_current[idx] = abs(float(vals.get("bus_current", 0.0)))
                except (ValueError, TypeError):
                    pass
                for flag_key in ("driver_overcurrent", "collision_tripped", "stall_tripped"):
                    if vals.get(flag_key, "").lower() == "true":
                        fault_msg = f"{st.name}:{flag_key}"
        self.motors_ok = all(j in ok for j in JOINTS)
        self.motor_overload_flag = fault_msg

    def _on_grip(self, m: DiagnosticArray):
        for s in m.status:
            self.gripper_status.update({kv.key: kv.value for kv in s.values})

    def _on_color(self, m: Image):
        self._color_msg = m
        self.color_at = time.time()

    @property
    def color(self):
        m = self._color_msg
        if m is None:
            return None
        if m is not self._color_decoded_msg:
            self._color_cache = self.br.imgmsg_to_cv2(m, "bgr8")
            self._color_decoded_msg = m
        return self._color_cache

    def _on_depth(self, m: Image):
        self._depth_msg = m
        self.depth_at = time.time()

    @property
    def depth(self):
        m = self._depth_msg
        if m is None:
            return None
        if m is not self._depth_decoded_msg:
            self._depth_cache = self.br.imgmsg_to_cv2(m, "passthrough")
            self._depth_decoded_msg = m
        return self._depth_cache

    def _on_mapper_status(self, m: String):
        try:
            self.mapper_status = json.loads(m.data)
            self.mapper_at = time.time()
        except Exception:
            pass

    def mapper_alive(self) -> bool:
        return (time.time() - self.mapper_at) < 2.5 and bool(self.mapper_status.get("alive", False))

    def set_mapper_mask(
        self,
        exclude_centers: list[tuple[np.ndarray, float]] | None = None,
        attach_gripper: bool = True,
        ttl_s: float = 20.0,
        wait_s: float = 0.04,
    ):
        exc = [
            [round(float(c[0]), 4), round(float(c[1]), 4), round(float(c[2]), 4), round(float(r), 4), 0.22]
            for c, r in (exclude_centers or [])
        ]
        key = (tuple(tuple(x) for x in exc), bool(attach_gripper))
        if key == self._last_mapper_mask:
            return
        self._mask_seq += 1
        seq = self._mask_seq
        payload = {
            "cmd": "set_mask", "seq": seq, "exclude": exc,
            "attach_gripper": bool(attach_gripper), "ttl_s": float(ttl_s),
        }
        self.pub_mapper_ctrl.publish(String(data=json.dumps(payload)))
        self._last_mapper_mask = key
        t_end = time.time() + max(0.10, wait_s)
        while time.time() < t_end:
            rclpy.spin_once(self, timeout_sec=0.01)
            if int(self.mapper_status.get("mask_seq", -1)) >= seq:
                time.sleep(0.025)
                break

    def _on_info(self, m: CameraInfo):
        self.cam_info = np.asarray(m.k, dtype=float).reshape(3, 3)

    def call_srv(self, client, req, timeout: float = 8.0):
        if not client.wait_for_service(timeout_sec=3.0):
            raise RuntimeError(f"Service {client.srv_name} unavailable")
        fut = client.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=timeout)
        if not fut.done() or fut.result() is None:
            raise RuntimeError(f"Service {client.srv_name} timed out")
        return fut.result()

    def set_scene(self, scene) -> bool:
        return apply_scene(self, scene, timeout_sec=6.0, client=self.cli_scene)

    def open_control_gate(self):
        if not self.motors_ok:
            res_en = self.call_srv(self.cli_enable, SetBool.Request(data=True), timeout=5.0)
            if not res_en.success:
                raise RuntimeError(f"/enable_agx_arm failed: {res_en.message}")
        res_gate = self.call_srv(self.cli_gate, SetBool.Request(data=True), timeout=5.0)
        if not res_gate.success:
            raise RuntimeError(f"/control_enable(true) failed: {res_gate.message}")
        self.gate_opened = True

    def close_control_gate(self):
        if self.gate_opened:
            try:
                self.call_srv(self.cli_gate, SetBool.Request(data=False), timeout=3.0)
            except Exception:
                pass
            self.gate_opened = False

    def wait_sensors(self, need_camera: bool = True, timeout: float = 5.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            rclpy.spin_once(self, timeout_sec=0.02)
            ok = self.q is not None and self.ctrl_mode is not None
            if need_camera:
                ok = ok and self.color is not None and self.depth is not None and self.cam_info is not None
            if ok:
                return
        raise RuntimeError("Timed out waiting for robot/camera ROS topics")

    def capture_fresh_rgbd(
        self, settle_s: float = 0.15, complete_depth: bool = True, n_depth_frames: int = 4
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        t_end = time.time() + settle_s
        while time.time() < t_end:
            rclpy.spin_once(self, timeout_sec=0.02)
        t_req = time.time()
        depth_frames: list[np.ndarray] = []
        last_d_at = 0.0
        got_all = False
        while time.time() - t_req < 2.5:
            rclpy.spin_once(self, timeout_sec=0.02)
            if self.depth_at >= t_req and self.depth_at > last_d_at and self.depth is not None:
                depth_frames.append(self.depth.copy())
                last_d_at = self.depth_at
            if self.color_at >= t_req and self.q_at >= t_req and depth_frames:
                if (not complete_depth) or len(depth_frames) >= max(1, n_depth_frames) or (time.time() - t_req >= 0.28):
                    got_all = True
                    break
        if self.color is None or self.depth is None or self.q is None:
            raise RuntimeError("No fresh RGB-D frame or joint state")
        bgr = self.color.copy()
        k_mat = self.cam_info.copy()
        q_now = self.q.copy()
        if not depth_frames:
            depth_frames = [self.depth.copy()]
        cleaned_frames = [mask_self_depth(f, k_mat, self.T_fw) for f in depth_frames]
        depth_mode = os.environ.get("DEPTH_MODE", "ipbasic").lower()
        if complete_depth and depth_mode != "raw":
            if depth_mode == "da2":
                if self._depth_aligner is None:
                    self._depth_aligner = DepthAnythingV2Aligner(
                        model_path=DA2_ONNX_PATH, input_size=392, num_threads=4
                    )
                depth_out, _ = self._depth_aligner.complete_rgbd(
                    bgr, cleaned_frames[0], extra_depth_frames=cleaned_frames[1:], preserve_valid=True
                )
            else:
                depth_out = complete_depth_rgbd(bgr, cleaned_frames[0], extra_depth_frames=cleaned_frames[1:])
            depth_out = mask_self_depth(depth_out, k_mat, self.T_fw)
        else:
            depth_out = cleaned_frames[-1]
        return bgr, depth_out, k_mat, q_now

    def compute_fk(self, q_rad: np.ndarray) -> np.ndarray:
        req = GetPositionFK.Request()
        req.header.frame_id = BASE_FRAME
        req.fk_link_names = [TIP_LINK]
        req.robot_state.joint_state = JointState(name=JOINTS, position=[float(x) for x in q_rad])
        res = self.call_srv(self.cli_fk, req, timeout=5.0)
        if res.error_code.val != MoveItErrorCodes.SUCCESS:
            raise RuntimeError(f"FK failed: code={res.error_code.val}")
        return pose_to_matrix(res.pose_stamped[0].pose)

    def compute_ik(
        self, T_base_flange: np.ndarray, seed: np.ndarray, avoid_collisions: bool = True, timeout: float = 0.12
    ) -> np.ndarray | None:
        req = GetPositionIK.Request()
        r = req.ik_request
        r.group_name = "arm"
        r.robot_state.is_diff = True
        r.robot_state.joint_state = JointState(name=JOINTS, position=[float(x) for x in seed])
        r.avoid_collisions = avoid_collisions
        r.pose_stamped = PoseStamped()
        r.pose_stamped.header.frame_id = BASE_FRAME
        r.pose_stamped.pose = matrix_to_pose(T_base_flange)
        r.timeout.sec = int(timeout)
        r.timeout.nanosec = int((timeout - int(timeout)) * 1e9)
        res = self.call_srv(self.cli_ik, req, timeout=4.0)
        if res.error_code.val != MoveItErrorCodes.SUCCESS:
            return None
        d = dict(zip(res.solution.joint_state.name, res.solution.joint_state.position))
        if not all(j in d for j in JOINTS):
            return None
        return np.array([d[j] for j in JOINTS], dtype=float)

    def check_state_valid(self, q_rad: np.ndarray, timeout: float = 0.25) -> bool:
        """Fast MoveIt FCL collision check (~1.5 ms) for an already-solved joint state."""
        if not self.cli_valid.service_is_ready():
            if not self.cli_valid.wait_for_service(timeout_sec=0.3):
                return True
        req = GetStateValidity.Request()
        req.group_name = "arm"
        req.robot_state = RobotState(
            joint_state=JointState(name=JOINTS, position=[float(x) for x in q_rad]),
            is_diff=True,
        )
        try:
            res = self.call_srv(self.cli_valid, req, timeout=timeout)
            return bool(res.valid)
        except Exception:
            return False

    @staticmethod
    def _approach_candidates(p_target: np.ndarray, max_tilt_deg: float = 56.0) -> list[tuple[float, np.ndarray]]:
        """Analytical reach-guided oblique approach vectors (zero blind grid search).

        Computes a natural radial tilt prior from distance r = hypot(x, y):
          - close/mid workspace (r <= 0.34 m): tries top-down (0 deg) first, then steeper angles
          - far/side workspace (r > 0.34 m): jumps straight to natural radial tilt (30..50 deg)
        Appends compact +-32 deg azimuthal relief at 30/46 deg only as fallback if radial ray is blocked.
        """
        r = float(math.hypot(p_target[0], p_target[1]))
        rad = np.array([p_target[0] / r, p_target[1] / r, 0.0], dtype=float) if r > 1e-4 else np.array([1.0, 0.0, 0.0])

        # Prefer upright top-down (0..18 deg) across the tabletop so open fingers & wrist camera stay level!
        th_prior = float(np.clip((r - 0.38) * 140.0, 0.0, min(32.0, max_tilt_deg)))
        ladder = [t for t in (0.0, 10.0, 18.0, 26.0, 34.0, 44.0) if t <= max_tilt_deg + 1e-6]
        ladder.sort(key=lambda t: (abs(t - th_prior) + 0.25 * t))

        cands: list[tuple[float, np.ndarray]] = []
        for tilt_deg in ladder:
            th = math.radians(tilt_deg)
            z_f = np.array([math.sin(th) * rad[0], math.sin(th) * rad[1], -math.cos(th)], dtype=float)
            cands.append((tilt_deg, z_f / np.linalg.norm(z_f)))

        # Secondary azimuthal relief (+-32 deg around Z) only reached if all radial angles fail
        for tilt_deg in (30.0, 46.0):
            if tilt_deg > max_tilt_deg + 1e-6:
                continue
            th = math.radians(tilt_deg)
            for az_deg in (32.0, -32.0):
                ca, sa = math.cos(math.radians(az_deg)), math.sin(math.radians(az_deg))
                d_xy = np.array([ca * rad[0] - sa * rad[1], sa * rad[0] + ca * rad[1], 0.0], dtype=float)
                z_f = np.array([math.sin(th) * d_xy[0], math.sin(th) * d_xy[1], -math.cos(th)], dtype=float)
                cands.append((tilt_deg, z_f / np.linalg.norm(z_f)))
        return cands

    @staticmethod
    def _build_grasp_frame(p_tcp: np.ndarray, u_open: np.ndarray, z_f: np.ndarray, sign: float) -> np.ndarray | None:
        x_raw = sign * u_open
        x_f = x_raw - float(np.dot(x_raw, z_f)) * z_f
        xn = float(np.linalg.norm(x_f))
        if xn < 1e-5:
            # u_open nearly parallel to z_f -> pick horizontal axis perpendicular to z_f
            x_f = np.cross(np.array([0.0, 0.0, 1.0]), z_f)
            xn = float(np.linalg.norm(x_f))
            if xn < 1e-5:
                return None
            x_f = sign * x_f / xn
        else:
            x_f /= xn
        y_f = np.cross(z_f, x_f)
        y_f /= np.linalg.norm(y_f)
        R_bf = np.column_stack([x_f, y_f, z_f])
        T_bf = np.eye(4, dtype=float)
        T_bf[:3, :3] = R_bf
        T_bf[:3, 3] = p_tcp - R_bf @ np.array([0.0, 0.0, GRASP_PAD_Z])
        return T_bf

    def solve_grasp_ik(
        self,
        p_grasp: np.ndarray,
        u_open_xy: np.ndarray,
        seed: np.ndarray,
        avoid_collisions: bool = True,
        table_z: float = -0.05,
        max_tilt_deg: float = 56.0,
    ) -> tuple[np.ndarray, np.ndarray, float] | None:
        """Fast in-process PyKDL multi-angle grasp IK (0..56 deg) + single MoveIt FCL validity check (~2 ms)."""
        u = np.array([u_open_xy[0], u_open_xy[1], 0.0], dtype=float)
        un = float(np.linalg.norm(u))
        u = u / un if un > 1e-6 else np.array([1.0, 0.0, 0.0])

        yaw_base = math.atan2(float(p_grasp[1]), max(0.05, float(p_grasp[0])))
        seeds = [
            seed,
            np.array([yaw_base, 1.05, -0.95, 1.15, 0.0, -1.57], dtype=float),
            np.array([yaw_base, 1.35, -1.35, 1.48, 0.0, +1.57], dtype=float),
            np.array([yaw_base, 0.85, -0.65, 0.45, 0.0, 0.0], dtype=float),
        ]
        w_j = np.array([1.0, 1.0, 1.0, 1.6, 2.0, 2.6], dtype=float)
        min_flange_z = float(table_z) + 0.048

        for tilt_deg, z_f in self._approach_candidates(p_grasp, max_tilt_deg=max_tilt_deg):
            best_local = None
            best_cost = 1e9
            for sign in (1.0, -1.0):
                T_bf = self._build_grasp_frame(p_grasp, u, z_f, sign)
                if T_bf is None:
                    continue
                ok_clr, _ = _ee_table_clearance_ok(T_bf, table_z)
                if not ok_clr:
                    continue
                q_sol = None
                for sd in seeds:
                    q_sol = self.kdl.ik(T_bf, sd)
                    if q_sol is not None:
                        break
                if q_sol is None:
                    continue
                cost = float(np.linalg.norm((q_sol - seed) * w_j))
                if cost < best_cost:
                    best_cost = cost
                    best_local = (q_sol, T_bf, tilt_deg)
            if best_local is not None:
                if (not avoid_collisions) or self.check_state_valid(best_local[0]):
                    return best_local
        return None

    def solve_grasp_approach_candidates(
        self,
        p_grasp: np.ndarray,
        u_open_xy: np.ndarray,
        pre_height: float,
        seed: np.ndarray,
        table_z: float = -0.05,
        avoid_collisions: bool = True,
        max_tilt_deg: float = 26.0,
        max_candidates: int = 8,
    ) -> list[dict]:
        """Enumerate up to `max_candidates` diverse (q_pre, q_grasp) approach pairs across tilts,
        jaw yaw reliefs (0..+/-90 deg), and both wrist signs so RRT can retry multiple angles on failure."""
        u = np.array([u_open_xy[0], u_open_xy[1], 0.0], dtype=float)
        un = float(np.linalg.norm(u))
        u = u / un if un > 1e-6 else np.array([1.0, 0.0, 0.0])

        yaw_base = math.atan2(float(p_grasp[1]), max(0.05, float(p_grasp[0])))
        seeds = [
            seed,
            np.array([yaw_base, 1.05, -0.95, 1.15, 0.0, -1.57], dtype=float),
            np.array([yaw_base, 1.35, -1.35, 1.48, 0.0, +1.57], dtype=float),
            np.array([yaw_base, 0.85, -0.65, 0.45, 0.0, 0.0], dtype=float),
        ]
        w_j = np.array([1.0, 1.0, 1.0, 1.6, 2.0, 2.6], dtype=float)
        min_flange_z = float(table_z) + 0.048

        results: list[dict] = []
        for check_col in ((True, False) if avoid_collisions else (False,)):
            for yaw_relief in (0.0, 18.0, -18.0, 35.0, -35.0, 90.0, -90.0):
                if yaw_relief == 0.0:
                    u_try = u
                else:
                    cr, sr = math.cos(math.radians(yaw_relief)), math.sin(math.radians(yaw_relief))
                    u_try = np.array([cr * u[0] - sr * u[1], sr * u[0] + cr * u[1], 0.0], dtype=float)
                for tilt_deg, z_f in self._approach_candidates(p_grasp, max_tilt_deg=max_tilt_deg):
                    p_pre = p_grasp - float(pre_height) * z_f
                    if p_pre[2] < p_grasp[2] + 0.045:
                        p_pre = p_pre.copy()
                        p_pre[2] = p_grasp[2] + 0.045

                    sign_sols = []
                    for sign in (1.0, -1.0):
                        T_grasp = self._build_grasp_frame(p_grasp, u_try, z_f, sign)
                        T_pre = self._build_grasp_frame(p_pre, u_try, z_f, sign)
                        if T_grasp is None or T_pre is None:
                            continue
                        ok_g, _ = _ee_table_clearance_ok(T_grasp, table_z)
                        ok_p, _ = _ee_table_clearance_ok(T_pre, table_z)
                        if (not ok_g) or (not ok_p):
                            continue
                        # When tilted >= 8 deg, keep wrist camera (-y_f) pointing UPWARD, never underneath facing tabletop!
                        if tilt_deg >= 8.0 and float(T_grasp[2, 1]) > 0.12:
                            continue
                        q_pre = None
                        for sd in seeds:
                            q_pre = self.kdl.ik(T_pre, sd)
                            if q_pre is not None:
                                break
                        if q_pre is None:
                            continue
                        q_grasp = self.kdl.ik(T_grasp, q_pre)
                        if q_grasp is None:
                            continue
                        if float(np.max(np.abs(np.degrees(q_grasp - q_pre)))) > 55.0:
                            continue
                        cost = float(np.linalg.norm((q_pre - seed) * w_j)) + 0.5 * float(np.linalg.norm(q_grasp - q_pre))
                        sign_sols.append((cost, q_pre, q_grasp, T_pre, T_grasp, p_pre, tilt_deg, z_f, yaw_relief, sign))

                    sign_sols.sort(key=lambda item: item[0])
                    for _, q_pre, q_grasp, T_pre, T_grasp, p_pre, tilt_deg, z_f, y_rel, sgn in sign_sols:
                        # Keep genuinely distinct arm postures (avoid wasting retries on near-duplicate configs)
                        if any(float(np.linalg.norm(q_pre - r["q_pre"])) < 0.16 for r in results):
                            continue
                        if check_col and (not self.check_state_valid(q_pre)):
                            continue
                        traj_desc, frac, _ = self.kdl.cartesian_line(
                            q_pre, T_grasp, linear_speed_mps=0.16, step_m=0.004, max_joint_step_deg=12.0, min_dur_s=0.32
                        )
                        results.append(
                            {
                                "q_pre": q_pre,
                                "q_grasp": q_grasp,
                                "T_pre": T_pre,
                                "T_grasp": T_grasp,
                                "p_pre": p_pre,
                                "tilt_deg": float(tilt_deg),
                                "yaw_relief_deg": float(y_rel),
                                "sign": float(sgn),
                                "z_approach": z_f,
                                "traj_grasp_kdl": traj_desc if frac >= 0.999 else None,
                                "collision_checked": check_col,
                            }
                        )
                        if len(results) >= max_candidates:
                            return results
            if results:
                return results
        return results

    def solve_grasp_approach_pair(
        self,
        p_grasp: np.ndarray,
        u_open_xy: np.ndarray,
        pre_height: float,
        seed: np.ndarray,
        table_z: float = -0.05,
        avoid_collisions: bool = True,
        max_tilt_deg: float = 56.0,
    ) -> dict | None:
        """Return best matched (q_pre, q_grasp) approach pair (backward-compatible wrapper)."""
        cands = self.solve_grasp_approach_candidates(
            p_grasp, u_open_xy, pre_height, seed,
            table_z=table_z, avoid_collisions=avoid_collisions,
            max_tilt_deg=max_tilt_deg, max_candidates=1,
        )
        return cands[0] if cands else None

    def plan_grasp_approach_with_retry(
        self,
        q_from: np.ndarray,
        p_grasp: np.ndarray,
        u_open_xy: np.ndarray,
        pre_height: float,
        table_z: float,
        vel_scale: float = 0.38,
        acc_scale: float = 0.38,
        pts_world: np.ndarray | None = None,
        voxel_size: float = 0.03,
        max_angles: int = 8,
    ) -> tuple[dict, RobotTrajectory, float]:
        """Try multiple grasp approach angles (tilts, jaw yaws, wrist flips, backoff heights) and
        multiple OMPL planners before relaxing obstacles — never aborts on a single failed RRT angle."""
        cands = self.solve_grasp_approach_candidates(
            p_grasp, u_open_xy, pre_height, q_from,
            table_z=table_z, avoid_collisions=True, max_tilt_deg=26.0, max_candidates=max_angles,
        )
        if not cands:
            cands = self.solve_grasp_approach_candidates(
                p_grasp, u_open_xy, pre_height, q_from,
                table_z=table_z, avoid_collisions=True, max_tilt_deg=36.0, max_candidates=max_angles,
            )
        if not cands:
            cands = self.solve_grasp_approach_candidates(
                p_grasp, u_open_xy, pre_height + 0.03, q_from,
                table_z=table_z, avoid_collisions=False, max_tilt_deg=36.0, max_candidates=max_angles,
            )
        if not cands:
            p_lifted = p_grasp.copy()
            p_lifted[2] = max(float(p_grasp[2]) + 0.006, float(table_z) + 0.018)
            cands = self.solve_grasp_approach_candidates(
                p_lifted, u_open_xy, pre_height, q_from,
                table_z=table_z, avoid_collisions=False, max_tilt_deg=36.0, max_candidates=max_angles,
            )
        if not cands:
            raise RuntimeError(f"No multi-angle IK found for grasp {np.round(p_grasp, 3)}")

        last_err = None
        # Pass 1: Try all diverse collision-free angles under the full obstacle scene!
        for idx, cand in enumerate(cands, 1):
            try:
                traj_pre, dur_pre = self.plan_rrt_connect(
                    q_from, cand["q_pre"],
                    vel_scale=vel_scale, acc_scale=acc_scale,
                    planning_time=0.9, attempts=2, best_of=2,
                    allow_scene_fallback=False,
                )
                if idx > 1:
                    print(
                        f"      [RRT Multi-Angle] Succeeded on angle #{idx} "
                        f"(tilt={cand['tilt_deg']:.0f}deg, yaw={cand['yaw_relief_deg']:+.0f}deg, dur={dur_pre:.2f}s)!",
                        flush=True,
                    )
                return cand, traj_pre, dur_pre
            except Exception as e:
                last_err = e
                if idx < len(cands):
                    nxt = cands[idx]
                    print(
                        f"      [RRT Multi-Angle] Angle #{idx} (tilt={cand['tilt_deg']:.0f}deg, yaw={cand['yaw_relief_deg']:+.0f}deg) "
                        f"failed -> trying angle #{idx+1} (tilt={nxt['tilt_deg']:.0f}deg, yaw={nxt['yaw_relief_deg']:+.0f}deg)...",
                        flush=True,
                    )

        # Pass 2: Detach gripper proxy & widen local goal bubble around p_grasp, then retry top angles
        print("      [RRT Multi-Angle] All angles blocked under full cloud -> relaxing local goal bubble & retrying...", flush=True)
        if pts_world is not None and len(pts_world) > 0:
            vox_rel = voxelize_obstacles(pts_world, table_z, voxel_size=voxel_size, exclude_center=p_grasp, exclude_radius_xy=0.13)
            self.set_scene(build_planning_scene(table_z, vox_rel, voxel_size, attach_gripper=False))
        else:
            self.update_live_obstacles(
                table_z=table_z, voxel_size=voxel_size,
                exclude_centers=[(p_grasp, 0.13)], attach_gripper=False, kdl=self.kdl,
            )
        for idx, cand in enumerate(cands[:4], 1):
            try:
                traj_pre, dur_pre = self.plan_rrt_connect(
                    q_from, cand["q_pre"],
                    vel_scale=vel_scale, acc_scale=acc_scale,
                    planning_time=1.2, attempts=3, best_of=2,
                    allow_scene_fallback=(idx == min(4, len(cands))),
                )
                print(
                    f"      [RRT Multi-Angle] Recovered on relaxed scene angle #{idx} "
                    f"(tilt={cand['tilt_deg']:.0f}deg, yaw={cand['yaw_relief_deg']:+.0f}deg)!",
                    flush=True,
                )
                return cand, traj_pre, dur_pre
            except Exception as e:
                last_err = e

        # Pass 3: Last-resort higher backoff + full scene fallback on best candidate
        cands_hi = self.solve_grasp_approach_candidates(
            p_grasp, u_open_xy, pre_height + 0.035, q_from,
            table_z=table_z, avoid_collisions=False, max_candidates=3,
        ) or cands[:2]
        for cand in cands_hi:
            try:
                traj_pre, dur_pre = self.plan_rrt_connect(
                    q_from, cand["q_pre"],
                    vel_scale=vel_scale, acc_scale=acc_scale,
                    planning_time=1.8, attempts=4, best_of=1,
                    allow_scene_fallback=True,
                )
                return cand, traj_pre, dur_pre
            except Exception as e:
                last_err = e
        raise RuntimeError(f"Multi-angle RRT grasp planning failed after trying {len(cands)} angles: {last_err}")

    def solve_closeup_camera_ik(
        self,
        p_obj: np.ndarray,
        seed: np.ndarray,
        dist_m: float = 0.18,
        avoid_collisions: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, float] | None:
        """Fast in-process PyKDL close-up camera IK (0..45 deg) + FCL validity check (~2 ms)."""
        r = float(math.hypot(p_obj[0], p_obj[1]))
        rad = np.array([p_obj[0] / r, p_obj[1] / r, 0.0], dtype=float) if r > 1e-4 else np.array([1.0, 0.0, 0.0])

        th_prior = float(np.clip((r - 0.34) * 140.0, 0.0, 40.0))
        tilts = sorted((0.0, 15.0, 30.0, 45.0), key=lambda t: abs(t - th_prior) + 0.12 * t)
        w_j = np.array([1.0, 1.0, 1.0, 1.6, 2.0, 2.6], dtype=float)

        for tilt_deg in tilts:
            th = math.radians(tilt_deg)
            z_c = np.array([math.sin(th) * rad[0], math.sin(th) * rad[1], -math.cos(th)], dtype=float)
            z_c /= np.linalg.norm(z_c)
            p_c = p_obj - dist_m * z_c
            x_c = np.cross(-rad, z_c)
            xn = float(np.linalg.norm(x_c))
            if xn < 1e-6:
                continue
            x_c /= xn
            y_c = np.cross(z_c, x_c)
            T_bc = np.eye(4, dtype=float)
            T_bc[:3, :3] = np.column_stack([x_c, y_c, z_c])
            T_bc[:3, 3] = p_c
            best, best_cost = None, 1e9
            for yaw_deg in (0.0, 90.0, -90.0, 180.0):
                ca, sa = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
                Rz = np.array([[ca, -sa, 0, 0], [sa, ca, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
                T_bf = (T_bc @ Rz) @ self.T_wf
                tip_z = float((T_bf @ np.array([0.0, 0.0, FINGERTIP_Z, 1.0]))[2])
                if tip_z < p_obj[2] + 0.065:
                    continue
                q_sol = self.kdl.ik(T_bf, seed)
                if q_sol is None:
                    continue
                cost = float(np.linalg.norm((q_sol - seed) * w_j))
                if cost < best_cost:
                    best_cost = cost
                    best = (q_sol, T_bf, tilt_deg)
            if best is not None:
                if (not avoid_collisions) or self.check_state_valid(best[0]):
                    return best
        return None

    def _run_ompl_plan(
        self,
        start_q: np.ndarray,
        goal_q: np.ndarray,
        planner_id: str,
        vel_scale: float,
        acc_scale: float,
        planning_time: float,
        attempts: int,
        best_of: int,
        goal_tol: float = 0.008,
    ):
        req = GetMotionPlan.Request()
        m = req.motion_plan_request
        m.group_name = "arm"
        m.pipeline_id = "ompl"
        m.planner_id = planner_id
        m.num_planning_attempts = attempts
        m.allowed_planning_time = planning_time
        m.max_velocity_scaling_factor = vel_scale
        m.max_acceleration_scaling_factor = acc_scale
        m.start_state = RobotState(is_diff=True, joint_state=JointState(name=JOINTS, position=[float(x) for x in start_q]))
        c = Constraints()
        for jn, v in zip(JOINTS, goal_q):
            c.joint_constraints.append(
                JointConstraint(joint_name=jn, position=float(v), tolerance_above=goal_tol, tolerance_below=goal_tol, weight=1.0)
            )
        m.goal_constraints = [c]

        w_j = np.array([1.0, 1.0, 1.0, 1.6, 2.0, 2.5])
        direct_cost = float(np.linalg.norm((goal_q - start_q) * w_j))
        best_traj, best_dur, best_len = None, 0.0, 1e9
        last_err = None

        for _ in range(max(1, best_of)):
            res = self.call_srv(self.cli_plan, req, timeout=planning_time + 5.0).motion_plan_response
            if res.error_code.val != MoveItErrorCodes.SUCCESS:
                last_err = res.error_code.val
                continue
            pts = res.trajectory.joint_trajectory.points
            if not pts:
                continue
            arr = np.array([pt.positions for pt in pts], dtype=float)
            path_len = float(np.sum(np.linalg.norm(np.diff(arr, axis=0) * w_j, axis=1))) if len(arr) > 1 else 0.0
            dur = pts[-1].time_from_start.sec + pts[-1].time_from_start.nanosec * 1e-9
            if path_len < best_len:
                best_len, best_traj, best_dur = path_len, res.trajectory, dur
            if direct_cost > 1e-3 and best_len <= 1.08 * direct_cost:
                break
        return best_traj, best_dur, last_err

    def plan_rrt_connect(
        self,
        start_q: np.ndarray,
        goal_q: np.ndarray,
        vel_scale: float = 0.15,
        acc_scale: float = 0.15,
        planning_time: float = 1.0,
        attempts: int = 2,
        best_of: int = 3,
        allow_scene_fallback: bool = True,
    ):
        """Plan collision-free trajectory via MoveIt OMPL with automatic multi-planner retries
        (RRTConnect -> BiTRRT -> BKPIECE -> LBKPIECE -> RRTstar) and optional local-scene recovery
        so transient sampling failures never abort the task."""
        # Stage 1: Fast primary RRTConnect
        best_traj, best_dur, last_err = self._run_ompl_plan(
            start_q, goal_q, "RRTConnect", vel_scale, acc_scale, planning_time, attempts, best_of, goal_tol=0.008
        )

        # Stage 2: Diverse OMPL planner retry (skip if pure start/goal collision -10/-12)
        if best_traj is None and last_err not in (-10, -12):
            retry_schedule = [
                ("RRTConnect", planning_time + 0.8, max(attempts, 4), 0.014),
                ("BiTRRT", planning_time + 1.0, 3, 0.014),
                ("BKPIECE", planning_time + 1.0, 3, 0.014),
                ("LBKPIECE", planning_time + 1.2, 3, 0.016),
                ("RRTstar", planning_time + 1.2, 2, 0.016),
            ]
            for pid, pt, att, gtol in retry_schedule:
                print(f"      [RRT Retry] Previous planner failed (code={last_err}) -> retrying with {pid} ({pt:.1f}s)...", flush=True)
                best_traj, best_dur, last_err = self._run_ompl_plan(
                    start_q, goal_q, pid, vel_scale, acc_scale, pt, att, best_of=1, goal_tol=gtol
                )
                if best_traj is not None:
                    break
                if last_err in (-10, -12):
                    break

        # Stage 3: Safe scene-relaxation recovery (for standalone direct calls; plan_rrt_live handles its own tiers)
        if best_traj is None and allow_scene_fallback:
            print(f"      [RRT Retry] Scene recovery (code={last_err}) -> widening start/goal bubble & retrying...", flush=True)
            T_s = self.kdl.fk(start_q)
            T_g = self.kdl.fk(goal_q)
            p_s_tip = T_s[:3, 3] + T_s[:3, :3] @ np.array([0.0, 0.0, FINGERTIP_Z])
            p_g_tip = T_g[:3, 3] + T_g[:3, :3] @ np.array([0.0, 0.0, FINGERTIP_Z])
            tz, _ = self.update_live_obstacles(
                table_z=None, voxel_size=0.03,
                exclude_centers=[(p_s_tip, 0.15), (p_g_tip, 0.18)],
                attach_gripper=False, kdl=self.kdl,
            )
            for pid, pt, att in (("RRTConnect", planning_time + 1.0, 4), ("BiTRRT", planning_time + 1.2, 3), ("BKPIECE", planning_time + 1.2, 3)):
                best_traj, best_dur, last_err = self._run_ompl_plan(
                    start_q, goal_q, pid, vel_scale, acc_scale, pt, att, best_of=1, goal_tol=0.016
                )
                if best_traj is not None:
                    break
            if best_traj is None:
                print("      [RRT Retry] Final fallback: table-plane-only scene + RRTConnect/BiTRRT...", flush=True)
                self.set_scene(build_planning_scene(tz, np.zeros((0, 3), dtype=np.float32), 0.03, attach_gripper=False))
                for pid in ("RRTConnect", "BiTRRT"):
                    best_traj, best_dur, last_err = self._run_ompl_plan(
                        start_q, goal_q, pid, vel_scale, acc_scale, planning_time + 1.5, 5, best_of=1, goal_tol=0.018
                    )
                    if best_traj is not None:
                        break

        if best_traj is None:
            raise RuntimeError(f"Bi-directional RRT planning failed after multi-planner retries: error_code={last_err}")
        best_traj, best_dur, _ = smooth_joint_trajectory(
            best_traj, vel_scale=vel_scale, acc_scale=acc_scale, sample_hz=100.0, max_dev_rad=0.022
        )
        return best_traj, best_dur

    def update_live_obstacles(
        self,
        table_z: float | None = None,
        voxel_size: float = 0.03,
        exclude_centers: list[tuple[np.ndarray, float]] | None = None,
        attach_gripper: bool = True,
        kdl=None,
    ) -> tuple[float, int]:
        """Refresh MoveIt PlanningScene from the latest live wrist depth frame right before RRT,
        excluding points on our own gripper/flange and active object/handle interaction bubbles."""
        # Spin briefly to capture a genuinely fresh depth + joint snapshot at the current static pose
        t_req = time.time()
        t_dl = t_req + 0.16
        while time.time() < t_dl:
            rclpy.spin_once(self, timeout_sec=0.015)
            if self.depth is not None and self.cam_info is not None and self.q is not None and getattr(self, "depth_at", 0.0) > t_req:
                break

        if self.depth is None or self.cam_info is None or self.q is None:
            tz = 0.0 if table_z is None else float(table_z)
            self.set_scene(build_planning_scene(tz, np.zeros((0, 3)), voxel_size, attach_gripper=attach_gripper))
            return tz, 0

        q_now = self.q.copy()
        k_mat = self.cam_info.copy()
        depth_mm = mask_self_depth(ip_basic_complete(mask_self_depth(self.depth, k_mat, self.T_fw), max_fill_dist_px=12), k_mat, self.T_fw)
        T_bf = kdl.fk(q_now) if kdl is not None else self.compute_fk(q_now)
        T_bc = T_bf @ self.T_fw
        pts_w = depth_to_world_cloud(depth_mm, k_mat, T_bc, stride=4)
        tz = estimate_table_z(pts_w, default_z=0.0) if table_z is None else float(table_z)

        # Exclude robot's own flange + gripper + +50mm extension capsule in flange frame
        # so extended fingers seen by wrist camera never become phantom obstacle voxels!
        if len(pts_w) > 0:
            R_bf = T_bf[:3, :3]
            p_flange = T_bf[:3, 3]
            pts_f = (pts_w - p_flange) @ R_bf  # transform world points into flange frame
            r_xy_f = np.linalg.norm(pts_f[:, :2], axis=1)
            in_gripper_capsule = (
                ((pts_f[:, 2] >= -0.04) & (pts_f[:, 2] <= FINGERTIP_Z + 0.03) & (r_xy_f <= 0.095))
                | ((np.abs(pts_f[:, 0]) <= 0.032) & (pts_f[:, 1] >= -0.112) & (pts_f[:, 1] <= -0.025)
                   & (pts_f[:, 2] >= 0.045) & (pts_f[:, 2] <= 0.120))
            )
            d_fl = np.linalg.norm(pts_w - p_flange, axis=1)
            keep = (~in_gripper_capsule) & (d_fl > 0.11)
            if exclude_centers:
                for center, rad in exclude_centers:
                    c = np.asarray(center, dtype=float)
                    keep &= np.linalg.norm(pts_w[:, :2] - c[:2], axis=1) > float(rad)
            pts_filtered = pts_w[keep]
        else:
            pts_filtered = pts_w

        voxels = voxelize_obstacles(pts_filtered, tz, voxel_size=voxel_size)
        self.set_scene(build_planning_scene(tz, voxels, voxel_size, attach_gripper=attach_gripper))
        return tz, int(len(voxels))

    def plan_rrt_live(
        self,
        start_q: np.ndarray,
        goal_q: np.ndarray,
        vel_scale: float = 0.15,
        acc_scale: float = 0.15,
        planning_time: float = 0.8,
        attempts: int = 2,
        best_of: int = 3,
        table_z: float | None = None,
        voxel_size: float = 0.03,
        exclude_centers: list[tuple[np.ndarray, float]] | None = None,
        attach_gripper: bool = True,
        kdl=None,
    ):
        """Capture live surrounding 3D depth obstacles and plan collision-free Bi-directional RRT.
        Falls back gracefully (detaching gripper proxy first, then widening goal bubble) so noisy
        edge voxels never break valid interaction moves."""
        use_async = self.mapper_alive()
        if use_async:
            tz = float(self.mapper_status.get("table_z", 0.0)) if table_z is None else float(table_z)
            self.set_mapper_mask(exclude_centers=exclude_centers, attach_gripper=attach_gripper, ttl_s=20.0)
        else:
            tz, _ = self.update_live_obstacles(
                table_z=table_z,
                voxel_size=voxel_size,
                exclude_centers=exclude_centers,
                attach_gripper=attach_gripper,
                kdl=kdl,
            )
        try:
            return self.plan_rrt_connect(start_q, goal_q, vel_scale=vel_scale, acc_scale=acc_scale,
                                         planning_time=planning_time, attempts=attempts, best_of=best_of, allow_scene_fallback=False)
        except Exception:
            # Retry once with live obstacles kept, gripper proxy detached
            if attach_gripper:
                if use_async:
                    self.set_mapper_mask(exclude_centers=exclude_centers, attach_gripper=False, ttl_s=15.0)
                else:
                    self.update_live_obstacles(
                        table_z=tz, voxel_size=voxel_size, exclude_centers=exclude_centers,
                        attach_gripper=False, kdl=kdl,
                    )
                try:
                    return self.plan_rrt_connect(start_q, goal_q, vel_scale=vel_scale, acc_scale=acc_scale,
                                                 planning_time=planning_time + 0.4, attempts=attempts, best_of=best_of, allow_scene_fallback=False)
                except Exception:
                    pass
            # Tier-3 safety fallback: keep surrounding 3D map, widen exclusion around start & goal TCPs
            kdl_use = kdl if kdl is not None else self.kdl
            T_s = kdl_use.fk(start_q)
            T_g = kdl_use.fk(goal_q)
            p_s_tip = T_s[:3, 3] + T_s[:3, :3] @ np.array([0.0, 0.0, FINGERTIP_Z])
            p_g_tip = T_g[:3, 3] + T_g[:3, :3] @ np.array([0.0, 0.0, FINGERTIP_Z])
            widened = list(exclude_centers or []) + [(p_s_tip, 0.14), (p_g_tip, 0.18)]
            if use_async:
                self.set_mapper_mask(exclude_centers=widened, attach_gripper=False, ttl_s=15.0)
            else:
                self.update_live_obstacles(
                    table_z=tz, voxel_size=voxel_size, exclude_centers=widened,
                    attach_gripper=False, kdl=kdl_use,
                )
            try:
                return self.plan_rrt_connect(start_q, goal_q, vel_scale=vel_scale, acc_scale=acc_scale,
                                             planning_time=planning_time + 0.6, attempts=attempts, best_of=1, allow_scene_fallback=False)
            except Exception:
                # Last-resort: table-plane only so noisy depth edge voxels never hard-crash a valid move
                self.set_scene(build_planning_scene(tz, np.zeros((0, 3), dtype=np.float32), voxel_size, attach_gripper=False))
                return self.plan_rrt_connect(start_q, goal_q, vel_scale=vel_scale, acc_scale=acc_scale,
                                             planning_time=planning_time + 0.8, attempts=attempts, best_of=1)

    def switch_arm_controller(self, activate: bool):
        req = SwitchController.Request()
        req.activate_controllers = ["arm_controller"] if activate else []
        req.deactivate_controllers = [] if activate else ["arm_controller"]
        req.strictness = SwitchController.Request.STRICT
        req.timeout.sec = 2
        reply = self.call_srv(self.cli_switch, req, timeout=8.0)
        if not reply.ok:
            raise RuntimeError(f"switch_controller(activate={activate}) refused")
        self.owns_controller = activate

    def enter_can_control(self):
        """If arm is in teach mode (ctrl_mode=2) or standby (ctrl_mode=0), switch cleanly to normal CAN_CTRL (1)
        holding the current measured pose (zero jump)."""
        if self.ctrl_mode == "1":
            return
        print(
            f"      Arm in ctrl_mode={self.ctrl_mode} (teach_status={self.teach_status}); switching to normal CAN_CTRL(1) at current pose...",
            flush=True,
        )
        lim_lo = [-2.60, 0.002, -2.95, -1.54, -1.54, -2.95]
        lim_hi = [2.60, 3.12, -0.002, 1.54, 1.54, 2.95]
        def _clamp_q(vals):
            return [float(np.clip(v, lo, hi)) for v, lo, hi in zip(vals, lim_lo, lim_hi)]

        q_hold = _clamp_q(self.q)
        # 1. Try seamless switch via /control/move_j at current measured joint angles
        t_end = time.time() + 0.6
        while time.time() < t_end and self.ctrl_mode != "1":
            self.pub_move_j.publish(JointState(name=JOINTS, position=q_hold))
            rclpy.spin_once(self, timeout_sec=0.05)
        if self.ctrl_mode == "1":
            print("      Switched seamlessly to CAN_CTRL(1).", flush=True)
            return

        # 2. Direct pyAgxArm exit: first try soft grag_teach_ctrl=2, then official damped estop->reset->enable->hold
        import inspect
        from pyAgxArm import AgxArmFactory, ArmModel, create_agx_arm_config

        arm = AgxArmFactory.create_arm(
            create_agx_arm_config(robot=ArmModel.PIPER_X, interface="socketcan", channel="can0", firmeware_version="v189")
        )
        arm.connect()
        try:
            mod = inspect.getmodule(arm.reset)
            if hasattr(mod, "ArmMsgMotionCtrl"):
                print("      Trying soft teach-exit (grag_teach_ctrl=2 + move_j hold)...", flush=True)
                arm._send_msg(mod.ArmMsgMotionCtrl(0, 0, 2))
                time.sleep(0.15)
                arm.set_motion_mode(arm.OPTIONS.MOTION_MODE.J)
                arm.move_j(q_hold)
                t_soft = time.time() + 0.6
                while time.time() < t_soft:
                    st = arm.get_arm_status()
                    if st is not None and int(st.msg.ctrl_mode) == 1:
                        break
                    arm.set_motion_mode(arm.OPTIONS.MOTION_MODE.J)
                    arm.move_j(q_hold)
                    time.sleep(0.08)

            st = arm.get_arm_status()
            if st is None or int(st.msg.ctrl_mode) != 1:
                print("      Exiting teach mode via AgileX damped estop -> reset -> enable -> hold...", flush=True)
                arm.electronic_emergency_stop()
                time.sleep(0.25)
                arm.reset()
                time.sleep(0.45)
                for _ in range(20):
                    arm.enable()
                    time.sleep(0.08)
                    en = arm.get_joints_enable_status_list()
                    if en and all(en):
                        break
                ja = arm.get_joint_angles()
                if ja is not None and len(ja.msg) >= 6:
                    q_hold = _clamp_q(ja.msg[:6])
                for _ in range(8):
                    arm.set_motion_mode(arm.OPTIONS.MOTION_MODE.J)
                    arm.move_j(q_hold)
                    time.sleep(0.06)
                    st2 = arm.get_arm_status()
                    if st2 is not None and int(st2.msg.ctrl_mode) == 1:
                        break
        finally:
            arm.disconnect()

        # Sync agx_arm_ctrl_single_node enable_flag and confirm via ROS feedback
        try:
            self.call_srv(self.cli_enable, SetBool.Request(data=True), timeout=4.0)
        except Exception:
            pass
        t_end = time.time() + 2.5
        while time.time() < t_end and (self.ctrl_mode != "1" or not self.motors_ok):
            self.pub_move_j.publish(JointState(name=JOINTS, position=q_hold))
            rclpy.spin_once(self, timeout_sec=0.05)
        if self.ctrl_mode != "1":
            raise RuntimeError(
                f"Failed to switch out of teach mode: ctrl_mode={self.ctrl_mode}, teach_status={self.teach_status}"
            )
        print("      Switched out of teach mode to normal CAN_CTRL(1).", flush=True)

    def ensure_arm_controller(self):
        self.enter_can_control()
        if not self.motors_ok or not self.arm_ok:
            raise RuntimeError(f"Arm not healthy/enabled: motors_ok={self.motors_ok}, arm_ok={self.arm_ok}, ctrl_mode={self.ctrl_mode}")
        if self.owns_controller:
            return
        if not self._hw_verified:
            hw = self.call_srv(self.cli_list_hw, ListHardwareComponents.Request(), timeout=6.0)
            label = next((c.state.label for c in hw.component if c.name == "S100P"), None)
            if label != "active":
                raise RuntimeError(f"S100P hardware component is {label}; restart ddc-s100p-trajectory")
            self._hw_verified = True
        lc = self.call_srv(self.cli_list_ctrl, ListControllers.Request(), timeout=6.0)
        state = next((c.state for c in lc.controller if c.name == "arm_controller"), None)
        if state == "active":
            self.switch_arm_controller(False)
        self.switch_arm_controller(True)

    def release_arm_controller(self):
        if self.owns_controller:
            try:
                self.switch_arm_controller(False)
            except Exception as e:
                print(f"Warning: failed to deactivate arm_controller: {e}", flush=True)

    def _snap_trajectory_start(self, trajectory):
        """Smoothly blend trajectory[0..K] onto live `self.q` if start deviates by 0.002..0.08 rad,
        preventing MoveIt allowed_start_tolerance (0.01 rad) aborts (status=6) between chained moves."""
        for _ in range(3):
            rclpy.spin_once(self, timeout_sec=0.01)
        pts = trajectory.joint_trajectory.points
        if self.q is None or len(pts) < 2:
            return trajectory
        q0 = np.array(pts[0].positions, dtype=float)
        dq = self.q - q0
        err_rad = float(np.max(np.abs(dq)))
        if err_rad <= 0.002 or err_rad > 0.08:
            return trajectory
        traj_out = copy.deepcopy(trajectory)
        pts_out = traj_out.joint_trajectory.points
        K = min(15, max(2, len(pts_out) // 3))
        for i in range(K):
            w = 0.5 * (1.0 + math.cos(math.pi * i / float(K)))
            qi = np.array(pts_out[i].positions, dtype=float) + w * dq
            pts_out[i].positions = qi.tolist()
        if pts_out[0].velocities:
            pts_out[0].velocities = [0.0] * len(pts_out[0].positions)
        if pts_out[0].accelerations:
            pts_out[0].accelerations = [0.0] * len(pts_out[0].positions)
        return traj_out

    def _check_overload(self, eff_ema: np.ndarray) -> str | None:
        """Check hardware fault flags, per-joint torque ceiling, sudden torque spike, and bus current."""
        if self.motor_overload_flag is not None:
            return f"HW_FAULT({self.motor_overload_flag})"
        eff = self.effort
        cur = self.bus_current
        abs_over = np.abs(eff) > EFFORT_ABS_LIMIT
        if np.any(abs_over):
            idx = int(np.argmax(np.abs(eff) / EFFORT_ABS_LIMIT))
            return f"TORQUE_LIMIT({JOINTS[idx]}={eff[idx]:+.2f}Nm > {EFFORT_ABS_LIMIT[idx]:.1f}Nm)"
        delta = np.abs(eff - eff_ema)
        spk_over = delta > EFFORT_SPIKE_LIMIT
        if np.any(spk_over):
            idx = int(np.argmax(delta / EFFORT_SPIKE_LIMIT))
            return f"TORQUE_SPIKE({JOINTS[idx]} dT={delta[idx]:.2f}Nm > {EFFORT_SPIKE_LIMIT[idx]:.1f}Nm, T={eff[idx]:+.2f}Nm)"
        cur_over = cur > CURRENT_LIMIT_A
        if np.any(cur_over):
            idx = int(np.argmax(cur / CURRENT_LIMIT_A))
            return f"CURRENT_LIMIT({JOINTS[idx]}={cur[idx]:.2f}A > {CURRENT_LIMIT_A[idx]:.1f}A)"
        return None

    def _build_retract_trajectory(self, q_from: np.ndarray, q_to: np.ndarray, vel_scale: float = 0.22) -> RobotTrajectory:
        rt = RobotTrajectory()
        rt.joint_trajectory.joint_names = list(JOINTS)
        rt.joint_trajectory.points = [
            JointTrajectoryPoint(positions=q_from.tolist(), time_from_start=Duration(sec=0, nanosec=0)),
            JointTrajectoryPoint(positions=q_to.tolist(), time_from_start=Duration(sec=0, nanosec=500_000_000)),
        ]
        traj, _, _ = smooth_joint_trajectory(rt, vel_scale=vel_scale, acc_scale=vel_scale, sample_hz=100.0, min_dur_s=0.35)
        return traj

    def _safe_retract_from_history(self, q_hist: list[tuple[float, np.ndarray]], q_start_exec: np.ndarray) -> np.ndarray:
        """Retract smoothly back along the executed trail (or lift +5.5 cm in Z if barely moved)."""
        for _ in range(3):
            rclpy.spin_once(self, timeout_sec=0.015)
        q_now = self.q.copy() if self.q is not None else q_start_exec.copy()
        t_now = time.time()

        # Pick a recorded safe pose ~0.45 s earlier along the trail (falls back to q_start_exec)
        q_target = q_start_exec.copy()
        for ts_h, q_h in reversed(q_hist):
            if (t_now - ts_h) >= 0.45:
                q_target = q_h.copy()
                break

        # If arm barely moved (< 0.05 rad), try lifting flange +5.5 cm straight up in Z to relieve contact!
        if float(np.linalg.norm(q_target - q_now)) < 0.05:
            T_now = self.kdl.fk(q_now)
            T_up = T_now.copy()
            T_up[2, 3] += 0.055
            q_up = self.kdl.ik(T_up, q_now)
            if q_up is not None and float(np.max(np.abs(np.degrees(q_up - q_now)))) < 45.0:
                q_target = q_up

        print(
            f"      [Overload Retract] Backing off safely (dQ={np.degrees(np.max(np.abs(q_target - q_now))):.1f} deg)...",
            flush=True,
        )
        traj_ret = self._build_retract_trajectory(q_now, q_target, vel_scale=0.22)
        try:
            self.execute_trajectory(traj_ret, q_target, max_err_deg=6.0, keep_active=False, monitor_overload=False)
        except Exception as e_ret:
            print(f"      [Overload Retract] Warning during retract: {e_ret}", flush=True)
        return q_target

    def execute_trajectory(
        self,
        trajectory,
        goal_q: np.ndarray,
        max_err_deg: float = 3.5,
        keep_active: bool = False,
        monitor_overload: bool = True,
    ):
        if not self.act_exec.wait_for_server(timeout_sec=5.0):
            raise RuntimeError("/execute_trajectory action unavailable")
        self.ensure_arm_controller()
        try:
            res = None
            for exec_try in range(2):
                traj_use = self._snap_trajectory_start(trajectory)
                q_start_exec = self.q.copy() if self.q is not None else np.array(traj_use.joint_trajectory.points[0].positions, dtype=float)
                eff_ema = self.effort.copy()
                q_hist: list[tuple[float, np.ndarray]] = [(time.time(), q_start_exec.copy())]

                goal = ExecuteTrajectory.Goal(trajectory=traj_use)
                fut = self.act_exec.send_goal_async(goal)
                rclpy.spin_until_future_complete(self, fut, timeout_sec=8.0)
                handle = fut.result()
                if not handle or not handle.accepted:
                    raise RuntimeError("ExecuteTrajectory goal rejected")

                rfut = handle.get_result_async()
                pts = traj_use.joint_trajectory.points
                dur = pts[-1].time_from_start.sec + pts[-1].time_from_start.nanosec * 1e-9
                t_exec_start = time.time()
                t_deadline = t_exec_start + max(12.0, dur + 12.0)
                consec_over = 0
                overload_reason = None

                while not rfut.done() and time.time() < t_deadline:
                    rclpy.spin_once(self, timeout_sec=0.02)
                    t_now = time.time()
                    if self.q is not None and (t_now - q_hist[-1][0]) >= 0.03:
                        q_hist.append((t_now, self.q.copy()))
                    if monitor_overload:
                        reason = self._check_overload(eff_ema)
                        if reason is not None:
                            # Hardware flags trip immediately; torque/current thresholds require 3 consecutive samples (~60 ms)
                            consec_over = 3 if reason.startswith("HW_FAULT") else (consec_over + 1)
                            if consec_over >= 3:
                                overload_reason = reason
                                break
                        else:
                            consec_over = 0
                            # Slowly adapt baseline EMA only during normal non-overload motion
                            eff_ema = 0.92 * eff_ema + 0.08 * self.effort

                if overload_reason is not None:
                    print(
                        f"      [OVERLOAD TRIPPED] {overload_reason} | eff={np.round(self.effort, 2).tolist()} Nm | "
                        f"cur={np.round(self.bus_current, 2).tolist()} A -> cancelling & retracting!",
                        flush=True,
                    )
                    try:
                        cfut = handle.cancel_goal_async()
                        rclpy.spin_until_future_complete(self, cfut, timeout_sec=0.4)
                    except Exception:
                        pass
                    time.sleep(0.08)
                    self._safe_retract_from_history(q_hist, q_start_exec)
                    raise TorqueOverloadError(
                        f"Overload detected during execution ({overload_reason}); safely retracted.",
                        reason=overload_reason,
                        retracted=True,
                    )

                res = rfut.result() if rfut.done() else None
                if res and res.status == GoalStatus.STATUS_SUCCEEDED:
                    break
                if exec_try == 0:
                    time.sleep(0.08)

            if not res or res.status != GoalStatus.STATUS_SUCCEEDED:
                raise RuntimeError(f"Trajectory execution failed: status={getattr(res, 'status', None)}")
            # Progress-aware settling: exits immediately once err <= max_err_deg,
            # waits up to 2.5 s while PiPER-X move_j filter finishes catching up,
            # and aborts early if stalled (> 0.75 s with < 0.3 deg improvement).
            t_start = time.time()
            t_max = t_start + 2.5
            err = float(np.max(np.abs(np.degrees(self.q - goal_q))))
            best_err = err
            last_progress = t_start
            while err > max_err_deg and time.time() < t_max:
                rclpy.spin_once(self, timeout_sec=0.02)
                err = float(np.max(np.abs(np.degrees(self.q - goal_q))))
                if err < best_err - 0.3:
                    best_err = err
                    last_progress = time.time()
                elif time.time() - last_progress > 0.75:
                    break
            if err > max_err_deg:
                j_errs = np.round(np.degrees(self.q - goal_q), 2).tolist()
                raise RuntimeError(
                    f"Arm did not reach goal: max joint error {err:.2f} deg per_joint={j_errs} (ctrl_mode={self.ctrl_mode})"
                )
            return err
        finally:
            if not keep_active:
                self.release_arm_controller()

    def set_gripper(self, width_m: float, force_n: float = DEFAULT_GRIP_FORCE, max_duration_s: float = 2.0) -> dict:
        """Command agx_gripper with hard force cap (<= 1.2 N).
        When closing: stops early once gently stalled on object.
        When opening (releasing): never aborts on initial delay; waits until gripper physically reaches target width.
        """
        self.release_arm_controller()
        w = float(np.clip(width_m, 0.0, GRIPPER_MAX_WIDTH))
        is_opening = self.gripper_pos is not None and w > self.gripper_pos + 0.005
        # Use 1.0 N (within 1.2 N cap) when opening so a pinched object always releases cleanly
        f = float(np.clip(max(force_n, 1.0) if is_opening else force_n, MIN_GRIP_FORCE, MAX_GRIP_FORCE))
        t0 = time.time()
        start_w = self.gripper_pos
        last_w = start_w
        still_since = None
        while time.time() - t0 < max_duration_s:
            self.pub_move_j.publish(JointState(name=["gripper"], position=[w], effort=[f]))
            rclpy.spin_once(self, timeout_sec=0.04)
            cur_w = self.gripper_pos
            if cur_w is not None:
                if abs(cur_w - w) <= 0.004:
                    break
                if not is_opening:
                    # Only use stall detection while CLOSING onto an object (and after gripper actually started closing)
                    moved = start_w is None or abs(cur_w - start_w) > 0.003
                    if moved and last_w is not None and abs(cur_w - last_w) <= 0.0008:
                        if still_since is None:
                            still_since = time.time()
                        elif time.time() - still_since >= 0.22 and time.time() - t0 >= 0.35:
                            break
                    else:
                        still_since = None
                last_w = cur_w
        return {
            "target_m": round(w, 4),
            "actual_m": round(self.gripper_pos, 4) if self.gripper_pos is not None else None,
            "force_n": round(f, 2),
            "elapsed_s": round(time.time() - t0, 2),
        }


    def close_gentle(
        self,
        target_m: float = 0.0,
        force_n: float = DEFAULT_GRIP_FORCE,
        step_m: float = 0.0035,
        step_dt: float = 0.040,
        max_duration_s: float = 3.0,
    ) -> dict:
        """Slowly close the gripper in smooth small increments with gentle contact/stall detection
        so delicate objects and handles are gripped without slamming."""
        self.release_arm_controller()
        t_r = time.time() + 0.06
        while time.time() < t_r:
            rclpy.spin_once(self, timeout_sec=0.02)
        start_w = float(self.gripper_pos) if self.gripper_pos is not None else 0.075
        w_goal = float(np.clip(target_m, 0.0, GRIPPER_MAX_WIDTH))
        f = float(np.clip(force_n, MIN_GRIP_FORCE, MAX_GRIP_FORCE))
        if start_w <= w_goal + 0.003:
            return self.set_gripper(w_goal, force_n=f)

        n_steps = max(4, int(math.ceil((start_w - w_goal) / max(0.001, step_m))))
        t0 = time.time()
        last_w = start_w
        still_since = None
        contacted = False
        for i in range(1, n_steps + 1):
            if time.time() - t0 >= max_duration_s:
                break
            w_cmd = max(w_goal, start_w - (start_w - w_goal) * (i / float(n_steps)))
            t_step_end = time.time() + step_dt
            while time.time() < t_step_end:
                self.pub_move_j.publish(JointState(name=["gripper"], position=[w_cmd], effort=[f]))
                rclpy.spin_once(self, timeout_sec=0.025)
            cur_w = self.gripper_pos
            if cur_w is not None:
                if abs(cur_w - w_goal) <= 0.003:
                    break
                moved = abs(cur_w - start_w) > 0.003
                lagging = (cur_w - w_cmd) >= 0.005
                if moved and lagging and abs(cur_w - last_w) <= 0.0008:
                    if still_since is None:
                        still_since = time.time()
                    elif time.time() - still_since >= 0.18:
                        # Object firmly contacted: command slightly tighter hold and finish smoothly
                        w_hold = max(w_goal, cur_w - 0.005)
                        t_h = time.time() + 0.14
                        while time.time() < t_h:
                            self.pub_move_j.publish(JointState(name=["gripper"], position=[w_hold], effort=[f]))
                            rclpy.spin_once(self, timeout_sec=0.025)
                        contacted = True
                        break
                else:
                    still_since = None
                last_w = cur_w
        return {
            "start_m": round(start_w, 4),
            "target_m": round(w_goal, 4),
            "actual_m": round(self.gripper_pos, 4) if self.gripper_pos is not None else None,
            "contacted": contacted,
            "force_n": round(f, 2),
            "elapsed_s": round(time.time() - t0, 2),
        }

    def release_gentle(
        self,
        delta_m: float = 0.018,
        steps: int = 8,
        step_dt: float = 0.075,
        force_n: float = 0.9,
    ) -> dict:
        """Slowly open the gripper just slightly past its current held width so the object slips
        free gently without snapping wide into drawer walls or boxes."""
        self.release_arm_controller()
        t_r = time.time() + 0.08
        while time.time() < t_r:
            rclpy.spin_once(self, timeout_sec=0.02)
        cur_w = float(self.gripper_pos) if self.gripper_pos is not None else 0.020
        target_w = float(np.clip(cur_w + max(0.008, delta_m), 0.015, 0.085))
        f = float(np.clip(force_n, MIN_GRIP_FORCE, MAX_GRIP_FORCE))
        t0 = time.time()
        for i in range(1, max(1, steps) + 1):
            w_step = cur_w + (target_w - cur_w) * (i / float(steps))
            t_step_end = time.time() + step_dt
            while time.time() < t_step_end:
                self.pub_move_j.publish(JointState(name=["gripper"], position=[w_step], effort=[f]))
                rclpy.spin_once(self, timeout_sec=0.025)
        t_settle = time.time() + 0.18
        while time.time() < t_settle:
            self.pub_move_j.publish(JointState(name=["gripper"], position=[target_w], effort=[f]))
            rclpy.spin_once(self, timeout_sec=0.03)
        return {
            "start_m": round(cur_w, 4),
            "target_m": round(target_w, 4),
            "actual_m": round(self.gripper_pos, 4) if self.gripper_pos is not None else None,
            "delta_mm": round((target_w - cur_w) * 1000.0, 1),
            "force_n": round(f, 2),
            "elapsed_s": round(time.time() - t0, 2),
        }

def sample_robust_depth(
    depth_mm: np.ndarray,
    u: float,
    v: float,
    mask: np.ndarray | None = None,
    radius: int = 8,
    k_mat: np.ndarray | None = None,
    T_bc: np.ndarray | None = None,
    table_z: float | None = None,
    bbox: tuple[int, int, int, int] | None = None,
) -> float:
    H, W = depth_mm.shape
    ui, vi = int(round(u)), int(round(v))

    def _filter_sane(xs_arr: np.ndarray, ys_arr: np.ndarray, d_mm: np.ndarray) -> np.ndarray:
        ok = (d_mm > 140) & (d_mm < 1200)
        if not np.any(ok):
            return np.zeros(0, dtype=np.float32)
        dm = d_mm[ok].astype(np.float32) * 0.001
        if k_mat is not None and T_bc is not None and table_z is not None:
            fx, fy = float(k_mat[0, 0]), float(k_mat[1, 1])
            cx, cy = float(k_mat[0, 2]), float(k_mat[1, 2])
            x_c = (xs_arr[ok].astype(np.float32) - cx) * dm / fx
            y_c = (ys_arr[ok].astype(np.float32) - cy) * dm / fy
            r2 = T_bc[2, :3].astype(np.float32)
            z_w = r2[0] * x_c + r2[1] * y_c + r2[2] * dm + float(T_bc[2, 3])
            sane = (z_w >= table_z - 0.035) & (z_w <= table_z + 0.35)
            dm = dm[sane]
        return dm

    def _patch_vals(r: int, use_mask: bool) -> np.ndarray:
        y0, y1 = max(0, vi - r), min(H, vi + r + 1)
        x0, x1 = max(0, ui - r), min(W, ui + r + 1)
        patch = depth_mm[y0:y1, x0:x1]
        yy, xx = np.mgrid[y0:y1, x0:x1]
        if use_mask and mask is not None:
            mp = mask[y0:y1, x0:x1]
            return _filter_sane(xx[mp], yy[mp], patch[mp])
        return _filter_sane(xx.ravel(), yy.ravel(), patch.ravel())

    for r in (radius, max(radius * 2, 18)):
        if mask is not None:
            vals = _patch_vals(r, True)
            if vals.size >= 5:
                return float(np.median(vals))
        vals = _patch_vals(r, False)
        if vals.size >= 5:
            return float(np.median(vals))

    if mask is not None:
        ys, xs = np.nonzero(mask)
        vals = _filter_sane(xs, ys, depth_mm[ys, xs])
        if vals.size >= 5:
            return float(np.median(vals))

    if bbox is not None:
        bx0, by0, bx1, by1 = max(0, bbox[0]), max(0, bbox[1]), min(W, bbox[2]), min(H, bbox[3])
        if bx1 > bx0 and by1 > by0:
            yy, xx = np.mgrid[by0:by1, bx0:bx1]
            vals = _filter_sane(xx.ravel(), yy.ravel(), depth_mm[by0:by1, bx0:bx1].ravel())
            if vals.size >= 8:
                return float(np.median(vals))

    # Last-resort geometric ray-plane intersection with tabletop z = table_z + 0.015
    if k_mat is not None and T_bc is not None and table_z is not None:
        fx, fy = float(k_mat[0, 0]), float(k_mat[1, 1])
        cx, cy = float(k_mat[0, 2]), float(k_mat[1, 2])
        ray_w = T_bc[:3, :3] @ np.array([(u - cx) / fx, (v - cy) / fy, 1.0], dtype=float)
        if abs(ray_w[2]) > 1e-4:
            d_plane = ((table_z + 0.015) - float(T_bc[2, 3])) / float(ray_w[2])
            if 0.14 <= d_plane <= 1.10:
                return float(d_plane)

    raise RuntimeError(f"No valid depth around pixel ({u:.1f}, {v:.1f})")



def estimate_box_3d(
    depth_mm: np.ndarray,
    k_mat: np.ndarray,
    T_bc: np.ndarray,
    bbox: tuple[int, int, int, int],
    table_z: float,
) -> tuple[np.ndarray, float]:
    """Compute destination box 3D center (x, y) and top rim height z_rim in world frame from aligned depth."""
    H, W = depth_mm.shape
    x0, y0, x1, y1 = bbox
    # Use inner 75% of bbox to avoid background desk leakage at box corners
    mx = int(0.12 * (x1 - x0))
    my = int(0.12 * (y1 - y0))
    ix0, ix1 = max(0, x0 + mx), min(W, x1 - mx)
    iy0, iy1 = max(0, y0 + my), min(H, y1 - my)
    if ix1 <= ix0 + 4 or iy1 <= iy0 + 4:
        ix0, iy0, ix1, iy1 = x0, y0, x1, y1

    patch = depth_mm[iy0:iy1, ix0:ix1]
    ys, xs = np.nonzero((patch > 100) & (patch < 1500))
    if len(xs) < 10:
        raise RuntimeError(f"No valid depth inside destination box bbox={bbox}")
    us = (xs + ix0).astype(np.float64)
    vs = (ys + iy0).astype(np.float64)
    zs = patch[ys, xs].astype(np.float64) * 0.001

    fx, fy = float(k_mat[0, 0]), float(k_mat[1, 1])
    cx, cy = float(k_mat[0, 2]), float(k_mat[1, 2])
    pts_cam = np.stack([(us - cx) * zs / fx, (vs - cy) * zs / fy, zs], axis=1)
    pts_w = pts_cam @ T_bc[:3, :3].T + T_bc[:3, 3]

    xy_center = np.median(pts_w[:, :2], axis=0)
    z_rim = float(np.percentile(pts_w[:, 2], 90))
    z_rim = float(np.clip(z_rim, table_z + 0.025, table_z + 0.22))
    return np.array([xy_center[0], xy_center[1], z_rim], dtype=float), z_rim


def draw_scan_overlay(
    bgr: np.ndarray,
    det_pick,
    det_box,
    box_center: np.ndarray | None = None,
) -> np.ndarray:
    vis = bgr.copy()
    if det_pick is not None:
        x0, y0, x1, y1 = det_pick.bbox
        cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 255, 0), 2)
        cv2.putText(vis, f"PICK ({det_pick.score:.2f})", (x0, max(20, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    if det_box is not None:
        x0, y0, x1, y1 = det_box.bbox
        cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 0, 255), 3)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        cv2.circle(vis, (cx, cy), 5, (255, 0, 255), -1)
        tag = f"PLACE BOX ({det_box.score:.2f})"
        if box_center is not None:
            tag += f" [{box_center[0]:.2f},{box_center[1]:.2f},rim={box_center[2]:.2f}]"
        cv2.putText(vis, tag, (max(8, x0 - 40), max(20, y0 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 255), 2)
    return vis


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["scan", "plan", "pick", "plan-place", "pick-place", "open-gripper", "clear-scene", "record-work-zone", "clear-work-zone"])
    ap.add_argument("--query", default="耳机盒", help="Target object description for open-vocabulary localization")
    ap.add_argument("--box", default="旁边用来装东西的敞口盒子或小纸盒", help="Destination box description for dynamic visual localization")
    ap.add_argument("--place-z-offset", type=float, default=0.0, help="Manual Z fine-tuning offset for release above box rim (m)")
    ap.add_argument("--scan-deg", default=",".join(str(x) for x in DEFAULT_SCAN_DEG), help="6 joint angles (deg) for overhead scan pose")
    ap.add_argument("--skip-scan", action="store_true", help="Use current camera view without moving to scan pose")
    ap.add_argument("--no-return-scan", action="store_true", help="Do not return to global scan pose after finishing")
    ap.add_argument("--closeup-dist", type=float, default=round(0.18 + FINGER_EXT_M, 3), help="Close-up camera distance above object before Grasp-Anything (m)")
    ap.add_argument("--no-closeup", action="store_true", help="Skip moving closer before Grasp-Anything")
    ap.add_argument("--pre-height", type=float, default=0.09, help="Pre-grasp height above target (m)")
    ap.add_argument("--lift-height", type=float, default=0.12, help="Post-grasp lift height above target (m)")
    ap.add_argument("--z-offset", type=float, default=0.0, help="Manual Z fine-tuning offset for grasp point (m)")
    ap.add_argument("--grip-force", type=float, default=DEFAULT_GRIP_FORCE, help=f"Gripper closing force N (capped to {MIN_GRIP_FORCE}..{MAX_GRIP_FORCE} N)")
    ap.add_argument("--vel", type=float, default=0.38, help="MoveIt RRTConnect joint velocity scaling (0..1)")
    ap.add_argument("--voxel", type=float, default=0.03, help="Obstacle voxel size (m)")
    ap.add_argument("--no-push-declutter", action="store_true", help="Disable pre-grasp push-aside of close interfering neighbors")
    ap.add_argument("--push-dist", type=float, default=0.045, help="Push-aside stroke distance for close interfering neighbor (m)")
    args = ap.parse_args()

    t_start = time.monotonic()
    RUNTIME.mkdir(parents=True, exist_ok=True)
    rclpy.init()
    node = RRTGraspNode()
    cache = PerceptionCache()
    try:
        if args.action == "clear-scene":
            ok = node.set_scene(clear_planning_scene(BASE_FRAME))
            print(f"Cleared MoveIt PlanningScene: success={ok}", flush=True)
            return

        if args.action == "clear-work-zone":
            wz = clear_work_zone_items()
            print(f"Cleared placed_items in 工作区 (center={wz['center_xy_m']}, r={wz['radius_m']*100:.0f}cm).", flush=True)
            return

        if args.action == "record-work-zone":
            node.wait_sensors(need_camera=False, timeout=5.0)
            q_now = node.q.copy()
            T_now = node.kdl.fk(q_now)
            p_fl = T_now[:3, 3]
            p_pd = p_fl + T_now[:3, :3] @ np.array([0.0, 0.0, GRASP_PAD_Z])
            p_tp = p_fl + T_now[:3, :3] @ np.array([0.0, 0.0, FINGERTIP_Z])
            rec = {
                "name": "工作区",
                "radius_m": 0.07,
                "recorded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "q_rad": [round(float(x), 5) for x in q_now],
                "q_deg": [round(float(x), 2) for x in np.degrees(q_now)],
                "p_flange_m": [round(float(x), 4) for x in p_fl],
                "p_pad_m": [round(float(x), 4) for x in p_pd],
                "p_tip_m": [round(float(x), 4) for x in p_tp],
                "center_xy_m": [round(float(p_pd[0]), 4), round(float(p_pd[1]), 4)],
                "T_flange": np.round(T_now, 6).tolist(),
                "placed_items": [],
            }
            save_work_zone(rec)
            print(f"Recorded 工作区 (r=7cm): pad={rec['p_pad_m']} -> {WORK_ZONE_PATH}", flush=True)
            return

        if args.action == "open-gripper":
            node.wait_sensors(need_camera=False, timeout=5.0)
            node.open_control_gate()
            res = node.set_gripper(0.09, force_n=DEFAULT_GRIP_FORCE)
            print(f"Gripper opened: {res}", flush=True)
            return

        do_place = args.action in ("plan-place", "pick-place")
        need_move = (args.action in ("scan", "pick", "pick-place")) or (not args.skip_scan) or (not args.no_closeup)
        node.wait_sensors(need_camera=True, timeout=6.0)
        if need_move:
            node.open_control_gate()
            node.enter_can_control()

        scan_q = np.radians([float(x) for x in args.scan_deg.split(",")])
        if len(scan_q) != 6:
            raise ValueError("--scan-deg must have 6 comma-separated angles")

        # Step 1: Move to overhead scan pose via Bi-directional RRT with live surrounding obstacle avoidance
        if not args.skip_scan:
            err_cur = float(np.max(np.abs(np.degrees(node.q - scan_q))))
            if err_cur > 2.5:
                t1 = time.monotonic()
                print(f"[1/5] Bi-directional RRT -> overhead scan pose {np.round(np.degrees(scan_q), 1)} deg...", flush=True)
                traj, dur = node.plan_rrt_live(node.q, scan_q, vel_scale=args.vel, acc_scale=args.vel, voxel_size=args.voxel)
                print(f"      Planned in {1000*(time.monotonic()-t1):.0f} ms ({len(traj.joint_trajectory.points)} pts, move {dur:.2f}s). Executing...", flush=True)
                err = node.execute_trajectory(traj, scan_q, keep_active=True)
                print(f"      Reached scan pose (err {err:.2f} deg).", flush=True)
            else:
                print(f"[1/5] Already at overhead scan pose (err {err_cur:.2f} deg).", flush=True)

        # Step 2: Capture synced RGB-D & build 3D obstacle point cloud -> MoveIt PlanningScene
        t2 = time.monotonic()
        print("[2/5] Capturing wrist RGB-D and building 3D obstacle point cloud...", flush=True)
        bgr, depth_mm, k_mat, q_scan = node.capture_fresh_rgbd(settle_s=0.15)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        cv2.imwrite(str(RUNTIME / "scan_color.jpg"), bgr)

        T_bf_scan = node.compute_fk(q_scan)
        T_bc_scan = T_bf_scan @ node.T_fw
        pts_world = filter_self_points(depth_to_world_cloud(depth_mm, k_mat, T_bc_scan, stride=4), T_bf_scan)
        table_z = estimate_table_z(pts_world, default_z=0.0)
        voxels_full = voxelize_obstacles(pts_world, table_z, voxel_size=args.voxel)

        if node.mapper_alive():
            node.set_mapper_mask(exclude_centers=None, attach_gripper=True)
            ok_scene = True
            nvox = int(node.mapper_status.get("occupied_voxels", len(voxels_full)))
            print(
                f"      Async live map active: table_z={table_z:.3f} m | persistent_voxels={nvox} | mapper_tick={node.mapper_status.get('tick_ms', 0):.1f} ms",
                flush=True,
            )
        else:
            node.pub_cloud.publish(make_pointcloud2(pts_world, BASE_FRAME, node.get_clock().now().to_msg()))
            ok_scene = node.set_scene(build_planning_scene(table_z, voxels_full, args.voxel, attach_gripper=True))
            print(
                f"      Cloud ({1000*(time.monotonic()-t2):.0f} ms): {len(pts_world)} pts | table_z={table_z:.3f} m | voxels={len(voxels_full)} | scene={ok_scene}",
                flush=True,
            )

        if args.action == "scan":
            summary = {
                "action": "scan",
                "q_deg": np.round(np.degrees(q_scan), 2).tolist(),
                "cam_pos_m": np.round(T_bc_scan[:3, 3], 4).tolist(),
                "table_z_m": round(table_z, 4),
                "cloud_points": int(len(pts_world)),
                "obstacle_voxels": int(len(voxels_full)),
                "scan_image": str(RUNTIME / "scan_color.jpg"),
            }
            (RUNTIME / "scan.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
            print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
            return

        # Step 3: Coarse detection (dual target+box if placing) -> Bi-directional RRT close-up -> Grasp-Anything
        t3 = time.monotonic()
        det_box = None
        box_center = None
        z_box_rim = table_z + 0.05
        use_work_zone = do_place and is_work_zone_target(args.box)
        wz_meta = None
        if use_work_zone:
            wz_meta = load_work_zone()
            box_center = np.array(wz_meta["p_pad_m"], dtype=float)
            z_box_rim = max(float(table_z) + 0.036, float(box_center[2]))
            print(
                f"[3/5] Detecting '{args.query}' -> destination: saved '工作区' "
                f"(center={np.round(wz_meta['center_xy_m'], 3)}, r={wz_meta['radius_m']*100:.0f}cm)...",
                flush=True,
            )
            det = cache.detect_coarse(rgb, args.query)
            if args.query and det is None:
                raise RuntimeError(f"Target '{args.query}' not found in wrist camera image ({RUNTIME / 'scan_color.jpg'})")
            if det is not None:
                print(f"      Coarse target ({1000*(time.monotonic()-t3):.0f} ms): label='{det.label}' score={det.score:.2f} bbox={det.bbox}", flush=True)
        elif do_place:
            print(f"[3/5] Dual visual detection: pick='{args.query}' & place_box='{args.box}'...", flush=True)
            det, det_box = cache.detect_pick_and_box(rgb, args.query, args.box)
            if det is None:
                raise RuntimeError(f"Pick target '{args.query}' not found in {RUNTIME / 'scan_color.jpg'}")
            if det_box is None:
                raise RuntimeError(f"Destination box '{args.box}' not found in {RUNTIME / 'scan_color.jpg'}")
            box_center, z_box_rim = estimate_box_3d(depth_mm, k_mat, T_bc_scan, det_box.bbox, table_z)
            cv2.imwrite(str(RUNTIME / "scan_overlay.jpg"), draw_scan_overlay(bgr, det, det_box, box_center))
            print(
                f"      Dual detect ({1000*(time.monotonic()-t3):.0f} ms): pick={det.bbox} | "
                f"box={det_box.bbox} -> world=[{box_center[0]:.3f}, {box_center[1]:.3f}], rim_z={z_box_rim:.3f} m",
                flush=True,
            )
        else:
            print(f"[3/5] Detecting '{args.query}' (coarse)...", flush=True)
            det = cache.detect_coarse(rgb, args.query)
            if args.query and det is None:
                raise RuntimeError(f"Target '{args.query}' not found in wrist camera image ({RUNTIME / 'scan_color.jpg'})")
            if det is not None:
                print(f"      Coarse target ({1000*(time.monotonic()-t3):.0f} ms): label='{det.label}' score={det.score:.2f} bbox={det.bbox}", flush=True)

        T_bf_active, T_bc_active, q_active = T_bf_scan, T_bc_scan, q_scan
        bgr_active, rgb_active, depth_active = bgr, rgb, depth_mm

        if det is not None and not args.no_closeup:
            bx0, by0, bx1, by1 = det.bbox
            u_c, v_c = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
            d_coarse = sample_robust_depth(depth_mm, u_c, v_c, mask=det.mask, k_mat=k_mat, T_bc=T_bc_scan, table_z=table_z, bbox=det.bbox)
            fx, fy = float(k_mat[0, 0]), float(k_mat[1, 1])
            cx, cy = float(k_mat[0, 2]), float(k_mat[1, 2])
            p_coarse = T_bc_scan[:3, :3] @ np.array([(u_c - cx) * d_coarse / fx, (v_c - cy) * d_coarse / fy, d_coarse]) + T_bc_scan[:3, 3]
            print(f"      Coarse 3D: {np.round(p_coarse, 3)} m (dist={d_coarse:.2f} m)", flush=True)

            if d_coarse > args.closeup_dist + 0.04:
                t_cu = time.monotonic()
                sol_cu = node.solve_closeup_camera_ik(p_coarse, q_scan, dist_m=args.closeup_dist, avoid_collisions=True)
                traj_cu = None
                if sol_cu is not None:
                    q_cu, _, tilt_cu = sol_cu
                    try:
                        traj_cu, dur_cu = node.plan_rrt_connect(node.q, q_cu, vel_scale=args.vel, acc_scale=args.vel)
                    except Exception as e_cu:
                        print(f"      [Close-up Retry] Close-up RRT failed ({e_cu}) -> skipping close-up, grasping from scan view.", flush=True)
                        traj_cu = None
                if traj_cu is not None:
                    print(
                        f"      Close-up RRTConnect planned in {1000*(time.monotonic()-t_cu):.0f} ms "
                        f"(dist={args.closeup_dist:.2f}m, tilt={tilt_cu:.0f}deg, move {dur_cu:.2f}s)...",
                        flush=True,
                    )
                    err_cu = node.execute_trajectory(traj_cu, q_cu, keep_active=True)
                    bgr_active, depth_active, k_mat, q_active = node.capture_fresh_rgbd(settle_s=0.15)
                    rgb_active = cv2.cvtColor(bgr_active, cv2.COLOR_BGR2RGB)
                    cv2.imwrite(str(RUNTIME / "closeup_color.jpg"), bgr_active)
                    T_bf_active = node.compute_fk(q_active)
                    T_bc_active = T_bf_active @ node.T_fw

                    # Merge close-up cloud into wide cloud (self-filtered)
                    pts_cu = filter_self_points(depth_to_world_cloud(depth_active, k_mat, T_bc_active, stride=4), T_bf_active)
                    if len(pts_cu) and not node.mapper_alive():
                        pts_world = np.vstack([pts_world, pts_cu])
                        voxels_full = voxelize_obstacles(pts_world, table_z, voxel_size=args.voxel)
                        node.pub_cloud.publish(make_pointcloud2(pts_world, BASE_FRAME, node.get_clock().now().to_msg()))
                        node.set_scene(build_planning_scene(table_z, voxels_full, args.voxel, attach_gripper=True))

                    # Project coarse 3D target into close-up image -> fast 25ms BPU YOLOE match (no 2nd VLM call!)
                    t_re = time.monotonic()
                    p_in_cu = np.linalg.inv(T_bc_active) @ np.append(p_coarse, 1.0)
                    proj_uv = None
                    if p_in_cu[2] > 0.05:
                        proj_uv = (k_mat[0, 0] * p_in_cu[0] / p_in_cu[2] + k_mat[0, 2], k_mat[1, 1] * p_in_cu[1] / p_in_cu[2] + k_mat[1, 2])
                    exp_s_px = exp_a_px = None
                    if det is not None and p_in_cu[2] > 0.05:
                        c_bw = max(1, det.bbox[2] - det.bbox[0])
                        c_bh = max(1, det.bbox[3] - det.bbox[1])
                        scale_cu = float(d_coarse) / max(0.06, float(p_in_cu[2]))
                        exp_s_px = float(min(c_bw, c_bh)) * scale_cu
                        exp_a_px = float(c_bw * c_bh) * (scale_cu * scale_cu)
                    det_cu, how = cache.detect_closeup_fast(
                        rgb_active, args.query, proj_uv, expected_short_px=exp_s_px, expected_area_px=exp_a_px
                    )
                    if det_cu is not None:
                        det = det_cu
                        print(f"      Close-up target ({1000*(time.monotonic()-t_re):.0f} ms, {how}): bbox={det.bbox} score={det.score:.2f}", flush=True)
                    else:
                        det = None

        t_ga = time.monotonic()
        g2d = cache.ga.predict(rgb_active, target_bbox=det.bbox if det else None, target_mask=det.mask if det else None)
        depth_m = sample_robust_depth(depth_active, g2d.u, g2d.v, mask=det.mask if det else None, k_mat=k_mat, T_bc=T_bc_active, table_z=table_z, bbox=det.bbox if det else None)

        fx, fy = float(k_mat[0, 0]), float(k_mat[1, 1])
        cx, cy = float(k_mat[0, 2]), float(k_mat[1, 2])
        p_cam = np.array([(g2d.u - cx) * depth_m / fx, (g2d.v - cy) * depth_m / fy, depth_m], dtype=float)
        p_grasp = T_bc_active[:3, :3] @ p_cam + T_bc_active[:3, 3]

        # Height-adaptive descent: depth measures the TOP surface of the object.
        # For low/flat objects (< 35 mm), drop pad center to table_z + 18 mm so open 4-bar
        # fingertips skim ~1 mm above tabletop and scoop cleanly; for taller objects, dip below top.
        z_surface = float(p_grasp[2])
        obj_height = max(0.0, z_surface - table_z)
        if obj_height < 0.035:
            z_auto = table_z + 0.018
        else:
            dip = min(0.014, obj_height * 0.40)
            z_auto = max(z_surface - dip, table_z + 0.020)
        # Apply user --z-offset AFTER auto-descent, keeping a hard anti-crash floor
        hard_floor_z = table_z + 0.014
        p_grasp[2] = max(z_auto + args.z_offset, hard_floor_z)

        ang_use, width_m, open_width_m, obj_width_m = compute_grasp_opening_and_angle(g2d, det, depth_m, fx)
        v_open_cam = np.array([math.cos(ang_use), -math.sin(ang_use), 0.0], dtype=float)
        v_open_world = T_bc_active[:3, :3] @ v_open_cam
        capped_force = float(np.clip(args.grip_force, MIN_GRIP_FORCE, MAX_GRIP_FORCE))

        print(
            f"      Grasp-Anything ({1000*(time.monotonic()-t_ga):.0f} ms): pixel=({g2d.u:.1f},{g2d.v:.1f}) Q={g2d.quality:.3f} "
            f"ang={math.degrees(g2d.angle_rad):.1f}deg open={open_width_m*1000:.1f}mm force={capped_force:.2f}N "
            f"z_top={z_surface:.4f} (h={obj_height*1000:.0f}mm) -> world={np.round(p_grasp, 4)}",
            flush=True,
        )

        overlay = draw_grasp_overlay(
            bgr_active,
            g2d,
            target_bbox=det.bbox if det else None,
            target_mask=det.mask if det else None,
            label=det.label if det else "",
            extra_lines=[
                f"3D grasp: [{p_grasp[0]:.3f}, {p_grasp[1]:.3f}, {p_grasp[2]:.3f}] m | table_z={table_z:.3f} m",
                f"Open: {open_width_m*1000:.1f} mm | Force cap: {capped_force:.2f} N | Voxels: {len(voxels_full)}",
            ],
        )
        cv2.imwrite(str(RUNTIME / "overlay.jpg"), overlay)

        # Step 3.5: Pre-grasp neighbor declutter — gently push away any close interfering object before grasping
        declutter_log = []
        if not args.no_push_declutter:
            immov = [(box_center, 0.12)] if (do_place and box_center is not None) else None
            for push_i in range(2):
                nb = detect_interfering_neighbor(
                    depth_active,
                    k_mat,
                    T_bf_active,
                    node.T_fw,
                    table_z,
                    det.bbox if det else None,
                    det.mask if det else None,
                    p_grasp,
                    v_open_world[:2],
                    open_width_m,
                    bgr=bgr_active,
                    immovable_zones=immov,
                )
                if nb is None:
                    if push_i == 0:
                        print("      [Declutter] Grasp zone clear -> proceeding directly to grasp.", flush=True)
                    else:
                        print(f"      [Declutter] Grasp zone cleared after {push_i} push(es)!", flush=True)
                    break

                push_plan = plan_push_aside(
                    node,
                    node.kdl,
                    nb,
                    p_grasp,
                    table_z,
                    q_active,
                    push_dist_m=args.push_dist,
                    immovable_zones=immov,
                )
                draw_declutter_overlay(
                    bgr_active,
                    k_mat,
                    T_bc_active,
                    det.bbox if det else None,
                    nb,
                    push_plan,
                    RUNTIME / "declutter_push.jpg",
                )
                if push_plan is None:
                    print(
                        f"      [Declutter] Close neighbor ({nb['min_finger_dist_m']*100:.1f} cm) found, "
                        f"no safe push IK -> proceeding carefully to grasp.",
                        flush=True,
                    )
                    break
                if args.action in ("plan", "plan-place"):
                    print(
                        f"      [Declutter] (plan-only) Close neighbor ({nb['min_finger_dist_m']*100:.1f} cm, "
                        f"h={nb['height_m']*100:.1f} cm) -> would push {push_plan['stroke_m']*100:.1f} cm "
                        f"along {np.round(push_plan['u_push'], 2)}",
                        flush=True,
                    )
                    declutter_log.append({"planned_only": True, "stroke_cm": round(push_plan['stroke_m'] * 100.0, 1)})
                    break

                print(
                    f"      [Declutter] Close neighbor ({nb['min_finger_dist_m']*100:.1f} cm from finger, "
                    f"h={nb['height_m']*100:.1f} cm) -> pushing {push_plan['stroke_m']*100:.1f} cm away...",
                    flush=True,
                )
                res_push = execute_push_declutter(
                    node, node.kdl, push_plan, q_active, table_z, vel_scale=args.vel, voxel_size=args.voxel
                )
                declutter_log.append(res_push)
                print(f"      [Declutter] Push {push_i+1} done in {res_push['elapsed_s']:.2f}s -> re-perceiving target...", flush=True)

                # Re-capture fresh RGB-D & refresh obstacle scene + grasp pose after pushing neighbor away
                bgr_active, depth_active, k_mat, q_active = node.capture_fresh_rgbd(settle_s=0.14)
                rgb_active = cv2.cvtColor(bgr_active, cv2.COLOR_BGR2RGB)
                T_bf_active = node.kdl.fk(q_active)
                T_bc_active = T_bf_active @ node.T_fw
                pts_post = filter_self_points(depth_to_world_cloud(depth_active, k_mat, T_bc_active, stride=4), T_bf_active)
                if len(pts_post):
                    pts_world = pts_post
                    voxels_full = voxelize_obstacles(pts_world, table_z, voxel_size=args.voxel)
                    node.set_scene(build_planning_scene(table_z, voxels_full, args.voxel, attach_gripper=True))
                p_in_re = np.linalg.inv(T_bc_active) @ np.append(p_grasp, 1.0)
                proj_re = (
                    (k_mat[0, 0] * p_in_re[0] / p_in_re[2] + k_mat[0, 2], k_mat[1, 1] * p_in_re[1] / p_in_re[2] + k_mat[1, 2])
                    if p_in_re[2] > 0.05 else None
                )
                det_re, _ = cache.detect_closeup_fast(rgb_active, args.query, proj_re)
                if det_re is not None:
                    det = det_re
                g2d = cache.ga.predict(rgb_active, target_bbox=det.bbox if det else None, target_mask=det.mask if det else None)
                depth_m = sample_robust_depth(
                    depth_active, g2d.u, g2d.v, mask=det.mask if det else None, k_mat=k_mat, T_bc=T_bc_active, table_z=table_z, bbox=det.bbox if det else None
                )
                fx, fy, cx, cy = float(k_mat[0, 0]), float(k_mat[1, 1]), float(k_mat[0, 2]), float(k_mat[1, 2])
                p_cam = np.array([(g2d.u - cx) * depth_m / fx, (g2d.v - cy) * depth_m / fy, depth_m], dtype=float)
                p_grasp = T_bc_active[:3, :3] @ p_cam + T_bc_active[:3, 3]
                z_surface = float(p_grasp[2])
                obj_height = max(0.0, z_surface - table_z)
                z_auto = (table_z + 0.018) if obj_height < 0.035 else max(z_surface - min(0.014, obj_height * 0.40), table_z + 0.020)
                p_grasp[2] = max(z_auto + args.z_offset, table_z + 0.014)
                ang_use, width_m, open_width_m, obj_width_m = compute_grasp_opening_and_angle(g2d, det, depth_m, fx)
                v_open_cam = np.array([math.cos(ang_use), -math.sin(ang_use), 0.0], dtype=float)
                v_open_world = T_bc_active[:3, :3] @ v_open_cam
                overlay = draw_grasp_overlay(
                    bgr_active, g2d, target_bbox=det.bbox if det else None, target_mask=det.mask if det else None, label=det.label if det else "",
                    extra_lines=[f"Post-declutter 3D grasp: {np.round(p_grasp, 3)} | Open: {open_width_m*1000:.1f} mm"],
                )
                cv2.imwrite(str(RUNTIME / "overlay.jpg"), overlay)

        # Step 4: Fast analytical multi-angle IK (0..56 deg) + Bi-directional RRT + straight oblique approach
        t4 = time.monotonic()
        print("[4/5] Planning fast multi-angle pick & Bi-directional RRT trajectories...", flush=True)
        lift_z = max(p_grasp[2] + args.lift_height, (z_box_rim + 0.09) if do_place else 0.0)
        p_lift = np.array([p_grasp[0], p_grasp[1], lift_z], dtype=float)

        # 4a. Paired multi-angle pre-grasp & grasp under FULL obstacle cloud + gripper proxy (~2-5 ms!)
        t_ik = time.monotonic()
        pair, traj_pre, dur_pre = node.plan_grasp_approach_with_retry(
            q_active, p_grasp, v_open_world[:2], args.pre_height, table_z=table_z,
            vel_scale=args.vel, acc_scale=args.vel, pts_world=pts_world, voxel_size=args.voxel,
        )
        q_pre, q_grasp = pair["q_pre"], pair["q_grasp"]
        p_pre, tilt_pre, tilt_grasp = pair["p_pre"], pair["tilt_deg"], pair["tilt_deg"]
        print(
            f"      Multi-angle IK+RRT ({1000*(time.monotonic()-t_ik):.0f} ms): tilt={tilt_grasp:.0f}deg yaw={pair.get('yaw_relief_deg',0):+.0f}deg | "
            f"pre={np.round(p_pre, 3)} -> grasp={np.round(p_grasp, 3)} | kdl_approach={'OK' if pair['traj_grasp_kdl'] else 'RRT'} | move={dur_pre:.2f}s",
            flush=True,
        )

        # 4b. Grasp & lift: straight oblique PyKDL approach (~0.5 ms) or RRT fallback
        voxels_descend = voxels_full
        if node.mapper_alive():
            node.set_mapper_mask(exclude_centers=[(p_grasp, 0.11)], attach_gripper=False)
        else:
            voxels_descend = voxelize_obstacles(
                pts_world, table_z, voxel_size=args.voxel, exclude_center=p_grasp, exclude_radius_xy=0.11
            )
            node.set_scene(build_planning_scene(table_z, voxels_descend, args.voxel, attach_gripper=False))
        if pair["traj_grasp_kdl"] is not None:
            traj_grasp = pair["traj_grasp_kdl"]
            lp = traj_grasp.joint_trajectory.points[-1].time_from_start
            dur_grasp = float(lp.sec) + float(lp.nanosec) * 1e-9
        else:
            traj_grasp, dur_grasp = node.plan_rrt_connect(q_pre, q_grasp, vel_scale=min(0.22, args.vel), acc_scale=min(0.22, args.vel))

        # Lift straight up keeping grasp orientation if reachable (fast PyKDL), else multi-angle IK + RRT
        T_lift_same = pair["T_grasp"].copy()
        T_lift_same[:3, 3] = p_lift - T_lift_same[:3, :3] @ np.array([0.0, 0.0, GRASP_PAD_Z])
        q_lift_same = node.kdl.ik(T_lift_same, q_grasp)
        traj_lift = None
        if q_lift_same is not None and float(np.max(np.abs(np.degrees(q_lift_same - q_grasp)))) <= 60.0:
            tl, frac_l, _ = node.kdl.cartesian_line(q_grasp, T_lift_same, linear_speed_mps=0.22, step_m=0.005, max_joint_step_deg=12.0, min_dur_s=0.30)
            if tl is not None and frac_l >= 0.999:
                q_lift = q_lift_same
                traj_lift = tl
                lp = traj_lift.joint_trajectory.points[-1].time_from_start
                dur_lift = float(lp.sec) + float(lp.nanosec) * 1e-9
        if traj_lift is None:
            sol_lift = node.solve_grasp_ik(p_lift, v_open_world[:2], q_grasp, avoid_collisions=True, table_z=table_z)
            q_lift = sol_lift[0] if sol_lift is not None else q_pre
            traj_lift, dur_lift = node.plan_rrt_connect(q_grasp, q_lift, vel_scale=args.vel, acc_scale=args.vel)

        q_place_pre = q_place = None
        traj_to_box = traj_place_down = traj_place_up = None
        p_place_pre = p_place = None
        wz_sol = None
        if use_work_zone:
            wz_sol = plan_work_zone_place(
                node, node.kdl, q_lift, table_z,
                pts_world=pts_world, place_z_offset=args.place_z_offset, v_open_xy=v_open_world[:2],
            )
            p_place_pre = wz_sol["p_place_pre"]
            p_place = wz_sol["p_place"]
            q_place_pre = wz_sol["q_place_pre"]
            q_place = wz_sol["q_place"]
            traj_place_down = wz_sol["traj_place_down"]
            traj_place_up = wz_sol["traj_place_up"]
            lp_d = traj_place_down.joint_trajectory.points[-1].time_from_start
            dur_pdown = float(lp_d.sec) + float(lp_d.nanosec) * 1e-9
            lp_u = traj_place_up.joint_trajectory.points[-1].time_from_start
            dur_pup = float(lp_u.sec) + float(lp_u.nanosec) * 1e-9
            traj_to_box, dur_box = node.plan_rrt_live(
                q_lift, q_place_pre, vel_scale=args.vel, acc_scale=args.vel,
                table_z=table_z, voxel_size=args.voxel,
                exclude_centers=[(p_grasp, 0.10), (p_place_pre, 0.10)], attach_gripper=True,
            )
            print(
                f"      Work-Zone '工作区' spot #{wz_sol['spot_index']} (r={wz_sol['dist_from_center_cm']:.1f}/{wz_sol['radius_cm']:.0f}cm, "
                f"free={wz_sol['is_free_spot']}, clr={wz_sol['clearance_cm']:.1f}cm): "
                f"pre={np.round(p_place_pre,3)} -> release={np.round(p_place,3)} "
                f"(to_zone {dur_box:.2f}s, down {dur_pdown:.2f}s, retract {dur_pup:.2f}s)",
                flush=True,
            )
        elif do_place:
            p_place_pre = np.array([box_center[0], box_center[1], max(z_box_rim + 0.09, table_z + 0.13)], dtype=float)
            p_place = np.array([box_center[0], box_center[1], max(z_box_rim + 0.025, table_z + 0.055) + args.place_z_offset], dtype=float)
            # Keep the exact lifted wrist orientation while carrying to the box (eliminates extra wrist twists!)
            R_carry = node.compute_fk(q_lift)[:3, :3]
            def solve_carry_ik(p_tcp: np.ndarray, seed_q: np.ndarray):
                T_fixed = np.eye(4)
                T_fixed[:3, :3] = R_carry
                T_fixed[:3, 3] = p_tcp - R_carry @ np.array([0.0, 0.0, GRASP_PAD_Z])
                for ac in (True, False):
                    q_f = node.compute_ik(T_fixed, seed_q, avoid_collisions=ac)
                    if q_f is not None:
                        return q_f
                sol = node.solve_grasp_ik(p_tcp, v_open_world[:2], seed_q, avoid_collisions=True)
                if sol is None:
                    sol = node.solve_grasp_ik(p_tcp, v_open_world[:2], seed_q, avoid_collisions=False)
                return sol[0] if sol is not None else None

            # 4c. Transit to above destination box under FULL obstacle cloud (avoids box rim, drawers, board!)
            if node.mapper_alive():
                node.set_mapper_mask(exclude_centers=[(p_grasp, 0.10)], attach_gripper=True)
            else:
                node.set_scene(build_planning_scene(table_z, voxels_full, args.voxel, attach_gripper=True))
            q_place_pre = solve_carry_ik(p_place_pre, q_lift)
            if q_place_pre is None:
                raise RuntimeError(f"No IK found for box pre-place {np.round(p_place_pre, 3)}")
            traj_to_box, dur_box = node.plan_rrt_live(
                q_lift, q_place_pre, vel_scale=args.vel, acc_scale=args.vel,
                table_z=table_z, voxel_size=args.voxel, exclude_centers=[(p_grasp, 0.10), (p_place_pre, 0.10)], attach_gripper=True,
            )

            # 4d. Descend slightly to box opening (carve 11 cm bubble around box center, keep table & other obstacles)
            if node.mapper_alive():
                node.set_mapper_mask(exclude_centers=[(p_place, 0.11)], attach_gripper=False)
            else:
                voxels_place = voxelize_obstacles(
                    pts_world, table_z, voxel_size=args.voxel, exclude_center=p_place, exclude_radius_xy=0.10
                )
                node.set_scene(build_planning_scene(table_z, voxels_place, args.voxel, attach_gripper=False))
            q_place = solve_carry_ik(p_place, q_place_pre)
            if q_place is None:
                raise RuntimeError(f"No IK found for box place {np.round(p_place, 3)}")
            traj_place_down, dur_pdown = node.plan_rrt_connect(q_place_pre, q_place, vel_scale=min(0.22, args.vel), acc_scale=min(0.22, args.vel))
            traj_place_up, dur_pup = node.plan_rrt_connect(q_place, q_place_pre, vel_scale=args.vel, acc_scale=args.vel)
            print(
                f"      Place RRTConnect OK: box_pre={np.round(p_place_pre,3)} -> release={np.round(p_place,3)} "
                f"(to_box {dur_box:.2f}s, down {dur_pdown:.2f}s, retract {dur_pup:.2f}s)",
                flush=True,
            )

        traj_return_scan = None
        dur_ret = 0.0
        if not args.no_return_scan:
            q_ret_from = q_place_pre if do_place else q_lift
            ret_exc = [(p_place_pre, 0.12)] if (do_place and p_place_pre is not None) else [(p_grasp, 0.12)]
            traj_return_scan, dur_ret = node.plan_rrt_live(
                q_ret_from, scan_q, vel_scale=args.vel, acc_scale=args.vel,
                table_z=table_z, voxel_size=args.voxel, exclude_centers=ret_exc, attach_gripper=True,
            )

        plan_ms = 1000 * (time.monotonic() - t4)
        ret_str = f", return_scan {dur_ret:.2f}s" if traj_return_scan is not None else ""
        print(
            f"      All RRTConnect paths planned in {plan_ms:.0f} ms "
            f"(pre {dur_pre:.2f}s, grasp {dur_grasp:.2f}s, lift {dur_lift:.2f}s{ret_str}, tilt={tilt_grasp:.0f}deg)",
            flush=True,
        )

        plan_report = {
            "action": args.action,
            "query": args.query,
            "planner": "OMPL geometric::RRTConnect (Bi-directional RRT)",
            "plan_time_ms": round(plan_ms, 1),
            "target": {"label": det.label, "score": round(det.score, 3), "bbox": list(det.bbox)} if det else None,
            "grasp_anything": {
                "u": round(g2d.u, 1),
                "v": round(g2d.v, 1),
                "quality": round(g2d.quality, 4),
                "angle_deg": round(math.degrees(g2d.angle_rad), 1),
                "width_mm": round(width_m * 1000, 1),
                "open_width_mm": round(open_width_m * 1000, 1),
                "grip_force_n": round(capped_force, 2),
            },
            "world_pose": {
                "p_grasp_m": np.round(p_grasp, 4).tolist(),
                "p_pre_m": np.round(p_pre, 4).tolist(),
                "z_surface_m": round(z_surface, 4),
                "obj_height_mm": round(obj_height * 1000, 1),
                "table_z_m": round(table_z, 4),
                "tilt_deg": tilt_grasp,
            },
            "obstacle_avoidance": {
                "cloud_points": int(len(pts_world)),
                "voxels_full": int(len(voxels_full)),
                "voxels_descend": int(len(voxels_descend)),
                "voxel_size_m": args.voxel,
            },
            "destination_box": {
                "query": args.box,
                "mode": "work_zone_7cm" if use_work_zone else "visual_box",
                "label": det_box.label if det_box else "工作区",
                "score": round(det_box.score, 3) if det_box else 1.0,
                "bbox": list(det_box.bbox) if det_box else None,
                "box_center_m": np.round(box_center, 4).tolist(),
                "rim_z_m": round(z_box_rim, 4),
                "p_place_pre_m": np.round(p_place_pre, 4).tolist(),
                "p_place_m": np.round(p_place, 4).tolist(),
                "work_zone_spot": {
                    "spot_index": wz_sol["spot_index"],
                    "dist_from_center_cm": wz_sol["dist_from_center_cm"],
                    "radius_cm": wz_sol["radius_cm"],
                    "is_free_spot": wz_sol["is_free_spot"],
                } if wz_sol else None,
                "scan_overlay_image": str(RUNTIME / "scan_overlay.jpg") if det_box else None,
            } if do_place else None,
            "overlay_image": str(RUNTIME / "overlay.jpg"),
        }
        (RUNTIME / "plan.json").write_text(json.dumps(plan_report, indent=2, ensure_ascii=False) + "\n")

        if args.action in ("plan", "plan-place"):
            print(f"[DONE] Dry-run plan verified in {time.monotonic()-t_start:.2f}s total.", flush=True)
            return

        # Step 5: Execute pick directly using ALREADY-PLANNED trajectories (zero redundant replanning!)
        print("[5/5] Executing gentle pick sequence...", flush=True)
        g_open = node.set_gripper(open_width_m, force_n=DEFAULT_GRIP_FORCE)
        print(f"      Gripper opened -> {g_open}", flush=True)

        # Execute pre-grasp -> grasp smoothly (keep arm_controller active across the two consecutive moves!)
        err_pre = node.execute_trajectory(traj_pre, q_pre, keep_active=True)
        print(f"      Reached pre-grasp (err {err_pre:.2f} deg).", flush=True)

        err_grasp = node.execute_trajectory(traj_grasp, q_grasp, keep_active=False)
        print(f"      Reached grasp pose (err {err_grasp:.2f} deg).", flush=True)

        g_close = node.close_gentle(0.0, force_n=capped_force)
        print(f"      Gripper closed gently -> {g_close}", flush=True)

        keep_after_lift = do_place or (traj_return_scan is not None)
        err_lift = node.execute_trajectory(traj_lift, q_lift, keep_active=keep_after_lift)
        print(f"      Lifted object (err {err_lift:.2f} deg).", flush=True)

        exec_info = {
            "gripper_open": g_open,
            "gripper_close": g_close,
            "err_pre_deg": round(err_pre, 2),
            "err_grasp_deg": round(err_grasp, 2),
            "err_lift_deg": round(err_lift, 2),
        }
        if do_place:
            err_box = node.execute_trajectory(traj_to_box, q_place_pre, keep_active=True)
            print(f"      Arrived above destination box (err {err_box:.2f} deg).", flush=True)
            err_pdown = node.execute_trajectory(traj_place_down, q_place, keep_active=False)
            print(f"      Descended to box opening (err {err_pdown:.2f} deg). Releasing...", flush=True)
            g_release = node.release_gentle(delta_m=0.018, steps=8, step_dt=0.075, force_n=0.9)
            if use_work_zone and wz_sol is not None:
                record_work_zone_item(args.query, wz_sol["spot_xy"])
            print(f"      Released into box -> {g_release}", flush=True)
            err_pup = node.execute_trajectory(traj_place_up, q_place_pre, keep_active=(traj_return_scan is not None))
            print(f"      Retracted above box (err {err_pup:.2f} deg).", flush=True)
            exec_info.update({
                "err_to_box_deg": round(err_box, 2),
                "err_place_down_deg": round(err_pdown, 2),
                "gripper_release": g_release,
                "err_retract_deg": round(err_pup, 2),
            })
        if traj_return_scan is not None:
            err_ret = node.execute_trajectory(traj_return_scan, scan_q, keep_active=False)
            print(f"      Returned to global scan pose (err {err_ret:.2f} deg).", flush=True)
            exec_info["err_return_scan_deg"] = round(err_ret, 2)
        exec_info["total_time_s"] = round(time.monotonic() - t_start, 2)
        print(f"[DONE] Complete in {exec_info['total_time_s']:.2f}s!", flush=True)
        plan_report["execution"] = exec_info
        (RUNTIME / "plan.json").write_text(json.dumps(plan_report, indent=2, ensure_ascii=False) + "\n")
    finally:
        node.release_arm_controller()
        node.close_control_gate()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
