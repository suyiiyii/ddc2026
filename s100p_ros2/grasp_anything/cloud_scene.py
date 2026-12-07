"""Build 3D point cloud from wrist RGB-D and publish MoveIt collision objects for obstacle avoidance."""
from __future__ import annotations

import struct
from dataclasses import dataclass

import math

import numpy as np
import rclpy
from geometry_msgs.msg import Pose
from moveit_msgs.msg import AttachedCollisionObject, CollisionObject, PlanningScene
from moveit_msgs.srv import ApplyPlanningScene
from sensor_msgs.msg import PointCloud2, PointField
from shape_msgs.msg import SolidPrimitive

# Seated +50.0 mm C-sleeve finger extension (2026-12-06-finger-extension/README.md).
# Set to 0.0 if the printed finger extensions are physically removed.
FINGER_EXT_M = 0.0
from std_msgs.msg import Header


@dataclass
class CloudSceneSummary:
    raw_points: int
    roi_points: int
    table_z: float
    obstacle_voxels: int
    voxel_size: float


def depth_to_world_cloud(
    depth_mm: np.ndarray,
    k_mat: np.ndarray,
    T_base_cam: np.ndarray,
    stride: int = 3,
    d_min: float = 0.13,
    d_max: float = 0.90,
) -> np.ndarray:
    """Back-project aligned uint16 depth (mm) into (N, 3) float32 points in world/base frame."""
    H, W = depth_mm.shape
    fx, fy = float(k_mat[0, 0]), float(k_mat[1, 1])
    cx, cy = float(k_mat[0, 2]), float(k_mat[1, 2])

    vs = np.arange(0, H, stride)
    us = np.arange(0, W, stride)
    uu, vv = np.meshgrid(us, vs)
    z = depth_mm[vv, uu].astype(np.float32) * 0.001
    valid = (z >= d_min) & (z <= d_max)
    if not np.any(valid):
        return np.zeros((0, 3), dtype=np.float32)

    zv = z[valid]
    xv = (uu[valid].astype(np.float32) - cx) * zv / fx
    yv = (vv[valid].astype(np.float32) - cy) * zv / fy
    pts_cam = np.stack([xv, yv, zv], axis=1)

    R = T_base_cam[:3, :3].astype(np.float32)
    t = T_base_cam[:3, 3].astype(np.float32)
    return pts_cam @ R.T + t


def estimate_table_z(pts_world: np.ndarray, default_z: float = 0.0) -> float:
    """Estimate tabletop height z via histogram mode of low desk points in workspace."""
    if len(pts_world) < 50:
        return default_z
    # Workspace in front of the robot base, plausible tabletop z band [-0.08, 0.12]
    m = (
        (pts_world[:, 0] >= 0.12) & (pts_world[:, 0] <= 0.65)
        & (pts_world[:, 1] >= -0.35) & (pts_world[:, 1] <= 0.35)
        & (pts_world[:, 2] >= -0.06) & (pts_world[:, 2] <= 0.03)
    )
    zs = pts_world[m, 2]
    if len(zs) < 30:
        return default_z
    # 5 mm bins to find the dominant flat tabletop plane
    bins = np.arange(-0.06, 0.035, 0.005)
    counts, edges = np.histogram(zs, bins=bins)
    peak = int(np.argmax(counts))
    lo, hi = edges[peak] - 0.006, edges[peak + 1] + 0.006
    inliers = zs[(zs >= lo) & (zs <= hi)]
    return float(np.median(inliers)) if len(inliers) else float(0.5 * (edges[peak] + edges[peak + 1]))


def voxelize_obstacles(
    pts_world: np.ndarray,
    table_z: float,
    voxel_size: float = 0.03,
    min_pts: int = 8,
    exclude_center: np.ndarray | None = None,
    exclude_radius_xy: float = 0.0,
    exclude_z_max: float = 0.20,
    max_voxels: int = 350,
) -> np.ndarray:
    """Extract 3D voxel centers for objects resting above the tabletop (excluding robot base & optional target)."""
    if len(pts_world) == 0:
        return np.zeros((0, 3), dtype=np.float32)

    # Keep workspace obstacles above table, outside robot base cylinder (r >= 0.13 m)
    r_base = np.hypot(pts_world[:, 0], pts_world[:, 1])
    m = (
        (pts_world[:, 0] >= 0.08) & (pts_world[:, 0] <= 0.65)
        & (pts_world[:, 1] >= -0.40) & (pts_world[:, 1] <= 0.40)
        & (pts_world[:, 2] >= table_z + 0.015) & (pts_world[:, 2] <= table_z + 0.42)
        & (r_base >= 0.13)
    )
    pts = pts_world[m]
    if exclude_center is not None and exclude_radius_xy > 0 and len(pts):
        dxy = np.hypot(pts[:, 0] - exclude_center[0], pts[:, 1] - exclude_center[1])
        keep = ~((dxy <= exclude_radius_xy) & (pts[:, 2] <= exclude_center[2] + exclude_z_max))
        pts = pts[keep]
    if len(pts) == 0:
        return np.zeros((0, 3), dtype=np.float32)

    idx = np.floor(pts / voxel_size).astype(np.int32)
    uniq, counts = np.unique(idx, axis=0, return_counts=True)
    good = uniq[counts >= min_pts]
    if len(good) > max_voxels:
        # Keep densest voxels if scene is huge
        order = np.argsort(counts[counts >= min_pts])[::-1][:max_voxels]
        good = good[order]
    return (good.astype(np.float32) + 0.5) * voxel_size


def make_pointcloud2(pts_world: np.ndarray, frame_id: str, stamp_msg) -> PointCloud2:
    pts = np.ascontiguousarray(pts_world.astype(np.float32))
    msg = PointCloud2()
    msg.header = Header(frame_id=frame_id, stamp=stamp_msg)
    msg.height = 1
    msg.width = len(pts)
    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step = 12
    msg.row_step = 12 * len(pts)
    msg.data = pts.tobytes()
    msg.is_dense = True
    return msg


def _box_pose(
    x: float, y: float, z: float,
    qx: float = 0.0, qy: float = 0.0, qz: float = 0.0, qw: float = 1.0,
) -> Pose:
    p = Pose()
    p.position.x, p.position.y, p.position.z = float(x), float(y), float(z)
    p.orientation.x = float(qx)
    p.orientation.y = float(qy)
    p.orientation.z = float(qz)
    p.orientation.w = float(qw)
    return p


def _yaw_quat(yaw_rad: float) -> tuple[float, float]:
    """Return (qz, qw) for a pure Z rotation by yaw_rad."""
    return math.sin(0.5 * yaw_rad), math.cos(0.5 * yaw_rad)


def make_drawer_cabinet_objects(
    p_handle_closed: np.ndarray,
    n_pull: np.ndarray,
    table_z: float,
    frame_id: str = "world",
) -> list[CollisionObject]:
    """Build explicit 3D FCL collision boxes for the drawer cabinet AND any overhanging upper-row
    handles so MoveIt + FCL protect upper handles when dropping items into middle/bottom drawers."""
    objs: list[CollisionObject] = []
    ph = np.asarray(p_handle_closed, dtype=float)
    np2 = np.asarray(n_pull[:2], dtype=float)
    nn = float(np.linalg.norm(np2))
    np_u = (np2 / nn) if nn > 1e-6 else np.array([-1.0, 0.0], dtype=float)
    in_u = -np_u  # direction pointing INTO the cabinet (away from robot)
    yaw = math.atan2(float(in_u[1]), float(in_u[0]))
    qz, qw = _yaw_quat(yaw)

    # 1. Closed cabinet housing behind p_handle_closed (+0.015 m back, 0.22 m deep, 0.38 m wide)
    cab_depth, cab_width = 0.22, 0.38
    cab_z_lo = float(table_z)
    cab_z_hi = float(table_z) + 0.275
    cab_h = max(0.05, cab_z_hi - cab_z_lo)
    cab_xy = ph[:2] + (0.015 + 0.5 * cab_depth) * in_u
    cab = CollisionObject()
    cab.header.frame_id = frame_id
    cab.id = "drawer_cabinet_body"
    cab.operation = CollisionObject.ADD
    cab.primitives = [SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[cab_depth, cab_width, cab_h])]
    cab.primitive_poses = [_box_pose(cab_xy[0], cab_xy[1], 0.5 * (cab_z_lo + cab_z_hi), qz=qz, qw=qw)]
    objs.append(cab)

    # 2. Protruding upper-row handle & upper lip overhang guard (active for middle & bottom rows!)
    guard = CollisionObject()
    guard.header.frame_id = frame_id
    guard.id = "drawer_upper_handle_guard"
    if float(ph[2]) < float(table_z) + 0.165:
        # Front face extends +2.0 cm IN FRONT of p_handle_closed (covers protruding upper beige T-handles + margin)
        g_depth, g_width = 0.075, 0.38
        g_z_lo = float(ph[2]) + 0.036  # clears middle drawer rim while fully enclosing upper drawer & handle!
        g_z_hi = float(table_z) + 0.280
        g_h = max(0.04, g_z_hi - g_z_lo)
        # Center along in_u: front edge is at -0.020 * in_u (= +0.020 * n_pull)
        g_xy = ph[:2] + (-0.008 + 0.5 * g_depth) * in_u
        guard.operation = CollisionObject.ADD
        guard.primitives = [SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[g_depth, g_width, g_h])]
        guard.primitive_poses = [_box_pose(g_xy[0], g_xy[1], 0.5 * (g_z_lo + g_z_hi), qz=qz, qw=qw)]
    else:
        guard.operation = CollisionObject.REMOVE
    objs.append(guard)
    return objs


def build_planning_scene(
    table_z: float,
    voxel_centers: np.ndarray,
    voxel_size: float = 0.03,
    attach_gripper: bool = True,
    frame_id: str = "world",
    drawer_guard: tuple[np.ndarray, np.ndarray] | None = None,
) -> PlanningScene:
    scene = PlanningScene()
    scene.is_diff = True

    # 1. Table plane collision box (top surface slightly below table_z to avoid false contact)
    table = CollisionObject()
    table.header.frame_id = frame_id
    table.id = "table_plane"
    table.operation = CollisionObject.ADD
    prim = SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[0.64, 1.00, 0.06])
    table.primitives = [prim]
    table.primitive_poses = [_box_pose(0.46, 0.0, table_z - 0.034)]
    scene.world.collision_objects.append(table)

    # 2. Voxelized depth obstacle cloud
    obs = CollisionObject()
    obs.header.frame_id = frame_id
    obs.id = "depth_obstacles"
    if len(voxel_centers) > 0:
        obs.operation = CollisionObject.ADD
        box = SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[voxel_size, voxel_size, voxel_size])
        obs.primitives = [box] * len(voxel_centers)
        obs.primitive_poses = [_box_pose(c[0], c[1], c[2]) for c in voxel_centers]
    else:
        obs.operation = CollisionObject.REMOVE
    scene.world.collision_objects.append(obs)

    # 3. Attached gripper + wrist-camera collision proxy on tcp_link (since URDF is effector_type=none)
    aco = AttachedCollisionObject()
    aco.link_name = "tcp_link"
    aco.touch_links = ["link4", "link5", "link6", "tcp_link"]
    aco.object.header.frame_id = "tcp_link"
    aco.object.id = "agx_gripper_proxy"
    if attach_gripper:
        aco.object.operation = CollisionObject.ADD
        # Base gripper body (fingers along +-x, z in [0.002, 0.134] m)
        g_box = SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[0.095, 0.055, 0.132])
        # 30-deg wrist camera bracket on top ear (x_f~0, y_f in [-95,-32]mm, z_f in [57,81]mm)
        b_box = SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[0.036, 0.064, 0.024])
        # Orbbec Gemini 305 (42x42x23mm + 2mm margin) tilted 30 deg forward-inward (Rx(-30 deg), matches handeye.json)
        c_box = SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[0.046, 0.046, 0.027])
        prims = [g_box, b_box, c_box]
        poses = [
            _box_pose(0.0, 0.0, 0.068),
            _box_pose(0.0, -0.0636, 0.0690),
            _box_pose(0.0, -0.0782, 0.0696, qx=-0.2588190, qw=0.9659258),
        ]
        if FINGER_EXT_M > 1e-4:
            # +50 mm printed C-sleeve finger extension (z in [0.134, 0.1425 + FINGER_EXT_M])
            # Tapered width 24.5->16 mm (y), open span + M3 boss ~88 mm (x)
            ext_len = FINGER_EXT_M + 0.009
            ext_center_z = 0.1425 + FINGER_EXT_M - 0.5 * ext_len
            ext_box = SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[0.088, 0.028, ext_len])
            prims.append(ext_box)
            poses.append(_box_pose(0.0, 0.0, ext_center_z))
        aco.object.primitives = prims
        aco.object.primitive_poses = poses
    else:
        aco.object.operation = CollisionObject.REMOVE
        ghost = CollisionObject()
        ghost.header.frame_id = frame_id
        ghost.id = "agx_gripper_proxy"
        ghost.operation = CollisionObject.REMOVE
        scene.world.collision_objects.append(ghost)
    scene.robot_state.attached_collision_objects.append(aco)
    # 4. Optional explicit drawer cabinet + upper-row protruding handle guard
    if drawer_guard is not None:
        p_hc, n_pl = drawer_guard
        scene.world.collision_objects.extend(make_drawer_cabinet_objects(p_hc, n_pl, table_z, frame_id=frame_id))
    else:
        for oid in ("drawer_cabinet_body", "drawer_upper_handle_guard"):
            rm = CollisionObject()
            rm.header.frame_id = frame_id
            rm.id = oid
            rm.operation = CollisionObject.REMOVE
            scene.world.collision_objects.append(rm)

    scene.robot_state.is_diff = True
    return scene


def clear_planning_scene(frame_id: str = "world") -> PlanningScene:
    scene = PlanningScene()
    scene.is_diff = True
    for oid in ("table_plane", "depth_obstacles", "agx_gripper_proxy", "drawer_cabinet_body", "drawer_upper_handle_guard"):
        co = CollisionObject()
        co.header.frame_id = frame_id
        co.id = oid
        co.operation = CollisionObject.REMOVE
        scene.world.collision_objects.append(co)
    aco = AttachedCollisionObject()
    aco.link_name = "tcp_link"
    aco.object.header.frame_id = "tcp_link"
    aco.object.id = "agx_gripper_proxy"
    aco.object.operation = CollisionObject.REMOVE
    scene.robot_state.attached_collision_objects.append(aco)
    scene.robot_state.is_diff = True
    return scene


def apply_scene(node, scene: PlanningScene, timeout_sec: float = 8.0, client=None) -> bool:
    own = client is None
    cli = node.create_client(ApplyPlanningScene, "/apply_planning_scene") if own else client
    try:
        if not cli.wait_for_service(timeout_sec=3.0):
            raise RuntimeError("/apply_planning_scene service unavailable")
        req = ApplyPlanningScene.Request(scene=scene)
        fut = cli.call_async(req)
        rclpy.spin_until_future_complete(node, fut, timeout_sec=timeout_sec)
        if not fut.done() or fut.result() is None:
            raise RuntimeError("/apply_planning_scene timed out")
        return bool(fut.result().success)
    finally:
        if own:
            node.destroy_client(cli)
