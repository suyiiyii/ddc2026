"""Put a specified tabletop object into a specified drawer, confirming the drawer is open.

Reuses existing modules cleanly:
  - drawer_pull.py + fast_kdl.py: front scan, handle localization, open-state verification,
    PyKDL parallel straight-line pull (with automatic retry if pull slips) & optional close.
  - rrt_grasp.py + grasp_model.py + cloud_scene.py: overhead scan, 3D obstacle point-cloud,
    open-vocabulary detection, close-up Grasp-Anything inference, height-adaptive low-object
    descent, gentle force-capped pick, anti-wrist-twist carry & drop inside opened drawer.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy

sys.path.insert(0, "/root/agx_arm_ws/grasp_anything")
sys.path.insert(0, "/root/agx_arm_ws/drawer_pull")
sys.path.insert(0, "/root/ddc-wt/console/src")

from push_declutter import (
    detect_interfering_neighbor,
    draw_declutter_overlay,
    execute_push_declutter,
    plan_push_aside,
)
from cloud_scene import (
    FINGER_EXT_M,
    build_planning_scene,
    clear_planning_scene,
    depth_to_world_cloud,
    estimate_table_z,
    voxelize_obstacles,
)
from ddc.vlm import VLMDetector
from drawer_memory import load_drawer, save_drawer
from drawer_pull import (
    DEFAULT_FRONT_SCAN_DEG,
    DRAWER_ALIASES,
    HANDLE_TCP_Z,
    RED_HANDLE_OPEN_WIDTH,
    draw_drawer_overlay,
    estimate_handle_and_pull_axis,
    handle_pitch_candidates,
    handle_rotation,
    handle_tcp_z,
    plate_rotation,
    relocalize_handle_closeup,
    run_overhead_inspect,
    solve_vertical_drop_pair,
)
from fast_kdl import FastKDL
from grasp_model import draw_grasp_overlay
from rrt_grasp import (
    BASE_FRAME,
    DEFAULT_GRIP_FORCE,
    DEFAULT_SCAN_DEG,
    GRASP_PAD_Z,
    MAX_GRIP_FORCE,
    MIN_GRIP_FORCE,
    PerceptionCache,
    RRTGraspNode,
    filter_self_points,
    compute_grasp_opening_and_angle,
    sample_robust_depth,
)

RUNTIME = Path("/run/ddc-put-in-drawer")


def check_drawer_open_vlm(
    vlm: VLMDetector,
    bgr: np.ndarray,
    bbox: tuple[int, int, int, int],
    drawer_name: str,
) -> dict:
    """Ask VLM on an annotated front-view image whether the target drawer is currently open enough to drop an object in."""
    vis = bgr.copy()
    x0, y0, x1, y1 = bbox
    cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 255, 0), 3)
    h, w = vis.shape[:2]
    if w > 800:
        vis = cv2.resize(vis, (800, int(round(h * 800.0 / w))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise RuntimeError("Failed to encode drawer open-check JPEG")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    prompt = (
        f"请观察画面中青色方框标出的「{drawer_name}」抽屉。\n"
        "判断这个抽屉目前是否已经被明显拉开（抽屉盒向前伸出至少 5 厘米、顶部开口暴露出来、可以把桌面上的小物件放进去）。\n"
        "注意：如果抽屉跟旁边的抽屉基本齐平或只是微微露缝，则必须判定为未打开 (is_open=false)。\n"
        '严格只输出 JSON：{"is_open": false, "open_cm_est": 0, "reason": "简短中文理由"}'
    )
    body = {
        "model": vlm.model,
        "temperature": 0.0,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }
        ],
    }
    resp = vlm._post(vlm.url, vlm._headers, body, vlm.timeout)
    content = resp["choices"][0]["message"]["content"]
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    text = str(content).strip()
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        try:
            data = json.loads(m.group(0))
            if isinstance(data, dict):
                return {
                    "is_open": bool(data.get("is_open", False)),
                    "open_cm_est": float(data.get("open_cm_est", 0.0) or 0.0),
                    "reason": str(data.get("reason", "")),
                }
        except (json.JSONDecodeError, ValueError, TypeError):
            pass
    return {"is_open": False, "open_cm_est": 0.0, "reason": text}


def estimate_cabinet_protrusion(
    pts_world: np.ndarray,
    p_handle: np.ndarray,
    n_pull: np.ndarray,
    table_z: float,
) -> float:
    """Estimate how far the target drawer handle protrudes forward relative to the rest of the cabinet front face."""
    if len(pts_world) < 50:
        return 0.0
    # Points on the cabinet face excluding the target drawer's immediate vicinity
    in_cab = (
        (pts_world[:, 0] >= p_handle[0] - 0.12)
        & (pts_world[:, 0] <= p_handle[0] + 0.16)
        & (np.abs(pts_world[:, 1] - p_handle[1]) <= 0.22)
        & (pts_world[:, 2] >= table_z + 0.03)
        & (pts_world[:, 2] <= table_z + 0.22)
    )
    not_self = (np.abs(pts_world[:, 1] - p_handle[1]) > 0.065) | (np.abs(pts_world[:, 2] - p_handle[2]) > 0.035)
    ref_pts = pts_world[in_cab & not_self]
    if len(ref_pts) < 40:
        return 0.0
    # Project onto n_pull (more positive = closer to robot)
    proj_ref = ref_pts @ n_pull
    # 75th percentile captures the front face of closed neighbor drawers/frame
    cab_front = float(np.percentile(proj_ref, 75))
    handle_proj = float(p_handle @ n_pull)
    return handle_proj - cab_front


def execute_drawer_pull_once(
    node: RRTGraspNode,
    kdl: FastKDL,
    vlm: VLMDetector,
    drawer_query: str,
    table_z: float,
    q_start: np.ndarray,
    p_handle: np.ndarray,
    n_pull: np.ndarray,
    pull_m: float,
    pre_dist: float,
    push_in: float,
    open_width: float,
    drawer_force: float,
    vel_scale: float,
    pull_speed: float,
    z_offset: float = 0.0,
    do_closeup: bool = True,
    handle_type: str = "transparent_lip",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Approach to close-up standoff, re-localize handle lip accurately, and execute PyKDL parallel pull.
    Returns (R_fixed, p_handle_refined, p_end, q_ret, p_retract)."""
    p_pre = p_handle + pre_dist * n_pull
    p_contact = p_handle - push_in * n_pull
    p_end = p_contact + pull_m * n_pull
    p_retract = p_end + 0.035 * n_pull

    tcp_z = handle_tcp_z(handle_type)
    open_width_use = max(open_width, RED_HANDLE_OPEN_WIDTH) if handle_type == "red_handle" else open_width
    chosen = None
    seed_base = (
        np.array([math.atan2(p_pre[1], p_pre[0]), 1.55, -0.65, -0.70, 0.0, 0.0])
        if handle_type == "red_handle"
        else np.array([math.atan2(p_pre[1], p_pre[0]), 1.25, -0.45, -0.60, 0.0, -1.50])
    )
    for pitch_deg in handle_pitch_candidates(handle_type):
        R = handle_rotation(handle_type, pitch_deg, n_pull[:2])
        offset = R @ np.array([0.0, 0.0, tcp_z])

        def pose_at(p_tcp):
            T = np.eye(4, dtype=float)
            T[:3, :3] = R
            T[:3, 3] = p_tcp - offset
            return T

        T_pre, T_contact, T_end, T_ret = pose_at(p_pre), pose_at(p_contact), pose_at(p_end), pose_at(p_retract)
        q_pre = kdl.ik(T_pre, q_start)
        if q_pre is None:
            q_pre = kdl.ik(T_pre, seed_base)
        if q_pre is None:
            q_pre = kdl.ik(T_pre, np.array([math.atan2(p_pre[1], p_pre[0]), 1.30, -0.80, 0.50, 0.0, 0.0]))
        if q_pre is None:
            continue

        traj_in, _, _ = kdl.cartesian_line(q_pre, T_contact, linear_speed_mps=0.15)
        if traj_in is None:
            continue
        q_contact = np.array(traj_in.joint_trajectory.points[-1].positions, dtype=float)

        traj_pull, _, _ = kdl.cartesian_line(q_contact, T_end, linear_speed_mps=pull_speed)
        if traj_pull is None:
            continue
        q_end = np.array(traj_pull.joint_trajectory.points[-1].positions, dtype=float)

        traj_ret, _, _ = kdl.cartesian_line(q_end, T_ret, linear_speed_mps=0.19)
        q_ret = np.array(traj_ret.joint_trajectory.points[-1].positions, dtype=float) if traj_ret is not None else q_end
        chosen = (pitch_deg, R, q_pre, q_contact, q_end, q_ret, traj_in, traj_pull, traj_ret)
        break

    if chosen is None:
        raise RuntimeError(f"Could not plan PyKDL parallel pull ({pull_m*100:.0f} cm) at handle {np.round(p_handle, 3)}")

    pitch_deg, R_fixed, q_pre, q_contact, q_end, q_ret, traj_in, traj_pull, traj_ret = chosen
    traj_app, _ = node.plan_rrt_live(q_start, q_pre, vel_scale=vel_scale, acc_scale=vel_scale, table_z=table_z, exclude_centers=[(p_handle, 0.16)], attach_gripper=True, kdl=kdl)

    node.set_gripper(open_width_use, force_n=1.0)
    node.execute_trajectory(traj_app, q_pre, keep_active=False)

    if do_closeup:
        p_handle_ref, cu_info = relocalize_handle_closeup(
            node, kdl, vlm, drawer_query, p_handle, n_pull, table_z, z_offset=z_offset,
            save_path=RUNTIME / "closeup_handle.jpg",
            handle_type=handle_type,
        )
        print(
            f"      Close-up handle reloc ({cu_info['method']}, {cu_info['elapsed_ms']:.0f} ms): "
            f"accepted={cu_info['accepted']} dXYZ={cu_info['delta_mm']} mm -> {np.round(p_handle_ref, 4)}",
            flush=True,
        )
        if cu_info["accepted"]:
            p_handle = p_handle_ref
            p_pre_ref = p_handle + 0.085 * n_pull
            p_contact = p_handle - push_in * n_pull
            p_end = p_contact + pull_m * n_pull
            p_retract = p_end + 0.035 * n_pull
            off_r = R_fixed @ np.array([0.0, 0.0, tcp_z])

            def _pose_r(p_tcp):
                T = np.eye(4, dtype=float)
                T[:3, :3] = R_fixed
                T[:3, 3] = p_tcp - off_r
                return T

            t_align, _, _ = kdl.cartesian_line(node.q, _pose_r(p_pre_ref), linear_speed_mps=0.19)
            q_align = np.array(t_align.joint_trajectory.points[-1].positions, dtype=float) if t_align is not None else node.q.copy()
            t_in, _, _ = kdl.cartesian_line(q_align, _pose_r(p_contact), linear_speed_mps=0.15)
            if t_in is not None:
                q_c = np.array(t_in.joint_trajectory.points[-1].positions, dtype=float)
                t_p, _, _ = kdl.cartesian_line(q_c, _pose_r(p_end), linear_speed_mps=pull_speed)
                if t_p is not None:
                    q_e = np.array(t_p.joint_trajectory.points[-1].positions, dtype=float)
                    t_r, _, _ = kdl.cartesian_line(q_e, _pose_r(p_retract), linear_speed_mps=0.19)
                    if t_align is not None:
                        node.execute_trajectory(t_align, q_align, keep_active=True)
                    traj_in, q_contact, traj_pull, q_end = t_in, q_c, t_p, q_e
                    traj_ret = t_r
                    q_ret = np.array(t_r.joint_trajectory.points[-1].positions, dtype=float) if t_r is not None else q_e

    node.execute_trajectory(traj_in, q_contact, keep_active=False)
    g_pinch = node.close_gentle(0.0, force_n=drawer_force)
    print(f"      Pinched drawer handle (pitch={pitch_deg:.0f}deg, push_in={push_in*1000:+.0f}mm) -> {g_pinch}", flush=True)
    err_pull = node.execute_trajectory(traj_pull, q_end, keep_active=False)
    print(f"      Pulled drawer {pull_m*100:.1f} cm (err {err_pull:.2f} deg).", flush=True)
    node.set_gripper(max(open_width_use + 0.01, 0.055), force_n=1.0)
    if traj_ret is not None:
        node.execute_trajectory(traj_ret, q_ret, keep_active=False)
    return R_fixed, p_handle, p_end, q_ret, p_retract


def execute_drawer_close(
    node: RRTGraspNode,
    kdl: FastKDL,
    R_fixed: np.ndarray,
    p_handle_open: np.ndarray,
    p_handle_closed: np.ndarray,
    n_pull: np.ndarray,
    drawer_force: float,
    vel_scale: float,
    pull_speed: float,
    recorded_close_pose: dict | None = None,
    handle_type: str = "transparent_lip",
) -> float:
    """Close the opened drawer cleanly in a horizontal straight line:
      - red_handle: pre-open 50 mm -> approach in front of red fin -> insert -> gently pinch red handle -> push shut -> gentle release -> retract!
      - transparent_lip: close gripper -> push flat straight back -> retract."""
    h_type = str((recorded_close_pose or {}).get("handle_type") or handle_type)
    tcp_z = handle_tcp_z(h_type)

    if recorded_close_pose and recorded_close_pose.get("R_fixed") and recorded_close_pose.get("p_close_end_m"):
        R_use = np.array(recorded_close_pose["R_fixed"], dtype=float)
        p_open_use = np.array(recorded_close_pose.get("p_handle_open_m", p_handle_open.tolist()), dtype=float)
        p_close_end = np.array(recorded_close_pose["p_close_end_m"], dtype=float)
        q_rec_start = (
            np.array(recorded_close_pose["q_push_start_rad"], dtype=float)
            if recorded_close_pose.get("q_push_start_rad")
            else None
        )
    else:
        R_use = R_fixed
        p_open_use = p_handle_open.copy()
        p_close_end = p_handle_closed.copy()
        q_rec_start = None

    p_close_ret = p_close_end + 0.075 * n_pull
    offset = R_use @ np.array([0.0, 0.0, tcp_z])

    def pose_at(p_tcp):
        T = np.eye(4, dtype=float)
        T[:3, :3] = R_use
        T[:3, 3] = p_tcp - offset
        return T

    # Pick the FARTHEST safely reachable standoff (11 -> 9.5 -> 8 -> 6.5 -> 4.5 cm) in front of the
    # opened drawer so the arm swings to horizontal closing orientation well clear of the drawer & handle!
    p_push_pre = None
    q_push_pre = None
    traj_cin = None
    q_cin = None
    standoff_used = 0.0
    for standoff_m in (0.110, 0.095, 0.080, 0.065, 0.045, 0.035):
        cand_pre = p_open_use + standoff_m * n_pull
        seed_base = (
            np.array([math.atan2(cand_pre[1], max(0.05, cand_pre[0])), 1.55, -0.65, -0.70, 0.0, 0.0])
            if h_type == "red_handle"
            else np.array([math.atan2(cand_pre[1], max(0.05, cand_pre[0])), 1.25, -0.45, -0.60, 0.0, -1.50])
        )
        seeds_c = [s for s in (q_rec_start, node.q, seed_base) if s is not None]
        q_try = None
        for sd in seeds_c:
            q_try = kdl.ik(pose_at(cand_pre), sd)
            if q_try is not None:
                break
        if q_try is None:
            continue
        t_in, _, _ = kdl.cartesian_line(q_try, pose_at(p_open_use), linear_speed_mps=0.15)
        if t_in is None:
            continue
        p_push_pre = cand_pre
        q_push_pre = q_try
        traj_cin = t_in
        q_cin = np.array(t_in.joint_trajectory.points[-1].positions, dtype=float)
        standoff_used = standoff_m
        break

    if q_push_pre is None:
        raise RuntimeError(f"No PyKDL IK for safe drawer close standoff in front of {np.round(p_open_use, 3)}")

    print(
        f"      Close standoff ({h_type}, +{standoff_used*100:.1f}cm clear): "
        f"start={np.round(p_push_pre, 3)} -> handle={np.round(p_open_use, 3)} -> closed={np.round(p_close_end, 3)}",
        flush=True,
    )

    if h_type == "red_handle":
        print("      Red/beige handle close mode: pre-opening -> wide standoff -> straddling fin -> gently pinching -> pushing shut...", flush=True)
        node.set_gripper(RED_HANDLE_OPEN_WIDTH, force_n=1.0)
        traj_to_push, _ = node.plan_rrt_live(node.q, q_push_pre, vel_scale=vel_scale, acc_scale=vel_scale, exclude_centers=[(p_open_use, 0.14)], attach_gripper=True, kdl=kdl)
        traj_cpush, _, _ = kdl.cartesian_line(q_cin, pose_at(p_close_end), linear_speed_mps=pull_speed)
        if traj_cpush is None:
            raise RuntimeError(f"PyKDL red-handle close-push failed to {np.round(p_close_end, 3)}")
        q_close_end = np.array(traj_cpush.joint_trajectory.points[-1].positions, dtype=float)
        traj_cret, _, _ = kdl.cartesian_line(q_close_end, pose_at(p_close_ret), linear_speed_mps=0.19)
        q_close_ret = np.array(traj_cret.joint_trajectory.points[-1].positions, dtype=float) if traj_cret is not None else q_close_end

        node.execute_trajectory(traj_to_push, q_push_pre, keep_active=True)
        node.execute_trajectory(traj_cin, q_cin, keep_active=False)
        node.close_gentle(0.0, force_n=drawer_force)
        err_cpush = node.execute_trajectory(traj_cpush, q_close_end, keep_active=False)
        node.release_gentle(delta_m=0.025, steps=6, step_dt=0.06, force_n=0.95)
        if traj_cret is not None:
            node.execute_trajectory(traj_cret, q_close_ret, keep_active=False)
        return err_cpush

    node.set_gripper(0.0, force_n=drawer_force)
    traj_to_push, _ = node.plan_rrt_live(node.q, q_push_pre, vel_scale=vel_scale, acc_scale=vel_scale, exclude_centers=[(p_open_use, 0.14)], attach_gripper=True, kdl=kdl)
    traj_cpush, _, _ = kdl.cartesian_line(q_push_pre, pose_at(p_close_end), linear_speed_mps=pull_speed)
    if traj_cpush is None:
        raise RuntimeError(f"PyKDL close-push failed to {np.round(p_close_end, 3)}")
    q_close_end = np.array(traj_cpush.joint_trajectory.points[-1].positions, dtype=float)
    traj_cret, _, _ = kdl.cartesian_line(q_close_end, pose_at(p_close_ret), linear_speed_mps=0.19)
    q_close_ret = np.array(traj_cret.joint_trajectory.points[-1].positions, dtype=float) if traj_cret is not None else q_close_end

    node.execute_trajectory(traj_to_push, q_push_pre, keep_active=True)
    err_cpush = node.execute_trajectory(traj_cpush, q_close_end, keep_active=traj_cret is not None)
    if traj_cret is not None:
        node.execute_trajectory(traj_cret, q_close_ret, keep_active=False)
    return err_cpush


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--query", required=True, help="Tabletop object to pick (e.g. 耳机盒, ddc玩具, 黄色钳子)")
    ap.add_argument("--drawer", default="左上", help="Target drawer: 左上/右上/左下/右下 or description")
    ap.add_argument("--pull", type=float, default=0.10, help="Drawer pull distance if drawer is closed (m; default 0.10)")
    ap.add_argument("--push-in", type=float, default=0.0, help="Drawer handle bite depth (m; default 0.0)")
    ap.add_argument("--drawer-z-offset", type=float, default=0.0, help="Drawer handle vertical offset (m; default 0.0)")
    ap.add_argument("--z-offset", type=float, default=0.0, help="Object grasp Z offset (m)")
    ap.add_argument("--place-z-offset", type=float, default=0.0, help="Release Z offset above opened drawer (m)")
    ap.add_argument("--grip-force", type=float, default=DEFAULT_GRIP_FORCE, help="Object pick force N (capped 0.5..1.2 N)")
    ap.add_argument("--drawer-force", type=float, default=1.1, help="Drawer pinch force N (capped 0.5..1.2 N)")
    ap.add_argument("--closeup-dist", type=float, default=round(0.18 + FINGER_EXT_M, 3), help="Close-up height above object before Grasp-Anything (m)")
    ap.add_argument("--no-closeup", action="store_true", help="Skip close-up before Grasp-Anything")
    ap.add_argument("--pre-height", type=float, default=0.09, help="Pre-grasp height above object (m)")
    ap.add_argument("--lift-height", type=float, default=0.12, help="Post-grasp lift height (m)")
    ap.add_argument("--voxel", type=float, default=0.03, help="3D obstacle voxel size (m)")
    ap.add_argument("--vel", type=float, default=0.38, help="RRTConnect joint velocity scaling")
    ap.add_argument("--pull-speed", type=float, default=0.145, help="Drawer straight-line pull/push speed (m/s)")
    ap.add_argument("--front-scan-deg", default=",".join(str(x) for x in DEFAULT_FRONT_SCAN_DEG), help="Front drawer scan pose (deg)")
    ap.add_argument("--table-scan-deg", default=",".join(str(x) for x in DEFAULT_SCAN_DEG), help="Tabletop scan pose (deg)")
    ap.add_argument("--close", action="store_true", help="Push drawer closed after putting the object inside")
    ap.add_argument("--no-return-scan", action="store_true", help="Do not return to tabletop scan pose after finishing")
    ap.add_argument("--use-memory", action="store_true", help="Reuse previously recorded drawer pose/state from drawers_state.json (default: always fresh scan & update memory)")
    ap.add_argument("--no-closeup-handle", action="store_true", help="Skip close-up handle re-localization before pulling drawer")
    ap.add_argument("--no-inspect", action="store_true", help="Skip overhead inspect when refreshing drawer memory")
    ap.add_argument("--no-push-declutter", action="store_true", help="Disable pre-grasp push-aside of close interfering neighbors")
    ap.add_argument("--push-dist", type=float, default=0.045, help="Push-aside stroke distance for close interfering neighbor (m)")
    args = ap.parse_args()

    t_start = time.monotonic()
    RUNTIME.mkdir(parents=True, exist_ok=True)
    drawer_query = DRAWER_ALIASES.get(args.drawer.strip(), args.drawer.strip())
    front_scan_q = np.radians([float(x) for x in args.front_scan_deg.split(",")])
    table_scan_q = np.radians([float(x) for x in args.table_scan_deg.split(",")])
    pick_force = float(np.clip(args.grip_force, MIN_GRIP_FORCE, MAX_GRIP_FORCE))
    drawer_force = float(np.clip(args.drawer_force, MIN_GRIP_FORCE, MAX_GRIP_FORCE))

    kdl = FastKDL()
    vlm = VLMDetector.from_env()
    cache = PerceptionCache()

    rclpy.init()
    node = RRTGraspNode()
    report: dict = {"query": args.query, "drawer": args.drawer, "drawer_query": drawer_query}

    try:
        node.wait_sensors(need_camera=True, timeout=6.0)
        node.open_control_gate()
        node.enter_can_control()
        node.set_scene(clear_planning_scene(BASE_FRAME))

        def scan_drawer_state(tag: str):
            err_cur = float(np.max(np.abs(np.degrees(node.q - front_scan_q))))
            if err_cur > 2.5:
                traj_s, _ = node.plan_rrt_live(node.q, front_scan_q, vel_scale=args.vel, acc_scale=args.vel, kdl=kdl)
                node.execute_trajectory(traj_s, front_scan_q, keep_active=False)
            bgr, depth_mm, k_mat, q_now = node.capture_fresh_rgbd(settle_s=0.16)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            T_bc = kdl.fk(q_now) @ node.T_fw
            pts_w = depth_to_world_cloud(depth_mm, k_mat, T_bc, stride=4)
            tbl_z = estimate_table_z(pts_w, default_z=0.0)
            dets = vlm.detect(rgb, drawer_query)
            if not dets:
                cv2.imwrite(str(RUNTIME / f"drawer_{tag}.jpg"), bgr)
                raise RuntimeError(f"Drawer handle '{drawer_query}' not found during {tag}")
            det = dets[0]
            p_h, n_p, yaw_deg, h_meta = estimate_handle_and_pull_axis(depth_mm, k_mat, T_bc, det.bbox, bgr=bgr, return_meta=True)
            h_type = h_meta["handle_type"]
            p_h[2] = max(tbl_z + 0.030, p_h[2] + args.drawer_z_offset)
            protrusion = estimate_cabinet_protrusion(pts_w, p_h, n_p, tbl_z)
            vlm_open = check_drawer_open_vlm(vlm, bgr, det.bbox, args.drawer)
            ov = draw_drawer_overlay(
                bgr, det.bbox, p_h, yaw_deg, 7.5 if h_type == "red_handle" else 20.0, args.pull,
                extra=f"{tag} ({h_type}): vlm_open={vlm_open['is_open']} ({vlm_open['open_cm_est']:.0f}cm) | prot={protrusion*100:+.1f}cm",
            )
            if h_meta.get("red_bbox"):
                rx0, ry0, rx1, ry1 = h_meta["red_bbox"]
                cv2.rectangle(ov, (rx0, ry0), (rx1, ry1), (0, 255, 0), 2)
            cv2.imwrite(str(RUNTIME / f"drawer_{tag}.jpg"), ov)
            return q_now, p_h, n_p, yaw_deg, tbl_z, protrusion, vlm_open, h_meta

        # =====================================================================
        # Phase 1: Reuse cached drawer memory if available; otherwise scan, pull & verify!
        # =====================================================================
        cached = load_drawer(args.drawer) if args.use_memory else None
        reused_cache = False
        pull_attempts = 0
        already_open = False

        if cached and cached.get("is_open") is True and cached.get("p_handle_open_m") and cached.get("pull_axis_xy"):
            # Fast path 1: Drawer is already recorded as OPEN -> skip front scan, VLM check & pull!
            reused_cache = True
            already_open = True
            p_handle_open = np.array(cached["p_handle_open_m"], dtype=float)
            n_xy = np.array(cached["pull_axis_xy"], dtype=float)
            n_pull = np.array([n_xy[0], n_xy[1], 0.0], dtype=float)
            n_pull /= max(1e-6, float(np.linalg.norm(n_pull)))
            open_depth_m = max(0.06, float(cached.get("open_depth_m") or args.pull))
            p_handle_closed = (
                np.array(cached["p_handle_closed_m"], dtype=float)
                if cached.get("p_handle_closed_m")
                else (p_handle_open - open_depth_m * n_pull)
            )
            handle_type = str(cached.get("handle_type", "transparent_lip"))
            pitch_cached = float(cached.get("pitch_deg", 7.5 if handle_type == "red_handle" else 20.0))
            R_drawer_fixed = handle_rotation(handle_type, pitch_cached, n_pull[:2])
            print(
                f"[1/5] Reusing cached OPEN drawer '{args.drawer}' (updated {cached.get('updated_at', '?')}): "
                f"open_front={np.round(p_handle_open, 4)}, depth={open_depth_m*100:.1f}cm -> skipping front scan & pull!",
                flush=True,
            )
        else:
            if cached and cached.get("p_handle_closed_m") and cached.get("pull_axis_xy"):
                # Fast path 2: Drawer geometry cached & currently closed -> skip initial front scan + VLM!
                reused_cache = True
                p_handle_init = np.array(cached["p_handle_closed_m"], dtype=float)
                n_xy = np.array(cached["pull_axis_xy"], dtype=float)
                n_pull = np.array([n_xy[0], n_xy[1], 0.0], dtype=float)
                n_pull /= max(1e-6, float(np.linalg.norm(n_pull)))
                handle_type = str(cached.get("handle_type", "transparent_lip"))
                yaw_deg = float(cached.get("pull_yaw_deg", math.degrees(math.atan2(-n_pull[1], -n_pull[0]))))
                table_z_front = 0.0
                already_open = False
                print(
                    f"[1/5] Reusing cached CLOSED drawer '{args.drawer}' (updated {cached.get('updated_at', '?')}): "
                    f"closed_handle={np.round(p_handle_init, 4)} -> skipping initial front scan!",
                    flush=True,
                )
            else:
                print(f"[1/5] Checking whether drawer '{args.drawer}' is already open...", flush=True)
                _, p_handle_init, n_pull, yaw_deg, table_z_front, prot_init, vlm_init, h_meta = scan_drawer_state("check_before")
                handle_type = h_meta["handle_type"]
                # suyiiyii 12-07 (owner chose option 1): the handle's offset from the remembered CLOSED handle along the pull axis
                # decides open (protrusion read +4.0 cm and VLM said closed for a drawer pulled ~7 cm, 12:13); else the old rule
                _mem = load_drawer(args.drawer) or {}
                _out_cm = None
                if _mem.get("p_handle_closed_m"):
                    _out_cm = 100.0 * float(np.dot((p_handle_init - np.array(_mem["p_handle_closed_m"], dtype=float))[:2], n_pull[:2]))
                already_open = bool((_out_cm is not None and _out_cm >= 4.0) or (vlm_init["is_open"] and (prot_init >= 0.035 or vlm_init["open_cm_est"] >= 5.0)))
                print(f"      Open check: handle {None if _out_cm is None else round(_out_cm, 1)} cm out from remembered closed -> already_open={already_open}", flush=True)
                print(
                    f"      Before check ({handle_type}): 3D={np.round(p_handle_init, 4)} | yaw={yaw_deg:.1f}deg ({h_meta['axis_debug']}) | "
                    f"protrusion={prot_init*100:+.1f}cm | VLM is_open={vlm_init['is_open']} (~{vlm_init['open_cm_est']:.0f}cm)",
                    flush=True,
                )

            R_drawer_fixed = handle_rotation(handle_type, float((cached or {}).get("pitch_deg", 7.5 if handle_type == "red_handle" else 20.0)), n_pull[:2])
            p_handle_closed = p_handle_init.copy()
            p_handle_open = p_handle_init.copy()

            close_pose_rec = None
            fresh_drop_pose = None
            fresh_inspection = None

            if already_open:
                open_depth_m = max(0.06, min(args.pull, max(prot_init, vlm_init["open_cm_est"] * 0.01)))
                p_handle_closed = p_handle_open - open_depth_m * n_pull
                if _out_cm is not None and _out_cm >= 4.0:  # suyiiyii 12-07: keep the remembered closed handle (prot underestimates the opening, 9.9 vs 14.1 cm)
                    p_handle_closed = np.array(_mem["p_handle_closed_m"], dtype=float)
                print(f"      Drawer '{args.drawer}' is ALREADY OPEN (~{open_depth_m*100:.1f} cm). Going straight to inspect...", flush=True)
                if not args.no_inspect:
                    fresh_inspection, fresh_drop_pose, _ = run_overhead_inspect(
                        node, kdl, vlm, args.drawer, p_handle_closed, p_handle_open, n_pull, open_depth_m,
                        node.q, table_z_front, vel_scale=args.vel, save_path=RUNTIME / "drawer_inside.jpg",
                    )
                    report["inspection"] = fresh_inspection
                    if fresh_drop_pose is not None:
                        report["drop_pose"] = fresh_drop_pose
                save_drawer(args.drawer, {
                    "is_open": True,
                    "open_depth_m": round(open_depth_m, 4),
                    "p_handle_closed_m": np.round(p_handle_closed, 4).tolist(),
                    "p_handle_open_m": np.round(p_handle_open, 4).tolist(),
                    "pull_axis_xy": np.round(n_pull[:2], 4).tolist(),
                    "pull_yaw_deg": round(yaw_deg, 2),
                    "handle_type": handle_type,
                    "drop_pose": fresh_drop_pose,
                    "inspection": fresh_inspection,
                }, source="put_in_drawer.inspect_already_open")
            else:
                confirmed_open = False
                for attempt, push_in_try in enumerate((args.push_in, args.push_in + 0.008), 1):
                    pull_attempts = attempt
                    print(
                        f"[2/5] Drawer '{args.drawer}' is closed -> pulling open {args.pull*100:.0f} cm (attempt {attempt}, push_in={push_in_try*1000:+.0f}mm)...",
                        flush=True,
                    )
                    R_drawer_fixed, p_handle_closed, p_pulled_est, q_pulled_ret, p_pulled_ret = execute_drawer_pull_once(
                        node, kdl, vlm, drawer_query, table_z_front,
                        node.q, p_handle_init, n_pull,
                        pull_m=args.pull, pre_dist=0.115, push_in=push_in_try,
                        open_width=0.032, drawer_force=drawer_force,
                        vel_scale=args.vel, pull_speed=args.pull_speed,
                        z_offset=args.drawer_z_offset, do_closeup=(not args.no_closeup_handle), handle_type=handle_type,
                    )
                    p_handle_open = p_pulled_est
                    open_depth_m = float(args.pull)
                    close_pose_rec = {
                        "q_push_start_rad": [round(float(x), 5) for x in q_pulled_ret],
                        "p_push_start_m": np.round(p_pulled_ret, 4).tolist(),
                        "p_close_end_m": np.round(p_handle_closed, 4).tolist(),
                        "p_close_retract_m": np.round(p_handle_closed + 0.045 * n_pull, 4).tolist(),
                        "p_handle_open_m": np.round(p_handle_open, 4).tolist(),
                        "R_fixed": np.round(R_drawer_fixed, 6).tolist(),
                        "handle_type": handle_type,
                    }
                    # Go STRAIGHT to overhead inspect (no redundant return to front scan!) to verify open + measure drop_pose!
                    if not args.no_inspect:
                        fresh_inspection, fresh_drop_pose, _ = run_overhead_inspect(
                            node, kdl, vlm, args.drawer, p_handle_closed, p_handle_open, n_pull, open_depth_m,
                            q_pulled_ret, table_z_front, vel_scale=args.vel, save_path=RUNTIME / "drawer_inside.jpg",
                        )
                        if fresh_inspection.get("is_open", False):
                            confirmed_open = True
                            report["inspection"] = fresh_inspection
                            if fresh_drop_pose is not None:
                                report["drop_pose"] = fresh_drop_pose
                            break
                        print("      [WARN] Overhead inspect says drawer is NOT open yet; retrying pull with +8mm deeper bite...", flush=True)
                    else:
                        confirmed_open = True
                        break

                if not confirmed_open:
                    raise RuntimeError(
                        f"Drawer '{args.drawer}' could not be confirmed open in overhead inspect after {pull_attempts} attempts! "
                        f"Aborting before pick so object is not dropped on a closed drawer."
                    )
                print(f"      CONFIRMED OPEN via overhead inspect! Saving drawer memory (front={np.round(p_handle_open, 4)}, depth={open_depth_m*100:.1f}cm).", flush=True)
                save_drawer(args.drawer, {
                    "is_open": True,
                    "open_depth_m": round(open_depth_m, 4),
                    "p_handle_closed_m": np.round(p_handle_closed, 4).tolist(),
                    "p_handle_open_m": np.round(p_handle_open, 4).tolist(),
                    "pull_axis_xy": np.round(n_pull[:2], 4).tolist(),
                    "pull_yaw_deg": round(yaw_deg, 2),
                    "handle_type": handle_type,
                    "close_pose": close_pose_rec,
                    "drop_pose": fresh_drop_pose,
                    "inspection": fresh_inspection,
                }, source="put_in_drawer.inspect_verified")

        report["drawer_phase"] = {
            "reused_cache": reused_cache,
            "already_open": already_open,
            "pull_attempts": pull_attempts,
            "p_handle_closed_m": np.round(p_handle_closed, 4).tolist(),
            "p_handle_open_m": np.round(p_handle_open, 4).tolist(),
            "open_depth_m": round(open_depth_m, 4),
            "pull_axis_xy": np.round(n_pull[:2], 4).tolist(),
        }

        # Select drop_pose & close_pose (fresh from inspect above, or from --use-memory cache)
        need_refresh_memory = not (args.use_memory and reused_cache and already_open)
        mem_now = load_drawer(args.drawer) or {}
        recorded_drop = locals().get("fresh_drop_pose") if need_refresh_memory else mem_now.get("drop_pose")
        recorded_close = locals().get("close_pose_rec") if pull_attempts > 0 else (mem_now.get("close_pose") if args.use_memory else None)
        if recorded_drop and recorded_drop.get("p_drop_above_m") and recorded_drop.get("p_drop_release_m"):
            p_drop_pre = np.array(recorded_drop["p_drop_above_m"], dtype=float)
            p_drop = np.array(recorded_drop["p_drop_release_m"], dtype=float)
            p_drop[2] += args.place_z_offset
            print(
                f"      Reusing inspect-recorded drop_pose: above={np.round(p_drop_pre, 4)} -> release={np.round(p_drop, 4)}",
                flush=True,
            )
        else:
            mid_back = 0.035 + min(0.050, max(0.036, 0.36 * open_depth_m))
            p_drop_xy = p_handle_open - mid_back * n_pull
            p_drop_pre = np.array([p_drop_xy[0], p_drop_xy[1], p_handle_open[2] + 0.105], dtype=float)
            p_drop = np.array([p_drop_xy[0], p_drop_xy[1], p_handle_open[2] + 0.042 + args.place_z_offset], dtype=float)
        report["drawer_drop_pose"] = {
            "reused_inspect_drop_pose": bool(recorded_drop),
            "p_drop_above_m": np.round(p_drop_pre, 4).tolist(),
            "p_drop_release_m": np.round(p_drop, 4).tolist(),
        }

        # =====================================================================
        # Phase 2: Move to tabletop global scan pose & pick target object (reusing grasp_anything!)
        # =====================================================================
        print(f"[3/5] Moving to tabletop scan pose & picking '{args.query}' (Grasp-Anything + RRTConnect)...", flush=True)
        err_tbl = float(np.max(np.abs(np.degrees(node.q - table_scan_q))))
        if err_tbl > 2.5:
            traj_t, _ = node.plan_rrt_live(node.q, table_scan_q, vel_scale=args.vel, acc_scale=args.vel, kdl=kdl)
            node.execute_trajectory(traj_t, table_scan_q, keep_active=False)

        bgr, depth_mm, k_mat, q_scan = node.capture_fresh_rgbd(settle_s=0.16)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        T_bf_scan = kdl.fk(q_scan)
        T_bc = T_bf_scan @ node.T_fw
        pts_world = filter_self_points(depth_to_world_cloud(depth_mm, k_mat, T_bc, stride=4), T_bf_scan)
        table_z = estimate_table_z(pts_world, default_z=0.0)
        if node.mapper_alive():
            node.set_mapper_mask(exclude_centers=None, attach_gripper=True)
        else:
            voxels_full = voxelize_obstacles(pts_world, table_z, voxel_size=args.voxel)
            node.set_scene(build_planning_scene(table_z, voxels_full, args.voxel, attach_gripper=True))

        det = cache.detect_coarse(rgb, args.query)
        if det is None:
            cv2.imwrite(str(RUNTIME / "table_scan_miss.jpg"), bgr)
            raise RuntimeError(f"Tabletop object '{args.query}' not found in tabletop view!")
        u_c = 0.5 * (det.bbox[0] + det.bbox[2])
        v_c = 0.5 * (det.bbox[1] + det.bbox[3])
        d_coarse = sample_robust_depth(depth_mm, u_c, v_c, mask=det.mask, k_mat=k_mat, T_bc=T_bc, table_z=table_z, bbox=det.bbox)
        fx, fy, cx, cy = float(k_mat[0, 0]), float(k_mat[1, 1]), float(k_mat[0, 2]), float(k_mat[1, 2])
        p_coarse = T_bc[:3, :3] @ np.array([(u_c - cx) * d_coarse / fx, (v_c - cy) * d_coarse / fy, d_coarse]) + T_bc[:3, 3]
        print(f"      Detected '{args.query}' ({det.label}, {det.score:.2f}) at {np.round(p_coarse, 3)} m.", flush=True)

        bgr_act, rgb_act, depth_act, q_act, T_bf_act, T_bc_act = bgr, rgb, depth_mm, q_scan, T_bf_scan, T_bc
        if not args.no_closeup:
            sol_cu = node.solve_closeup_camera_ik(p_coarse, q_scan, dist_m=args.closeup_dist, avoid_collisions=True)
            traj_cu = None
            if sol_cu is not None:
                q_cu, _, _ = sol_cu
                try:
                    traj_cu, _ = node.plan_rrt_live(q_scan, q_cu, vel_scale=args.vel, acc_scale=args.vel, table_z=table_z, exclude_centers=[(p_coarse, 0.08)], attach_gripper=True, kdl=kdl)
                except Exception as e_cu:
                    print(f"      [Close-up Retry] Close-up RRT failed ({e_cu}) -> skipping close-up, grasping from scan view.", flush=True)
                    traj_cu = None
            if traj_cu is not None:
                node.execute_trajectory(traj_cu, q_cu, keep_active=False)
                bgr_act, depth_act, k_mat, q_act = node.capture_fresh_rgbd(settle_s=0.14)
                rgb_act = cv2.cvtColor(bgr_act, cv2.COLOR_BGR2RGB)
                T_bf_act = kdl.fk(q_act)
                T_bc_act = T_bf_act @ node.T_fw
                p_in_cam = np.linalg.inv(T_bc_act) @ np.append(p_coarse, 1.0)
                proj_uv = (
                    (float(k_mat[0, 0] * p_in_cam[0] / p_in_cam[2] + k_mat[0, 2]),
                     float(k_mat[1, 1] * p_in_cam[1] / p_in_cam[2] + k_mat[1, 2]))
                    if p_in_cam[2] > 0.05 else None
                )
                exp_s_px = exp_a_px = None
                if det is not None and p_in_cam[2] > 0.05:
                    c_bw = max(1, det.bbox[2] - det.bbox[0])
                    c_bh = max(1, det.bbox[3] - det.bbox[1])
                    scale_cu = float(d_coarse) / max(0.06, float(p_in_cam[2]))
                    exp_s_px = float(min(c_bw, c_bh)) * scale_cu
                    exp_a_px = float(c_bw * c_bh) * (scale_cu * scale_cu)
                det_cu, cu_src = cache.detect_closeup_fast(
                    rgb_act, args.query, proj_uv, expected_short_px=exp_s_px, expected_area_px=exp_a_px
                )
                if det_cu is not None:
                    det = det_cu
                    print(f"      Close-up target ({cu_src}): bbox={det.bbox}", flush=True)

        g2d = cache.ga.predict(rgb_act, target_bbox=det.bbox, target_mask=det.mask)
        depth_m = sample_robust_depth(depth_act, g2d.u, g2d.v, mask=det.mask, k_mat=k_mat, T_bc=T_bc_act, table_z=table_z, bbox=det.bbox)
        fx, fy, cx, cy = float(k_mat[0, 0]), float(k_mat[1, 1]), float(k_mat[0, 2]), float(k_mat[1, 2])
        p_cam = np.array([(g2d.u - cx) * depth_m / fx, (g2d.v - cy) * depth_m / fy, depth_m], dtype=float)
        p_grasp = T_bc_act[:3, :3] @ p_cam + T_bc_act[:3, 3]

        # Height-adaptive low-object descent (same logic as rrt_grasp.py)
        z_surface = float(p_grasp[2])
        obj_height = max(0.0, z_surface - table_z)
        if obj_height < 0.035:
            z_auto = table_z + 0.018
        else:
            z_auto = max(z_surface - min(0.014, obj_height * 0.40), table_z + 0.020)
        p_grasp[2] = max(z_auto + args.z_offset, table_z + 0.014)

        ang_use, width_m, open_width_m, obj_width_m = compute_grasp_opening_and_angle(g2d, det, depth_m, fx)
        v_open_cam = np.array([math.cos(ang_use), -math.sin(ang_use), 0.0], dtype=float)
        v_open_world = T_bc_act[:3, :3] @ v_open_cam

        cv2.imwrite(
            str(RUNTIME / "grasp_overlay.jpg"),
            draw_grasp_overlay(
                bgr_act, g2d, target_bbox=det.bbox, target_mask=det.mask, label=det.label,
                extra_lines=[f"Pick -> Drawer '{args.drawer}' | world={np.round(p_grasp, 3)} | drop={np.round(p_drop, 3)}"],
            ),
        )

        # =====================================================================
        # Phase 2.5: Pre-grasp neighbor declutter — push close interfering object aside
        # =====================================================================
        if not args.no_push_declutter:
            x_lim_drawer = min(0.42, float(p_handle_closed[0]) - 0.08)
            immov_drawer = [(p_handle_closed, 0.15)]
            for push_i in range(2):
                nb = detect_interfering_neighbor(
                    depth_act,
                    k_mat,
                    T_bf_act,
                    node.T_fw,
                    table_z,
                    det.bbox,
                    det.mask,
                    p_grasp,
                    v_open_world[:2],
                    open_width_m,
                    bgr=bgr_act,
                    x_max_movable=x_lim_drawer,
                    immovable_zones=immov_drawer,
                )
                if nb is None:
                    if push_i == 0:
                        print("      [Declutter] Grasp zone clear -> proceeding directly to grasp.", flush=True)
                    else:
                        print(f"      [Declutter] Grasp zone cleared after {push_i} push(es)!", flush=True)
                    break

                push_plan = plan_push_aside(
                    node,
                    kdl,
                    nb,
                    p_grasp,
                    table_z,
                    q_act,
                    push_dist_m=args.push_dist,
                    x_bounds=(0.14, x_lim_drawer),
                    immovable_zones=immov_drawer,
                )
                draw_declutter_overlay(
                    bgr_act, k_mat, T_bc_act, det.bbox, nb, push_plan, RUNTIME / "declutter_push.jpg"
                )
                if push_plan is None:
                    print(
                        f"      [Declutter] Close neighbor ({nb['min_finger_dist_m']*100:.1f} cm) found, "
                        f"no safe push IK -> proceeding carefully to grasp.",
                        flush=True,
                    )
                    break

                print(
                    f"      [Declutter] Close neighbor ({nb['min_finger_dist_m']*100:.1f} cm from finger, "
                    f"h={nb['height_m']*100:.1f} cm) -> pushing {push_plan['stroke_m']*100:.1f} cm away...",
                    flush=True,
                )
                res_push = execute_push_declutter(
                    node, kdl, push_plan, q_act, table_z, vel_scale=args.vel, voxel_size=args.voxel
                )
                print(f"      [Declutter] Push {push_i+1} done in {res_push['elapsed_s']:.2f}s -> re-perceiving target...", flush=True)

                bgr_act, depth_act, k_mat, q_act = node.capture_fresh_rgbd(settle_s=0.14)
                rgb_act = cv2.cvtColor(bgr_act, cv2.COLOR_BGR2RGB)
                T_bf_act = kdl.fk(q_act)
                T_bc_act = T_bf_act @ node.T_fw
                pts_post = filter_self_points(depth_to_world_cloud(depth_act, k_mat, T_bc_act, stride=4), T_bf_act)
                if len(pts_post):
                    pts_world = pts_post
                    voxels_full = voxelize_obstacles(pts_world, table_z, voxel_size=args.voxel)
                    node.set_scene(build_planning_scene(table_z, voxels_full, args.voxel, attach_gripper=True))
                p_in_re = np.linalg.inv(T_bc_act) @ np.append(p_grasp, 1.0)
                proj_re = (
                    (float(k_mat[0, 0] * p_in_re[0] / p_in_re[2] + k_mat[0, 2]),
                     float(k_mat[1, 1] * p_in_re[1] / p_in_re[2] + k_mat[1, 2]))
                    if p_in_re[2] > 0.05 else None
                )
                det_re, _ = cache.detect_closeup_fast(rgb_act, args.query, proj_re)
                if det_re is not None:
                    det = det_re
                g2d = cache.ga.predict(rgb_act, target_bbox=det.bbox, target_mask=det.mask)
                depth_m = sample_robust_depth(depth_act, g2d.u, g2d.v, mask=det.mask, k_mat=k_mat, T_bc=T_bc_act, table_z=table_z, bbox=det.bbox)
                fx, fy, cx, cy = float(k_mat[0, 0]), float(k_mat[1, 1]), float(k_mat[0, 2]), float(k_mat[1, 2])
                p_cam = np.array([(g2d.u - cx) * depth_m / fx, (g2d.v - cy) * depth_m / fy, depth_m], dtype=float)
                p_grasp = T_bc_act[:3, :3] @ p_cam + T_bc_act[:3, 3]
                z_surface = float(p_grasp[2])
                obj_height = max(0.0, z_surface - table_z)
                z_auto = (table_z + 0.018) if obj_height < 0.035 else max(z_surface - min(0.014, obj_height * 0.40), table_z + 0.020)
                p_grasp[2] = max(z_auto + args.z_offset, table_z + 0.014)
                ang_use, width_m, open_width_m, obj_width_m = compute_grasp_opening_and_angle(g2d, det, depth_m, fx)
                v_open_cam = np.array([math.cos(ang_use), -math.sin(ang_use), 0.0], dtype=float)
                v_open_world = T_bc_act[:3, :3] @ v_open_cam
                cv2.imwrite(
                    str(RUNTIME / "grasp_overlay.jpg"),
                    draw_grasp_overlay(
                        bgr_act, g2d, target_bbox=det.bbox, target_mask=det.mask, label=det.label,
                        extra_lines=[f"Post-declutter -> Drawer {args.drawer} | world={np.round(p_grasp, 3)}"],
                    ),
                )

        # =====================================================================
        # Phase 3: Plan pick -> carry -> drop into opened drawer!
        # =====================================================================
        print("[4/5] Planning fast multi-angle pick & drop-into-drawer trajectories...", flush=True)
        lift_z = max(p_grasp[2] + args.lift_height, p_drop_pre[2])
        p_lift = np.array([p_grasp[0], p_grasp[1], lift_z], dtype=float)

        t_ik = time.monotonic()
        pair, traj_pre, dur_pre = node.plan_grasp_approach_with_retry(
            q_act, p_grasp, v_open_world[:2], args.pre_height, table_z=table_z,
            vel_scale=args.vel, acc_scale=args.vel, pts_world=pts_world, voxel_size=args.voxel,
        )
        q_pre, q_grasp, p_pre = pair["q_pre"], pair["q_grasp"], pair["p_pre"]
        print(
            f"      Multi-angle IK+RRT ({1000*(time.monotonic()-t_ik):.0f} ms): tilt={pair['tilt_deg']:.0f}deg yaw={pair.get('yaw_relief_deg',0):+.0f}deg | "
            f"pre={np.round(p_pre, 3)} -> grasp={np.round(p_grasp, 3)} | kdl_approach={'OK' if pair['traj_grasp_kdl'] else 'RRT'} | move={dur_pre:.2f}s",
            flush=True,
        )

        if node.mapper_alive():
            node.set_mapper_mask(exclude_centers=[(p_grasp, 0.11)], attach_gripper=False)
        else:
            voxels_descend = voxelize_obstacles(pts_world, table_z, voxel_size=args.voxel, exclude_center=p_grasp, exclude_radius_xy=0.11)
            node.set_scene(build_planning_scene(table_z, voxels_descend, args.voxel, attach_gripper=False))
        if pair["traj_grasp_kdl"] is not None:
            traj_grasp = pair["traj_grasp_kdl"]
        else:
            traj_grasp, _ = node.plan_rrt_connect(q_pre, q_grasp, vel_scale=min(0.22, args.vel), acc_scale=min(0.22, args.vel))

        T_lift_same = pair["T_grasp"].copy()
        T_lift_same[:3, 3] = p_lift - T_lift_same[:3, :3] @ np.array([0.0, 0.0, GRASP_PAD_Z])
        q_lift_same = kdl.ik(T_lift_same, q_grasp)
        traj_lift = None
        if q_lift_same is not None and float(np.max(np.abs(np.degrees(q_lift_same - q_grasp)))) <= 60.0:
            tl, frac_l, _ = kdl.cartesian_line(q_grasp, T_lift_same, linear_speed_mps=0.22, step_m=0.005, max_joint_step_deg=12.0, min_dur_s=0.30)
            if tl is not None and frac_l >= 0.999:
                q_lift = q_lift_same
                traj_lift = tl
        if traj_lift is None:
            sol_lift = node.solve_grasp_ik(p_lift, v_open_world[:2], q_grasp, avoid_collisions=True, table_z=table_z)
            q_lift = sol_lift[0] if sol_lift is not None else q_pre
            traj_lift, _ = node.plan_rrt_connect(q_grasp, q_lift, vel_scale=args.vel, acc_scale=args.vel)

        # Ensure release height stays comfortably above drawer rim (even if loaded from older memory)
        z_min_rel = float(p_handle_closed[2]) + 0.040 + args.place_z_offset
        if float(p_drop[2]) < z_min_rel:
            p_drop = p_drop.copy()
            p_drop_pre = p_drop_pre.copy()
            p_drop[2] = z_min_rel
            p_drop_pre[2] = max(float(p_drop_pre[2]), float(p_drop[2]) + 0.065)

        # Build FULL MoveIt PlanningScene with BOTH tabletop voxels AND explicit 3D drawer cabinet
        # + protruding upper-row handle guard BEFORE solving vertical drop & carry RRT!
        voxels_carry = voxelize_obstacles(pts_world, table_z, voxel_size=args.voxel, exclude_center=p_drop, exclude_radius_xy=0.07)
        drawer_guard = (p_handle_closed, n_pull)
        node.set_scene(build_planning_scene(table_z, voxels_carry, args.voxel, attach_gripper=True, drawer_guard=drawer_guard))

        # Strictly vertical top-down drop & bottom-up lift, camera-away & FCL collision-verified against upper handle!
        R_carry = kdl.fk(q_lift)[:3, :3]
        R_pref = (
            np.array(recorded_drop["T_flange_above"], dtype=float)[:3, :3]
            if (recorded_drop and recorded_drop.get("T_flange_above"))
            else R_carry
        )
        drop_sol = solve_vertical_drop_pair(
            kdl, p_drop_pre, p_drop, q_lift,
            preferred_open_xy=v_open_world[:2],
            preferred_R=R_carry,
            n_pull=n_pull,
            state_valid_fn=node.check_state_valid,
        )
        if drop_sol is None and recorded_drop and recorded_drop.get("T_flange_above"):
            drop_sol = solve_vertical_drop_pair(
                kdl, p_drop_pre, p_drop, q_lift,
                preferred_open_xy=v_open_world[:2],
                preferred_R=R_pref,
                n_pull=n_pull,
                state_valid_fn=node.check_state_valid,
            )
        if drop_sol is None:
            raise RuntimeError(f"No collision-free vertical PyKDL drop path for above={np.round(p_drop_pre, 3)} -> release={np.round(p_drop, 3)}")

        q_drop_pre = drop_sol["q_above"]
        q_drop = drop_sol["q_release"]
        traj_drop_down = drop_sol["traj_down"]  # strictly vertical straight down (dx=0, dy=0)
        traj_drop_up = drop_sol["traj_up"]      # strictly vertical straight up (dx=0, dy=0)
        print(
            f"      Vertical drop path ready (tilt={drop_sol['tilt_deg']:.0f}deg, cam_away={drop_sol.get('cam_align', 1.0):+.2f}, "
            f"down={len(traj_drop_down.joint_trajectory.points)}pts, up={len(traj_drop_up.joint_trajectory.points)}pts): "
            f"above={np.round(p_drop_pre, 3)} <-> release={np.round(p_drop, 3)}",
            flush=True,
        )

        # High-altitude collision-free transit q_lift -> q_drop_pre WITH explicit upper-handle guard active!
        traj_to_drawer = None
        try:
            traj_to_drawer, _ = node.plan_rrt_connect(q_lift, q_drop_pre, vel_scale=args.vel, acc_scale=args.vel, allow_scene_fallback=False)
        except Exception:
            for yaw_alt in (45.0, -45.0, 90.0, -90.0):
                ca, sa = math.cos(math.radians(yaw_alt)), math.sin(math.radians(yaw_alt))
                v_alt = np.array([ca * v_open_world[0] - sa * v_open_world[1], sa * v_open_world[0] + ca * v_open_world[1]], dtype=float)
                alt_sol = solve_vertical_drop_pair(
                    kdl, p_drop_pre, p_drop, q_lift,
                    preferred_open_xy=v_alt, preferred_R=None, n_pull=n_pull, state_valid_fn=node.check_state_valid,
                )
                if alt_sol is None:
                    continue
                try:
                    traj_to_drawer, _ = node.plan_rrt_connect(q_lift, alt_sol["q_above"], vel_scale=args.vel, acc_scale=args.vel, allow_scene_fallback=False)
                    q_drop_pre, q_drop = alt_sol["q_above"], alt_sol["q_release"]
                    traj_drop_down, traj_drop_up = alt_sol["traj_down"], alt_sol["traj_up"]
                    print(f"      [RRT Multi-Angle] Carry to drawer succeeded with alt drop yaw {yaw_alt:+.0f}deg!", flush=True)
                    break
                except Exception:
                    continue
        if traj_to_drawer is None:
            # Keep drawer_guard ACTIVE even on fallback — only relax noisy tabletop voxels!
            node.set_scene(build_planning_scene(table_z, np.zeros((0, 3), dtype=np.float32), args.voxel, attach_gripper=True, drawer_guard=drawer_guard))
            traj_to_drawer, _ = node.plan_rrt_connect(q_lift, q_drop_pre, vel_scale=args.vel, acc_scale=args.vel, allow_scene_fallback=True)

        # =====================================================================
        # Phase 4: Execute pick -> place into drawer -> optional close -> return to scan
        # =====================================================================
        print(f"[5/5] Executing pick '{args.query}' -> drop into drawer '{args.drawer}'...", flush=True)
        node.set_gripper(open_width_m, force_n=DEFAULT_GRIP_FORCE)
        node.execute_trajectory(traj_pre, q_pre, keep_active=True)
        node.execute_trajectory(traj_grasp, q_grasp, keep_active=False)
        g_close = node.close_gentle(0.0, force_n=pick_force)
        print(f"      Picked '{args.query}' -> {g_close}", flush=True)

        node.execute_trajectory(traj_lift, q_lift, keep_active=True)
        node.execute_trajectory(traj_to_drawer, q_drop_pre, keep_active=True)
        node.execute_trajectory(traj_drop_down, q_drop, keep_active=False)
        g_rel = node.release_gentle(delta_m=0.018, steps=8, step_dt=0.075, force_n=0.9)
        print(f"      Released '{args.query}' inside drawer '{args.drawer}' -> {g_rel}", flush=True)
        node.execute_trajectory(traj_drop_up, q_drop_pre, keep_active=False)

        cur_mem = load_drawer(args.drawer) or {}
        placed_hist = list(cur_mem.get("placed_items", []))
        placed_hist.append({"item": args.query, "at": time.strftime("%Y-%m-%d %H:%M:%S")})
        save_drawer(args.drawer, {"last_placed": args.query, "placed_items": placed_hist[-20:]}, source="put_in_drawer.placed")

        if args.close:
            print(f"      Closing drawer '{args.drawer}'...", flush=True)
            node.set_scene(clear_planning_scene(BASE_FRAME))
            err_cl = execute_drawer_close(
                node, kdl, R_drawer_fixed, p_handle_open, p_handle_closed, n_pull,
                drawer_force=drawer_force, vel_scale=args.vel, pull_speed=args.pull_speed,
                recorded_close_pose=recorded_close,
                handle_type=handle_type,
            )
            print(f"      Drawer '{args.drawer}' closed (err {err_cl:.2f} deg).", flush=True)
            report["drawer_closed"] = {"ok": True, "err_deg": round(err_cl, 2)}
            save_drawer(args.drawer, {"is_open": False, "open_depth_m": 0.0}, source="put_in_drawer.close")

        if not args.no_return_scan:
            traj_ret_scan, _ = node.plan_rrt_live(node.q, table_scan_q, vel_scale=args.vel, acc_scale=args.vel, table_z=table_z, kdl=kdl)
            err_rs = node.execute_trajectory(traj_ret_scan, table_scan_q, keep_active=False)
            print(f"      Returned to global tabletop scan pose (err {err_rs:.2f} deg).", flush=True)

        report["total_time_s"] = round(time.monotonic() - t_start, 2)
        (RUNTIME / "result.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        print(f"[DONE] Put '{args.query}' into drawer '{args.drawer}' in {report['total_time_s']:.2f}s!", flush=True)
    finally:
        node.release_arm_controller()
        node.close_control_gate()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
