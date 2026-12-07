"""Pre-Grasp Neighbor Side-Push (Declutter) for PiPER-X + agx_gripper.

Before grasping a tabletop target, inspects the live RGB-D frame around the gripper
finger landing zone. If a movable neighboring object is sitting close enough to interfere
with the parallel gripper jaws:
  1. Accurately segments the neighbor using height + 2D morphological cleanup + Lab color
     contrast against the tabletop (eliminating stereo shadow halos and single-pixel speckles)
  2. Plans a SIDE-PUSH entry: finds an open side flank where the closed gripper can descend
     onto 100% VERIFIED EMPTY TABLETOP (>= 2.2 cm clear of ALL objects — never plunging into
     the neighbor or the target!) and sweeps the neighbor cleanly away along a horizontal
     PyKDL Cartesian straight line
  3. Returns to the viewing pose so the caller re-captures fresh RGB-D, refreshes
     pre-planning obstacle voxels, and re-detects the exact grasp pose!
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import cv2
import numpy as np

from cloud_scene import FINGER_EXT_M

FINGERTIP_Z = 0.1425 + FINGER_EXT_M
GRASP_PAD_Z = FINGERTIP_Z - 0.020


def _target_pixel_mask(
    h: int,
    w: int,
    target_bbox: tuple[int, int, int, int] | None,
    target_mask: np.ndarray | None,
    dilate_px: int = 8,
) -> np.ndarray:
    """Build boolean pixel mask of the target object (dilated slightly for RGB-D edge alignment)."""
    m = np.zeros((h, w), dtype=np.uint8)
    if target_mask is not None:
        if target_mask.shape[:2] != (h, w):
            tm = cv2.resize(target_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        else:
            tm = (target_mask > 0).astype(np.uint8)
        m = tm * 255
        if dilate_px > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
            m = cv2.dilate(m, k)
    elif target_bbox is not None:
        x0, y0, x1, y1 = [int(round(v)) for v in target_bbox]
        pad = max(4, dilate_px // 2)
        m[max(0, y0 - pad):min(h, y1 + pad), max(0, x0 - pad):min(w, x1 + pad)] = 255
    return m > 0


def _project_world_to_uv(
    p_w: np.ndarray, k_mat: np.ndarray, T_cb: np.ndarray
) -> tuple[int, int] | None:
    pc = T_cb[:3, :3] @ p_w + T_cb[:3, 3]
    if pc[2] <= 0.03:
        return None
    u = int(round(float(k_mat[0, 0] * pc[0] / pc[2] + k_mat[0, 2])))
    v = int(round(float(k_mat[1, 1] * pc[1] / pc[2] + k_mat[1, 2])))
    return (u, v)


def detect_interfering_neighbor(
    depth_mm: np.ndarray,
    k_mat: np.ndarray,
    T_bf: np.ndarray,
    T_fw: np.ndarray,
    table_z: float,
    target_bbox: tuple[int, int, int, int] | None,
    target_mask: np.ndarray | None,
    p_grasp: np.ndarray,
    v_open_xy: np.ndarray,
    open_width_m: float,
    bgr: np.ndarray | None = None,
    x_max_movable: float = 0.445,
    immovable_zones: list[tuple[np.ndarray, float]] | None = None,
    min_height_m: float = 0.012,
    max_height_m: float = 0.14,
    finger_margin_m: float = 0.032,
    close_radius_m: float = 0.070,
) -> dict | None:
    """Accurately detect whether a movable neighboring object intrudes into the gripper landing zone.

    Uses 2D height-map morphological cleanup + optional Lab color-contrast edge refinement so
    stereo edge halos and isolated depth speckles are stripped before clustering.
    """
    H, W = depth_mm.shape[:2]
    T_bc = T_bf @ T_fw
    tgt_px = _target_pixel_mask(H, W, target_bbox, target_mask, dilate_px=8)

    fx, fy = float(k_mat[0, 0]), float(k_mat[1, 1])
    cx, cy = float(k_mat[0, 2]), float(k_mat[1, 2])

    stride = 2
    ys_g, xs_g = np.mgrid[0:H:stride, 0:W:stride]
    gh, gw = ys_g.shape
    ds_g = depth_mm[ys_g, xs_g]
    valid_g = (ds_g >= 70) & (ds_g <= 1200)
    if not np.any(valid_g):
        return None

    # Project full stride-2 grid to world frame (shape gh x gw x 3)
    zs_g = np.where(valid_g, ds_g.astype(np.float64) * 0.001, 0.0)
    xc_g = (xs_g.astype(np.float64) - cx) * zs_g / fx
    yc_g = (ys_g.astype(np.float64) - cy) * zs_g / fy
    pts_cam_g = np.stack([xc_g, yc_g, zs_g], axis=-1).reshape(-1, 3)
    pts_w_flat = pts_cam_g @ T_bc[:3, :3].T + T_bc[:3, 3]
    pts_w_g = pts_w_flat.reshape(gh, gw, 3)

    # Self-robot exclusion in flange frame
    R_bf = T_bf[:3, :3]
    p_fl = T_bf[:3, 3]
    pts_f_flat = (pts_w_flat - p_fl) @ R_bf
    r_xy_f = np.linalg.norm(pts_f_flat[:, :2], axis=1)
    in_self_flat = (
        ((pts_f_flat[:, 2] >= -0.04) & (pts_f_flat[:, 2] <= FINGERTIP_Z + 0.03) & (r_xy_f <= 0.095))
        | ((np.abs(pts_f_flat[:, 0]) <= 0.032) & (pts_f_flat[:, 1] >= -0.112) & (pts_f_flat[:, 1] <= -0.025)
           & (pts_f_flat[:, 2] >= 0.045) & (pts_f_flat[:, 2] <= 0.120))
    )
    not_self_g = ((~in_self_flat) & (np.linalg.norm(pts_w_flat - p_fl, axis=1) > 0.10)).reshape(gh, gw)

    is_tgt_g = tgt_px[ys_g, xs_g]
    h_g = pts_w_g[:, :, 2] - float(table_z)
    r_from_grasp_g = np.hypot(pts_w_g[:, :, 0] - float(p_grasp[0]), pts_w_g[:, :, 1] - float(p_grasp[1]))

    # Target 3D points (above table)
    tgt_sel_g = valid_g & not_self_g & is_tgt_g & (h_g >= 0.005) & (h_g <= 0.18)
    pts_tgt = pts_w_g[tgt_sel_g]

    # All non-target tabletop foreground pixels (2D grid for crisp morphological denoising!)
    fg_raw_g = (
        valid_g
        & not_self_g
        & (~is_tgt_g)
        & (h_g >= min_height_m)
        & (h_g <= max_height_m)
        & (r_from_grasp_g <= 0.25)
        & (pts_w_g[:, :, 0] >= 0.12)
        & (pts_w_g[:, :, 0] <= x_max_movable)
        & (pts_w_g[:, :, 1] >= -0.32)
        & (pts_w_g[:, :, 1] <= 0.32)
    )
    if immovable_zones:
        for center, rad in immovable_zones:
            c = np.asarray(center, dtype=float)
            fg_raw_g &= np.hypot(pts_w_g[:, :, 0] - c[0], pts_w_g[:, :, 1] - c[1]) > float(rad)

    # RGB-D Lab color-contrast halo trimming: remove stereo depth bleed onto flat tabletop
    if bgr is not None and bgr.shape[:2] == (H, W):
        bgr_s = bgr[0:H:stride, 0:W:stride]
        lab_s = cv2.cvtColor(bgr_s, cv2.COLOR_BGR2LAB).astype(np.float32)
        table_px = valid_g & not_self_g & (~is_tgt_g) & (np.abs(h_g) <= 0.007) & (r_from_grasp_g <= 0.24)
        if int(np.count_nonzero(table_px)) >= 80:
            tbl_lab = np.median(lab_s[table_px], axis=0)
            de = np.linalg.norm(lab_s - tbl_lab[None, None, :], axis=-1)
            # Low stereo halo (< 2.0 cm) whose color matches tabletop (delta-E < 14) -> trim!
            halo = (h_g < 0.020) & (de < 14.0)
            fg_raw_g &= ~halo

    # 2D morphological OPEN removes thin depth-edge halos & flying speckle pixels (e.g. shiny scissor glare)
    fg_u8 = (fg_raw_g.astype(np.uint8)) * 255
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg_clean_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, k_open)
    fg_clean_g = fg_clean_u8 > 0

    if int(np.count_nonzero(fg_clean_g)) < 25:
        return None

    # All physical objects on table (target + cleaned neighbors + even thin flat objects >= 6mm like pens/scissors!)
    any_obj_g = (
        valid_g
        & not_self_g
        & (r_from_grasp_g <= 0.26)
        & ((is_tgt_g & (h_g >= 0.004)) | fg_clean_g | ((~is_tgt_g) & (h_g >= 0.006) & (h_g <= 0.18)))
    )
    all_obj_pts = pts_w_g[any_obj_g]

    pts_nb = pts_w_g[fg_clean_g]
    uv_nb = np.stack([xs_g[fg_clean_g], ys_g[fg_clean_g]], axis=1).astype(np.float64)

    # Grasp jaw frame: u_open along finger opening, u_perp along finger pad width
    v2 = np.asarray(v_open_xy[:2], dtype=float)
    n2 = float(np.linalg.norm(v2))
    u_open = (v2 / n2) if n2 > 1e-6 else np.array([1.0, 0.0], dtype=float)
    u_perp = np.array([-u_open[1], u_open[0]], dtype=float)

    rel_xy = pts_nb[:, :2] - p_grasp[:2]
    d_open = rel_xy @ u_open
    d_perp = rel_xy @ u_perp
    r_xy = np.linalg.norm(rel_xy, axis=1)

    # Strict jaw opening/closing corridor: ONLY detect neighbors where the two parallel fingers
    # actually descend along +-u_open (ignore objects sitting harmlessly off to the +-u_perp side!)
    half_jaw = 0.5 * float(open_width_m) + finger_margin_m
    in_jaw_zone = (np.abs(d_open) >= 0.008) & (np.abs(d_open) <= half_jaw) & (np.abs(d_perp) <= 0.028)
    interfering_mask = in_jaw_zone
    if int(np.count_nonzero(interfering_mask)) < 18:
        return None

    # Cluster cleaned 2D foreground components directly in image space (crisp object separation!)
    num_lbl, lbl_2d = cv2.connectedComponents(fg_clean_u8, connectivity=8)
    pt_lbl = lbl_2d[fg_clean_g]

    finger_left = p_grasp[:2] - 0.5 * float(open_width_m) * u_open
    finger_right = p_grasp[:2] + 0.5 * float(open_width_m) * u_open

    best_cluster = None
    best_score = -1e9
    for lbl in range(1, num_lbl):
        cm = pt_lbl == lbl
        int_cm = cm & interfering_mask
        n_int = int(np.count_nonzero(int_cm))
        if n_int < 18:
            continue
        # Ensure interfering points genuinely lie along the jaw opening axis (+-u_open), not perpendicular!
        int_d_open = float(np.median(np.abs(d_open[int_cm])))
        int_d_perp = float(np.median(np.abs(d_perp[int_cm])))
        if int_d_open < 0.75 * int_d_perp:
            continue
        c_pts = pts_nb[cm]
        if len(c_pts) < 30:
            continue
        span_x = float(np.percentile(c_pts[:, 0], 98) - np.percentile(c_pts[:, 0], 2))
        span_y = float(np.percentile(c_pts[:, 1], 98) - np.percentile(c_pts[:, 1], 2))
        z_top = float(np.percentile(c_pts[:, 2], 95))
        height_m = z_top - float(table_z)
        if max(span_x, span_y) > 0.165 or height_m > 0.135 or height_m < min_height_m:
            continue

        c_xy = np.median(c_pts[:, :2], axis=0)
        dist_center = float(np.linalg.norm(c_xy - p_grasp[:2]))
        if dist_center < 0.015:
            continue

        d_fl = float(np.min(np.linalg.norm(c_pts[:, :2] - finger_left, axis=1)))
        d_fr = float(np.min(np.linalg.norm(c_pts[:, :2] - finger_right, axis=1)))
        min_finger_dist = min(d_fl, d_fr)
        min_tgt_dist = float(np.min(np.linalg.norm(c_pts[:, :2] - p_grasp[:2], axis=1)))

        score = float(n_int) * 0.15 - min_finger_dist * 1000.0 - min_tgt_dist * 400.0
        if score > best_score:
            best_score = score
            best_cluster = {
                "pts": c_pts,
                "uv": uv_nb[cm],
                "pts_tgt": pts_tgt,
                "all_obj_pts": all_obj_pts,
                "center_xy": c_xy,
                "z_top": z_top,
                "height_m": height_m,
                "span_xy": (span_x, span_y),
                "n_interfering_pts": n_int,
                "min_finger_dist_m": min_finger_dist,
                "min_center_dist_m": min_tgt_dist,
                "u_open_xy": u_open,
                "open_width_m": float(open_width_m),
                "p_grasp": np.asarray(p_grasp, dtype=float),
                "all_nb_pts": pts_nb[~cm],
            }

    return best_cluster


def plan_push_aside(
    node,
    kdl,
    neighbor: dict,
    p_grasp: np.ndarray,
    table_z: float,
    q_seed: np.ndarray,
    push_dist_m: float = 0.045,
    x_bounds: tuple[float, float] = (0.14, 0.43),
    y_bounds: tuple[float, float] = (-0.26, 0.26),
    immovable_zones: list[tuple[np.ndarray, float]] | None = None,
    forbidden_dir_xy: np.ndarray | None = None,
    max_forbidden_dot: float = 0.18,
) -> dict | None:
    """Plan a SIDE-PUSH stroke that ALWAYS descends onto verified empty tabletop outside
    ONE SIDE of `neighbor` (never plunging into the middle/edge of any object!) and sweeps
    `neighbor` smoothly away from `p_grasp`."""
    c_pts = neighbor["pts"]
    pts_tgt = neighbor["pts_tgt"]
    all_obj_pts = neighbor.get("all_obj_pts", np.vstack([c_pts, pts_tgt]) if len(pts_tgt) else c_pts)
    other_nb = neighbor.get("all_nb_pts", np.zeros((0, 3)))
    c_xy = neighbor["center_xy"]
    z_top = float(neighbor["z_top"])

    vec = c_xy - p_grasp[:2]
    norm = float(np.linalg.norm(vec))
    if norm < 1e-4:
        return None
    u_out = vec / norm

    # Push height: closed fingertips sit 20 mm below pad center -> skim 4..14 mm above tabletop!
    z_mid = 0.5 * (float(table_z) + z_top)
    z_push = float(np.clip(z_mid, float(table_z) + 0.024, float(table_z) + 0.034))
    z_above = max(z_top + 0.068, z_push + 0.085)

    # True target outer radius for safety check (never descend near target!)
    r_tgt_outer = (
        float(np.percentile(np.linalg.norm(pts_tgt[:, :2] - p_grasp[:2], axis=1), 98))
        if len(pts_tgt) >= 15 else 0.024
    )

    # Prioritize TRUE SIDE-PUSH angles (+/-35..80 deg relative to outward vector) so we enter
    # from a wide-open flank beside the neighbor instead of squeezing into the tiny gap!
    # Direct 0 deg is ONLY allowed if the gap itself has >= 2.2 cm empty clearance on all sides.
    # Normalize forbidden direction (e.g. toward the drawer cabinet so we NEVER push objects into the drawer!)
    f_dir = None
    if forbidden_dir_xy is not None:
        fv = np.asarray(forbidden_dir_xy[:2], dtype=float)
        fn = float(np.linalg.norm(fv))
        if fn > 1e-6:
            f_dir = fv / fn

    angle_offsets_deg = [55.0, -55.0, 40.0, -40.0, 70.0, -70.0, 85.0, -85.0, 100.0, -100.0, 25.0, -25.0, 0.0]

    candidates = []
    for ang_deg in angle_offsets_deg:
        rad = math.radians(ang_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        u_push = np.array([ca * u_out[0] - sa * u_out[1], sa * u_out[0] + ca * u_out[1]], dtype=float)
        u_push /= float(np.linalg.norm(u_push))

        # HARD NO-DRAWER-DIRECTION GUARD: never push toward the drawer cabinet / opened drawer!
        if f_dir is not None and float(np.dot(u_push, f_dir)) > float(max_forbidden_dot):
            continue

        # True outer back & front edges of neighbor along u_push (2nd / 98th percentile — NOT 10th!)
        proj_nb = (c_pts[:, :2] - c_xy) @ u_push
        s_back = float(np.percentile(proj_nb, 2))   # negative (back face facing approach)
        s_front = float(np.percentile(proj_nb, 98)) # positive (front face)

        # Try clean empty-tabletop landing standoff OUTSIDE the neighbor's back face
        chosen_entry = None
        for standoff in (0.028, 0.036, 0.044):
            p_start_xy = c_xy + (s_back - standoff) * u_push

            # 1. Must stay inside workspace bounds
            if not (x_bounds[0] <= p_start_xy[0] <= x_bounds[1] and y_bounds[0] <= p_start_xy[1] <= y_bounds[1]):
                continue

            # 2. Must NOT land near the target object (>= 2.2 cm outside target outer radius!)
            if float(np.linalg.norm(p_start_xy - p_grasp[:2])) < r_tgt_outer + 0.022:
                continue

            # 3. HARD EMPTY-TABLETOP CHECK: ZERO objects within 2.2 cm radius of p_start_xy!
            #    (Closed gripper half-width is ~1.2 cm -> leaves >= 1.0 cm clear air margin all around!)
            dists_all = np.linalg.norm(all_obj_pts[:, :2] - p_start_xy, axis=1)
            n_hit_22 = int(np.count_nonzero(dists_all < 0.022))
            if n_hit_22 >= 5:
                continue
            d_clear = float(np.percentile(dists_all, 1)) if len(dists_all) else 0.10
            chosen_entry = (standoff, p_start_xy, d_clear)
            break

        if chosen_entry is None:
            continue

        standoff, p_start_xy, d_clear = chosen_entry

        # Stroke must cross the approach gap + push the neighbor's body by push_dist_m!
        # Neighbor begins moving once gripper reaches c_xy + (s_back - 0.012)*u_push
        approach_travel = max(0.015, standoff - 0.010)
        stroke = float(np.clip(approach_travel + float(push_dist_m), 0.050, 0.078))
        p_end_xy = p_start_xy + stroke * u_push

        # Verify neighbor actually ends significantly farther away from target!
        nb_disp_est = max(0.0, stroke - approach_travel)
        c_after = c_xy + nb_disp_est * u_push
        if float(np.linalg.norm(c_after - p_grasp[:2])) < norm + 0.022:
            continue

        # Workspace clamp for end point
        if not (x_bounds[0] <= p_end_xy[0] <= x_bounds[1] and y_bounds[0] <= p_end_xy[1] <= y_bounds[1]):
            for frac in (0.88, 0.78):
                pe_try = p_start_xy + (stroke * frac) * u_push
                c_after_try = c_xy + max(0.0, stroke * frac - approach_travel) * u_push
                if (
                    x_bounds[0] <= pe_try[0] <= x_bounds[1]
                    and y_bounds[0] <= pe_try[1] <= y_bounds[1]
                    and float(np.linalg.norm(c_after_try - p_grasp[:2])) >= norm + 0.020
                ):
                    p_end_xy = pe_try
                    stroke = stroke * frac
                    break
            else:
                continue

        if immovable_zones:
            bad_zone = False
            for center, rad in immovable_zones:
                c = np.asarray(center, dtype=float)[:2]
                if float(np.linalg.norm(p_end_xy - c)) < float(rad) + 0.025:
                    bad_zone = True
                    break
            if bad_zone:
                continue

        # Penalize secondary obstacles in the exit sweep corridor (so we sweep toward open table!)
        exit_penalty = 0.0
        if len(other_nb) > 0:
            rel_o = other_nb[:, :2] - p_start_xy
            along = rel_o @ u_push
            u_perp = np.array([-u_push[1], u_push[0]])
            lat = np.abs(rel_o @ u_perp)
            blocking = (along > standoff) & (along < stroke + 0.04) & (lat < 0.038)
            exit_penalty = float(np.count_nonzero(blocking)) * 0.25

        # Score: strongly reward wide-open descent clearance + side-push preference + clear exit!
        side_bonus = 25.0 if abs(ang_deg) >= 30.0 else 0.0
        outward_bonus = 20.0 * float(np.dot(u_push, u_out))
        away_drawer_bonus = (-15.0 * float(np.dot(u_push, f_dir))) if f_dir is not None else 0.0
        score = min(d_clear, 0.055) * 1800.0 + side_bonus + outward_bonus + away_drawer_bonus - exit_penalty - standoff * 300.0
        candidates.append((score, ang_deg, u_push, p_start_xy, p_end_xy, stroke, d_clear, standoff))

    # Highest score first
    candidates.sort(key=lambda item: item[0], reverse=True)

    for _, ang_deg, u_push, p_start_xy, p_end_xy, stroke, d_clear, standoff in candidates:
        p_above = np.array([p_start_xy[0], p_start_xy[1], z_above], dtype=float)
        p_start = np.array([p_start_xy[0], p_start_xy[1], z_push], dtype=float)
        p_end = np.array([p_end_xy[0], p_end_xy[1], z_push], dtype=float)
        p_ret = np.array([p_end_xy[0], p_end_xy[1], z_above], dtype=float)

        sol_start = node.solve_grasp_ik(
            p_start, u_push, q_seed, avoid_collisions=False, table_z=table_z
        )
        if sol_start is None:
            continue
        q_start, T_start, tilt_deg = sol_start
        R_const = T_start[:3, :3]
        pad_off = R_const @ np.array([0.0, 0.0, GRASP_PAD_Z], dtype=float)

        def _T_at(p_pad: np.ndarray) -> np.ndarray:
            T = np.eye(4, dtype=float)
            T[:3, :3] = R_const
            T[:3, 3] = p_pad - pad_off
            return T

        q_above = kdl.ik(_T_at(p_above), q_start)
        if q_above is None or float(np.max(np.abs(np.degrees(q_above - q_start)))) > 55.0:
            continue
        if not node.check_state_valid(q_above):
            continue

        traj_down, f_dn, _ = kdl.cartesian_line(
            q_above, _T_at(p_start), linear_speed_mps=0.14, step_m=0.004, max_joint_step_deg=12.0, min_dur_s=0.30
        )
        if traj_down is None or f_dn < 0.999:
            continue
        q_start_exact = np.array(traj_down.joint_trajectory.points[-1].positions, dtype=float)

        traj_push, f_pu, _ = kdl.cartesian_line(
            q_start_exact, _T_at(p_end), linear_speed_mps=0.125, step_m=0.004, max_joint_step_deg=12.0, min_dur_s=0.40
        )
        if traj_push is None or f_pu < 0.999:
            continue
        q_end = np.array(traj_push.joint_trajectory.points[-1].positions, dtype=float)

        traj_up, f_up, _ = kdl.cartesian_line(
            q_end, _T_at(p_ret), linear_speed_mps=0.18, step_m=0.005, max_joint_step_deg=12.0, min_dur_s=0.28
        )
        if traj_up is None or f_up < 0.999:
            continue
        q_ret = np.array(traj_up.joint_trajectory.points[-1].positions, dtype=float)

        return {
            "ang_deg": ang_deg,
            "tilt_deg": tilt_deg,
            "u_push": u_push,
            "stroke_m": stroke,
            "entry_clear_m": d_clear,
            "standoff_m": standoff,
            "p_above": p_above,
            "p_start": p_start,
            "p_end": p_end,
            "p_ret": p_ret,
            "q_above": q_above,
            "q_start": q_start_exact,
            "q_end": q_end,
            "q_ret": q_ret,
            "traj_down": traj_down,
            "traj_push": traj_push,
            "traj_up": traj_up,
        }

    return None


def draw_declutter_overlay(
    bgr: np.ndarray,
    k_mat: np.ndarray,
    T_bc: np.ndarray,
    target_bbox: tuple[int, int, int, int] | None,
    neighbor: dict,
    plan: dict | None,
    save_path: Path,
):
    """Save diagnostic image showing target, refined neighbor boundary, verified empty entry, and side-push arrow."""
    vis = bgr.copy()
    T_cb = np.linalg.inv(T_bc)

    uv = neighbor.get("uv")
    if uv is not None and len(uv) > 0:
        H, W = vis.shape[:2]
        us = np.clip(uv[:, 0].astype(np.int32), 0, W - 1)
        vs = np.clip(uv[:, 1].astype(np.int32), 0, H - 1)
        vis[vs, us] = (0, 90, 255)
        # Draw convex hull around refined neighbor boundary in magenta
        hull = cv2.convexHull(np.stack([us, vs], axis=1).astype(np.int32))
        cv2.polylines(vis, [hull], True, (255, 0, 255), 2)

    if target_bbox is not None:
        x0, y0, x1, y1 = [int(round(v)) for v in target_bbox]
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 0), 2)

    # Draw gripper jaw opening axis & two finger landing markers (yellow)
    if "u_open_xy" in neighbor and "p_grasp" in neighbor:
        uo = neighbor["u_open_xy"]
        pg = neighbor["p_grasp"]
        hw = 0.5 * float(neighbor.get("open_width_m", 0.065))
        pf1 = np.array([pg[0] - hw * uo[0], pg[1] - hw * uo[1], pg[2]])
        pf2 = np.array([pg[0] + hw * uo[0], pg[1] + hw * uo[1], pg[2]])
        uv1 = _project_world_to_uv(pf1, k_mat, T_cb)
        uv2 = _project_world_to_uv(pf2, k_mat, T_cb)
        if uv1 is not None and uv2 is not None:
            cv2.line(vis, uv1, uv2, (0, 255, 255), 2)
            cv2.circle(vis, uv1, 6, (0, 255, 255), 2)
            cv2.circle(vis, uv2, 6, (0, 255, 255), 2)

    msg = f"Side-Push: nb dist={neighbor['min_finger_dist_m']*100:.1f}cm h={neighbor['height_m']*100:.1f}cm"
    if plan is not None:
        p0_uv = _project_world_to_uv(plan["p_start"], k_mat, T_cb)
        p1_uv = _project_world_to_uv(plan["p_end"], k_mat, T_cb)
        if p0_uv is not None and p1_uv is not None:
            cv2.circle(vis, p0_uv, 18, (255, 220, 0), 2)
            cv2.arrowedLine(vis, p0_uv, p1_uv, (255, 255, 0), 3, tipLength=0.25)
            cv2.circle(vis, p0_uv, 5, (0, 255, 255), -1)
        msg += f" -> {plan['stroke_m']*100:.1f}cm (ang={plan['ang_deg']:+.0f}deg, clr={plan['entry_clear_m']*100:.1f}cm)"
    else:
        msg += " -> NO SAFE SIDE-PUSH"

    cv2.putText(vis, msg, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 2)
    cv2.imwrite(str(save_path), vis)


def execute_push_declutter(
    node,
    kdl,
    plan: dict,
    q_return: np.ndarray,
    table_z: float,
    vel_scale: float = 0.38,
    voxel_size: float = 0.03,
) -> dict:
    """Execute one closed-gripper side-push stroke and return to `q_return`."""
    t0 = time.monotonic()
    if not getattr(node, "gate_opened", False):
        node.open_control_gate()
    # 1. Close gripper cleanly to act as a narrow slim pusher paddle
    node.set_gripper(0.002, force_n=1.0, max_duration_s=1.0)

    # 2. Plan obstacle-aware RRT transit from current pose to high point above empty side-entry
    traj_to_above, _ = node.plan_rrt_live(
        node.q,
        plan["q_above"],
        vel_scale=vel_scale,
        acc_scale=vel_scale,
        table_z=table_z,
        voxel_size=voxel_size,
        exclude_centers=[(plan["p_start"], 0.08)],
        attach_gripper=True,
        kdl=kdl,
    )

    # 3. Execute: RRT -> straight down onto empty tabletop -> horizontal side-push -> straight up
    node.execute_trajectory(traj_to_above, plan["q_above"], keep_active=True)
    node.execute_trajectory(plan["traj_down"], plan["q_start"], keep_active=True)
    node.execute_trajectory(plan["traj_push"], plan["q_end"], keep_active=True)
    node.execute_trajectory(plan["traj_up"], plan["q_ret"], keep_active=False)

    # 4. Return to viewing pose for fresh RGB-D re-perception
    traj_back, _ = node.plan_rrt_live(
        node.q,
        q_return,
        vel_scale=vel_scale,
        acc_scale=vel_scale,
        table_z=table_z,
        voxel_size=voxel_size,
        attach_gripper=True,
        kdl=kdl,
    )
    node.execute_trajectory(traj_back, q_return, keep_active=False)
    return {
        "pushed": True,
        "stroke_cm": round(plan["stroke_m"] * 100.0, 1),
        "ang_deg": round(float(plan["ang_deg"]), 1),
        "entry_clear_cm": round(float(plan["entry_clear_m"]) * 100.0, 1),
        "u_push": [round(float(x), 3) for x in plan["u_push"]],
        "p_start": np.round(plan["p_start"], 4).tolist(),
        "p_end": np.round(plan["p_end"], 4).tolist(),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
