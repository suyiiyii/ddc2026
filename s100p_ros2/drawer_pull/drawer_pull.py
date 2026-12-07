"""Parallel straight-line drawer pulling (and closing) on PiPER-X with In-Process PyKDL:
  1. Front scan pose via Bi-directional RRT (RRTConnect).
  2. Wrist RGB-D + VLM dynamic localization of target drawer handle + foreground depth filtering + horizontal pull axis.
  3. In-process C++ PyKDL (~2 ms) strictly horizontal locked-orientation straight-line planning (insert -> pull -> retract).
  4. Bi-directional RRT approach -> horizontal insertion -> gentle pinch -> parallel straight-line pull -> release -> retract.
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

from cloud_scene import build_planning_scene, clear_planning_scene, depth_to_world_cloud, estimate_table_z
from ddc.vlm import VLMDetector
from drawer_memory import save_drawer
from fast_kdl import FastKDL
from rrt_grasp import (
    BASE_FRAME,
    FINGERTIP_Z,
    GRASP_PAD_Z,
    MAX_GRIP_FORCE,
    MIN_GRIP_FORCE,
    RRTGraspNode,
)

RUNTIME = Path("/run/ddc-drawer-pull")
HANDLE_TCP_Z = FINGERTIP_Z  # 0.1425 m: exact fingertip front tip for thin transparent lip
RED_HANDLE_TCP_Z = FINGERTIP_Z - 0.008  # 0.1345 m: clamps protruding fin cleanly with ~16mm clearance from backing plate
RED_HANDLE_OPEN_WIDTH = 0.050  # 50 mm left-right opening to straddle ~9 mm red fin cleanly
DEFAULT_FRONT_SCAN_DEG = [0.0, 28.0, -18.0, -5.0, 0.0, 0.0]

DRAWER_ALIASES = {
    "左上": "左上角那个抽屉最前面的透明长条拉手挡板",
    "右上": "右上角那个抽屉最前面的透明长条拉手挡板",
    "左下": "左下角那个抽屉最前面的透明长条拉手挡板",
    "右下": "右下角那个抽屉最前面的透明长条拉手挡板",
    "上左": "左上角那个抽屉最前面的透明长条拉手挡板",
    "上右": "右上角那个抽屉最前面的透明长条拉手挡板",
    "下左": "左下角那个抽屉最前面的透明长条拉手挡板",
    "下右": "右下角那个抽屉最前面的透明长条拉手挡板",
    "左中": "左列中间那个抽屉最前面的拉手挡板",
    "右中": "右列中间那个抽屉最前面的拉手挡板",
    "中左": "左列中间那个抽屉最前面的拉手挡板",
    "中右": "右列中间那个抽屉最前面的拉手挡板",
}


def plate_rotation(pitch_deg: float, pull_dir_xy: np.ndarray) -> np.ndarray:
    """Transparent horizontal lip grasp orientation: fingers open VERTICALLY (top/bottom of thin lip)."""
    d = np.array([pull_dir_xy[0], pull_dir_xy[1], 0.0], dtype=float)
    d /= np.linalg.norm(d)
    inward = -d
    p = math.radians(pitch_deg)
    z = math.cos(p) * inward + np.array([0.0, 0.0, -math.sin(p)], dtype=float)
    z /= np.linalg.norm(z)
    up = np.array([0.0, 0.0, 1.0], dtype=float)
    x = up - np.dot(up, z) * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    y /= np.linalg.norm(y)
    return np.column_stack([x, y, z])


def red_handle_rotation(pitch_deg: float, pull_dir_xy: np.ndarray) -> np.ndarray:
    """User-demonstrated red vertical T-fin handle orientation: fingers open HORIZONTALLY (left/right sides of fin),
    nearly horizontal approach (pitch_down ~7.5 deg, J6 ~0 deg)."""
    d = np.array([pull_dir_xy[0], pull_dir_xy[1], 0.0], dtype=float)
    d /= np.linalg.norm(d)
    inward = -d
    p = math.radians(pitch_deg)
    z = math.cos(p) * inward + np.array([0.0, 0.0, -math.sin(p)], dtype=float)
    z /= np.linalg.norm(z)
    up = np.array([0.0, 0.0, 1.0], dtype=float)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    y /= np.linalg.norm(y)
    return np.column_stack([x, y, z])


def handle_rotation(handle_type: str, pitch_deg: float, pull_dir_xy: np.ndarray) -> np.ndarray:
    if handle_type == "red_handle":
        return red_handle_rotation(pitch_deg, pull_dir_xy)
    return plate_rotation(pitch_deg, pull_dir_xy)


def handle_tcp_z(handle_type: str) -> float:
    return RED_HANDLE_TCP_Z if handle_type == "red_handle" else HANDLE_TCP_Z


def handle_pitch_candidates(handle_type: str) -> tuple[float, ...]:
    if handle_type == "red_handle":
        return (7.5, 5.0, 10.0, 12.5, 15.0, 2.5, 0.0, 18.0)
    return (20.0, 15.0, 25.0, 30.0, 35.0, 10.0, 0.0)


def _bright_red_mask(bgr: np.ndarray) -> np.ndarray:
    """Segment bright saturated red 3D-printed handle pixels (cleanly rejects yellow tape & brown cardboard)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, np.array([0, 140, 85], dtype=np.uint8), np.array([9, 255, 255], dtype=np.uint8))
    m2 = cv2.inRange(hsv, np.array([168, 140, 85], dtype=np.uint8), np.array([180, 255, 255], dtype=np.uint8))
    mask = cv2.bitwise_or(m1, m2)
    k3 = np.ones((3, 3), np.uint8)
    k5 = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k5)
    return mask


def _beige_yellow_handle_mask(bgr: np.ndarray) -> np.ndarray:
    """Segment bright cream-yellow / beige 3D-printed plug handle pixels (rejects white cabinet & dark translucent tape)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([17, 25, 165], dtype=np.uint8), np.array([35, 255, 255], dtype=np.uint8))
    k3 = np.ones((3, 3), np.uint8)
    k5 = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k5)
    return mask


def detect_red_handle_in_drawer(
    bgr: np.ndarray,
    depth_mm: np.ndarray,
    k_mat: np.ndarray,
    T_bc: np.ndarray,
    drawer_bbox: tuple[int, int, int, int],
    min_depth_mm: int = 80,
    min_area_px: int = 550,
    expand_down_ratio: float = 0.90,
    expand_up_ratio: float = 0.15,
    target_uv: tuple[float, float] | None = None,
    target_3d: np.ndarray | None = None,
    max_dxyz: tuple[float, float, float] = (0.045, 0.035, 0.028),
) -> dict | None:
    """Check if the target drawer has a protruding 3D-printed handle (bright red OR cream-yellow/beige)
    on its front face. Validates foreground depth per candidate so interior objects never shadow a real handle."""
    H, W = bgr.shape[:2]
    x0, y0, x1, y1 = drawer_bbox
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    rx0 = max(0, x0 - int(0.05 * bw))
    rx1 = min(W, x1 + int(0.05 * bw))
    ry0 = max(0, y0 - int(expand_up_ratio * bh))
    # Expand downward enough for a thin lip bbox (40 px -> +36 px), capped so a full-drawer bbox never leaks to the row below
    ry1 = min(H, y1 + min(int(expand_down_ratio * bh), 70))

    roi_bgr = bgr[ry0:ry1, rx0:rx1]
    if roi_bgr.size == 0:
        return None

    drawer_patch = depth_mm[max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
    dp_valid = drawer_patch[(drawer_patch >= min_depth_mm) & (drawer_patch < 1200)]
    drawer_front_m = float(np.percentile(dp_valid, 20)) * 0.001 if dp_valid.size >= 30 else None

    fx, fy = float(k_mat[0, 0]), float(k_mat[1, 1])
    cx, cy = float(k_mat[0, 2]), float(k_mat[1, 2])

    best_result = None
    best_score = -1e12  # prefer target-aligned foreground handles with larger area

    for cname, mask_fn, max_aspect in (("red", _bright_red_mask, 3.0), ("beige", _beige_yellow_handle_mask, 2.2)):
        cmask = mask_fn(roi_bgr)
        num_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(cmask, connectivity=8)
        if num_lbl <= 1:
            continue
        for lbl in range(1, num_lbl):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < min_area_px:
                continue
            cw = max(1, int(stats[lbl, cv2.CC_STAT_WIDTH]))
            ch = max(1, int(stats[lbl, cv2.CC_STAT_HEIGHT]))
            if (cw / float(ch)) > max_aspect:
                continue
            cx_full = rx0 + float(centroids[lbl][0])
            if not (x0 + 0.12 * bw <= cx_full <= x1 - 0.12 * bw):
                continue

            ys_r, xs_r = np.nonzero(labels == lbl)
            us_all = xs_r + rx0
            vs_all = ys_r + ry0
            ds_raw = depth_mm[vs_all, us_all]
            valid = (ds_raw >= min_depth_mm) & (ds_raw < 1200)
            if int(np.count_nonzero(valid)) < 35:
                continue

            us_v = us_all[valid].astype(np.float64)
            vs_v = vs_all[valid].astype(np.float64)
            zs_v = ds_raw[valid].astype(np.float64) * 0.001

            # Verify the handle is on the FRONT of this drawer (not sitting deep inside a transparent drawer)
            cand_front_m = float(np.percentile(zs_v, 20))
            if drawer_front_m is not None and cand_front_m > drawer_front_m + 0.025:
                continue

            pts_cam = np.stack([(us_v - cx) * zs_v / fx, (vs_v - cy) * zs_v / fy, zs_v], axis=1)
            pts_w = pts_cam @ T_bc[:3, :3].T + T_bc[:3, 3]

            # Isolate strictly the FRONT protruding vertical fin (nearest 4%..18% depth, capped +12mm)
            # so the wider backing plate & top knob behind it never pull p_fin deep into the drawer face!
            z_lo = float(np.percentile(zs_v, 4))
            z_hi = min(float(np.percentile(zs_v, 18)), z_lo + 0.012)
            fin_sel = (zs_v >= z_lo) & (zs_v <= max(z_hi, z_lo + 0.008))
            p_fin = np.median(pts_w[fin_sel], axis=0)

            b_lo, b_hi = np.percentile(zs_v, 55), np.percentile(zs_v, 90)
            back_sel = (zs_v >= b_lo) & (zs_v <= max(b_hi, b_lo + 0.012))
            backing_pts_w = pts_w[back_sel]

            bx0 = int(rx0 + stats[lbl, cv2.CC_STAT_LEFT])
            by0 = int(ry0 + stats[lbl, cv2.CC_STAT_TOP])
            bx1 = int(bx0 + cw)
            by1 = int(by0 + ch)

            # Close-up row/column lock: reject any candidate belonging to an adjacent drawer!
            cy_full = ry0 + float(centroids[lbl][1])
            if target_uv is not None and abs(cy_full - float(target_uv[1])) > 72.0:
                continue
            if target_3d is not None:
                diff3 = np.abs(p_fin - target_3d)
                if diff3[0] > max_dxyz[0] or diff3[1] > max_dxyz[1] or diff3[2] > max_dxyz[2]:
                    continue

            if target_uv is not None:
                # Close-up mode: strongly anchor to expected projection (immune to camera-pitch Z bias!)
                dist_uv = math.hypot(cx_full - float(target_uv[0]), cy_full - float(target_uv[1]))
                score = float(area) - 45.0 * dist_uv
            else:
                # Coarse scan mode: favor foreground protrusion + handle area
                protrusion_bonus = (drawer_front_m - cand_front_m) * 40000.0 if drawer_front_m is not None else 0.0
                score = float(area) + protrusion_bonus
            if score > best_score:
                best_score = score
                best_result = {
                    "p_handle": p_fin,
                    "red_bbox": (bx0, by0, bx1, by1),
                    "area_px": area,
                    "handle_color": cname,
                    "backing_pts_w": backing_pts_w,
                    "fin_pts_w": pts_w[fin_sel],
                }

    return best_result


def estimate_handle_3d_from_bbox(
    depth_mm: np.ndarray,
    k_mat: np.ndarray,
    T_bc: np.ndarray,
    bbox: tuple[int, int, int, int],
    min_depth_mm: int = 85,
) -> np.ndarray:
    H, W = depth_mm.shape
    x0, y0, x1, y1 = bbox
    mx = int(0.15 * (x1 - x0))
    hx0, hx1 = max(0, x0 + mx), min(W, x1 - mx)
    hy0, hy1 = max(0, y0), min(H, y1)
    patch = depth_mm[hy0:hy1, hx0:hx1]
    ys, xs = np.nonzero((patch >= min_depth_mm) & (patch < 1200))
    if len(xs) < 10:
        raise RuntimeError(f"No valid foreground depth on drawer handle bbox={bbox}")

    ds = patch[ys, xs].astype(np.float64) * 0.001
    d_lo, d_hi = np.percentile(ds, 15), np.percentile(ds, 45)
    fg = (ds >= d_lo) & (ds <= max(d_hi, d_lo + 0.025))
    us = (xs[fg] + hx0).astype(np.float64)
    vs = (ys[fg] + hy0).astype(np.float64)
    zf = ds[fg]

    fx, fy = float(k_mat[0, 0]), float(k_mat[1, 1])
    cx, cy = float(k_mat[0, 2]), float(k_mat[1, 2])
    pts_cam = np.stack([(us - cx) * zf / fx, (vs - cy) * zf / fy, zf], axis=1)
    pts_w = pts_cam @ T_bc[:3, :3].T + T_bc[:3, 3]
    return np.median(pts_w, axis=0)


def _fit_3d_line_xy(
    u_pts: np.ndarray,
    v_pts: np.ndarray,
    depth_mm: np.ndarray,
    k_mat: np.ndarray,
    T_bc: np.ndarray,
    z_ref_m: float,
    z_band_m: float = 0.08,
) -> tuple[np.ndarray, float] | None:
    """Unproject 2D pixel samples along a color edge into 3D and fit its horizontal XY direction."""
    H, W = depth_mm.shape
    ui = np.clip(np.round(u_pts).astype(int), 0, W - 1)
    vi = np.clip(np.round(v_pts).astype(int), 0, H - 1)
    ds = depth_mm[vi, ui].astype(np.float64) * 0.001
    ok = (ds >= max(0.10, z_ref_m - z_band_m)) & (ds <= min(1.20, z_ref_m + z_band_m))
    if int(np.count_nonzero(ok)) < 12:
        return None
    u_ok, v_ok, z_ok = ui[ok].astype(np.float64), vi[ok].astype(np.float64), ds[ok]
    fx, fy = float(k_mat[0, 0]), float(k_mat[1, 1])
    cx, cy = float(k_mat[0, 2]), float(k_mat[1, 2])
    pts_cam = np.stack([(u_ok - cx) * z_ok / fx, (v_ok - cy) * z_ok / fy, z_ok], axis=1)
    pts_w = pts_cam @ T_bc[:3, :3].T + T_bc[:3, 3]
    xy = pts_w[:, :2]
    centered = xy - np.median(xy, axis=0)
    try:
        _, svals, vh = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    if len(svals) < 2 or svals[0] < 0.025 or (svals[1] / max(1e-6, svals[0])) > 0.25:
        return None
    d_xy = vh[0]
    span = float(np.ptp(centered @ d_xy))
    if span < 0.045:
        return None
    return d_xy / np.linalg.norm(d_xy), span


def estimate_pull_axis_rgbd(
    bgr: np.ndarray | None,
    depth_mm: np.ndarray,
    k_mat: np.ndarray,
    T_bc: np.ndarray,
    bbox: tuple[int, int, int, int],
    p_handle: np.ndarray,
    red_info: dict | None = None,
    override_yaw_deg: float | None = None,
) -> tuple[np.ndarray, float, dict]:
    """Estimate the true horizontal pull axis by fusing Color + Depth cues:
      1. Color horizontal cabinet/drawer front edges + 3D line fit -> perpendicular normal in XY.
      2. Color opaque white cabinet-top longitudinal ribs/grooves + 3D line fit -> direct slide direction in XY.
      3. Opaque depth plane SVD (red backing plate if present, else foreground cabinet front).
    """
    if override_yaw_deg is not None:
        rad = math.radians(override_yaw_deg)
        n_pull = np.array([-math.cos(rad), -math.sin(rad), 0.0], dtype=float)
        return n_pull, float(override_yaw_deg), {"source": "override"}

    H, W = depth_mm.shape
    x0, y0, x1, y1 = bbox
    fx, fy = float(k_mat[0, 0]), float(k_mat[1, 1])
    cx, cy = float(k_mat[0, 2]), float(k_mat[1, 2])
    p_in_cam = np.linalg.inv(T_bc) @ np.append(p_handle, 1.0)
    z_ref_m = float(np.clip(p_in_cam[2], 0.15, 0.90))

    cues: list[tuple[str, float, float]] = []  # (name, yaw_deg, weight)
    debug: dict = {}

    if bgr is not None:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        # Cue 1: Horizontal cabinet/drawer front edges in Color -> 3D line -> perpendicular horizontal normal
        ex0, ex1 = max(0, x0 - 110), min(W, x1 + 110)
        ey0, ey1 = max(0, y0 - 70), min(H, y1 + 40)
        roi_e = gray[ey0:ey1, ex0:ex1]
        if roi_e.size > 0:
            edges = cv2.Canny(cv2.GaussianBlur(roi_e, (3, 3), 0), 45, 140)
            lines = cv2.HoughLinesP(edges, 1, math.pi / 180.0, threshold=35, minLineLength=45, maxLineGap=14)
            edge_yaws, edge_ws = [], []
            if lines is not None:
                for l in lines[:, 0, :]:
                    lx0, ly0, lx1, ly1 = [int(v) for v in l]
                    ang_2d = abs(math.degrees(math.atan2(ly1 - ly0, lx1 - lx0)))
                    if ang_2d > 22.0 and abs(ang_2d - 180.0) > 22.0:
                        continue
                    t_s = np.linspace(0.0, 1.0, 32)
                    us = ex0 + lx0 + t_s * (lx1 - lx0)
                    vs = ey0 + ly0 + t_s * (ly1 - ly0)
                    fit = _fit_3d_line_xy(us, vs, depth_mm, k_mat, T_bc, z_ref_m, z_band_m=0.07)
                    if fit is None:
                        continue
                    t_xy, span = fit
                    # Normal perpendicular to front edge, pointing toward robot (x < 0)
                    n_xy = np.array([-t_xy[1], t_xy[0]], dtype=float)
                    if n_xy[0] > 0:
                        n_xy = -n_xy
                    yaw_i = math.degrees(math.atan2(-n_xy[1], -n_xy[0]))
                    if abs(yaw_i) <= 32.0:
                        edge_yaws.append(yaw_i)
                        edge_ws.append(span)
            if edge_yaws:
                yaw_edge = float(np.average(edge_yaws, weights=edge_ws))
                debug["yaw_color_front_edge"] = round(yaw_edge, 2)
                debug["front_edge_lines"] = len(edge_yaws)
                cues.append(("front_edge", yaw_edge, 2.8))

        # Cue 2: Opaque white cabinet-top longitudinal ribs/grooves -> direct 3D slide direction!
        tx0, tx1 = max(0, x0 - 90), min(W, x1 + 90)
        ty0, ty1 = max(0, y0 - 170), max(1, y0 + 10)
        roi_top = bgr[ty0:ty1, tx0:tx1]
        if roi_top.size > 0 and (ty1 - ty0) >= 35:
            hsv_top = cv2.cvtColor(roi_top, cv2.COLOR_BGR2HSV)
            white_mask = cv2.inRange(hsv_top, np.array([0, 0, 135], dtype=np.uint8), np.array([180, 55, 255], dtype=np.uint8))
            g_top = cv2.GaussianBlur(gray[ty0:ty1, tx0:tx1], (3, 3), 0)
            e_top = cv2.bitwise_and(cv2.Canny(g_top, 35, 110), cv2.dilate(white_mask, np.ones((5, 5), np.uint8)))
            lines_t = cv2.HoughLinesP(e_top, 1, math.pi / 180.0, threshold=25, minLineLength=35, maxLineGap=12)
            ridge_yaws, ridge_ws = [], []
            if lines_t is not None:
                for l in lines_t[:, 0, :]:
                    lx0, ly0, lx1, ly1 = [int(v) for v in l]
                    ang_2d = abs(math.degrees(math.atan2(ly1 - ly0, lx1 - lx0)))
                    if not (45.0 <= ang_2d <= 135.0):
                        continue
                    t_s = np.linspace(0.0, 1.0, 28)
                    us = tx0 + lx0 + t_s * (lx1 - lx0)
                    vs = ty0 + ly0 + t_s * (ly1 - ly0)
                    fit = _fit_3d_line_xy(us, vs, depth_mm, k_mat, T_bc, z_ref_m + 0.08, z_band_m=0.18)
                    if fit is None:
                        continue
                    d_xy, span = fit
                    if d_xy[0] > 0:
                        d_xy = -d_xy
                    yaw_i = math.degrees(math.atan2(-d_xy[1], -d_xy[0]))
                    if abs(yaw_i) <= 32.0:
                        ridge_yaws.append(yaw_i)
                        ridge_ws.append(span)
            if ridge_yaws:
                yaw_ridge = float(np.average(ridge_yaws, weights=ridge_ws))
                debug["yaw_color_top_ridge"] = round(yaw_ridge, 2)
                debug["top_ridge_lines"] = len(ridge_yaws)
                cues.append(("top_ridge", yaw_ridge, 2.2))

    # Cue 3: Opaque red backing-plate plane normal (if red handle present)
    if red_info is not None and len(red_info.get("backing_pts_w", [])) >= 35:
        bpts = red_info["backing_pts_w"]
        bc = bpts - np.median(bpts, axis=0)
        try:
            _, sv, vh = np.linalg.svd(bc, full_matrices=False)
            if sv[1] > 0.008 and (sv[2] / max(1e-6, sv[1])) < 0.35:
                nrm = vh[-1]
                n_xy = np.array([nrm[0], nrm[1]], dtype=float)
                if np.linalg.norm(n_xy) > 0.4:
                    n_xy /= np.linalg.norm(n_xy)
                    if n_xy[0] > 0:
                        n_xy = -n_xy
                    yaw_red = math.degrees(math.atan2(-n_xy[1], -n_xy[0]))
                    if abs(yaw_red) <= 32.0:
                        debug["yaw_red_plate"] = round(yaw_red, 2)
                        cues.append(("red_plate", yaw_red, 1.5))
        except np.linalg.LinAlgError:
            pass

    # Cue 4: Foreground depth plane SVD around cabinet front (fallback/stabilizer)
    wx0, wx1 = max(0, x0 - 70), min(W, x1 + 70)
    wy0, wy1 = max(0, y0 - 25), min(H, y1 + 45)
    wpatch = depth_mm[wy0:wy1, wx0:wx1]
    wys, wxs = np.nonzero((wpatch > 120) & (wpatch < 1200))
    if len(wxs) >= 80:
        wds = wpatch[wys, wxs].astype(np.float64) * 0.001
        near = wds <= np.percentile(wds, 35) + 0.02
        wus = (wxs[near] + wx0).astype(np.float64)
        wvs = (wys[near] + wy0).astype(np.float64)
        wzs = wds[near]
        wpts_cam = np.stack([(wus - cx) * wzs / fx, (wvs - cy) * wzs / fy, wzs], axis=1)
        wpts_w = wpts_cam @ T_bc[:3, :3].T + T_bc[:3, 3]
        centered = wpts_w - np.median(wpts_w, axis=0)
        try:
            _, _, vh = np.linalg.svd(centered, full_matrices=False)
            normal = vh[-1]
            n_xy = np.array([normal[0], normal[1]], dtype=float)
            if np.linalg.norm(n_xy) > 0.35:
                n_xy /= np.linalg.norm(n_xy)
                if n_xy[0] > 0:
                    n_xy = -n_xy
                yaw_plane = math.degrees(math.atan2(-n_xy[1], -n_xy[0]))
                if abs(yaw_plane) <= 32.0:
                    debug["yaw_depth_plane"] = round(yaw_plane, 2)
                    cues.append(("depth_plane", yaw_plane, 1.2))
        except np.linalg.LinAlgError:
            pass

    # Fuse valid cues with outlier rejection around median
    yaw_final = 0.0
    if cues:
        yaws_all = np.array([c[1] for c in cues], dtype=float)
        med = float(np.median(yaws_all))
        kept = [c for c in cues if abs(c[1] - med) <= 14.0] or cues
        yaw_final = float(np.average([c[1] for c in kept], weights=[c[2] for c in kept]))
    debug["yaw_fused"] = round(yaw_final, 2)
    rad = math.radians(yaw_final)
    n_pull = np.array([-math.cos(rad), -math.sin(rad), 0.0], dtype=float)
    return n_pull, yaw_final, debug


def estimate_handle_and_pull_axis(
    depth_mm: np.ndarray,
    k_mat: np.ndarray,
    T_bc: np.ndarray,
    bbox: tuple[int, int, int, int],
    override_yaw_deg: float | None = None,
    bgr: np.ndarray | None = None,
    return_meta: bool = False,
):
    """Localize drawer handle (auto-detecting bright-red 3D-printed handle vs transparent lip)
    and fuse Color+Depth cues for accurate horizontal pull direction."""
    red_info = (
        detect_red_handle_in_drawer(bgr, depth_mm, k_mat, T_bc, bbox, min_depth_mm=100, min_area_px=300)
        if bgr is not None
        else None
    )
    if red_info is not None:
        handle_type = "red_handle"
        p_handle = red_info["p_handle"]
    else:
        handle_type = "transparent_lip"
        p_handle = estimate_handle_3d_from_bbox(depth_mm, k_mat, T_bc, bbox, min_depth_mm=120)

    n_pull, yaw_deg, axis_debug = estimate_pull_axis_rgbd(
        bgr, depth_mm, k_mat, T_bc, bbox, p_handle, red_info=red_info, override_yaw_deg=override_yaw_deg
    )
    if return_meta:
        meta = {
            "handle_type": handle_type,
            "red_bbox": list(red_info["red_bbox"]) if red_info is not None else None,
            "red_area_px": red_info["area_px"] if red_info is not None else 0,
            "axis_debug": axis_debug,
        }
        return p_handle, n_pull, yaw_deg, meta
    return p_handle, n_pull, yaw_deg


def relocalize_handle_closeup(
    node: RRTGraspNode,
    kdl: FastKDL,
    vlm: VLMDetector,
    query: str,
    p_handle_coarse: np.ndarray,
    n_pull: np.ndarray,
    table_z: float,
    z_offset: float = 0.0,
    save_path: Path | None = None,
    handle_type: str = "transparent_lip",
) -> tuple[np.ndarray, dict]:
    """Re-capture close-up RGB-D right in front of the drawer (~11.5 cm) and re-localize the handle:
      - red_handle: ultra-fast (~3 ms, zero VLM!) local HSV red-fin + foreground depth lock.
      - transparent_lip: VLM close-up lip detection + foreground depth."""
    bgr_cu, depth_cu, k_cu, q_cu = node.capture_fresh_rgbd(settle_s=0.14)
    rgb_cu = cv2.cvtColor(bgr_cu, cv2.COLOR_BGR2RGB)
    H, W = bgr_cu.shape[:2]
    T_bc_cu = kdl.fk(q_cu) @ node.T_fw

    p_in_cam = np.linalg.inv(T_bc_cu) @ np.append(p_handle_coarse, 1.0)
    exp_uv = (
        (float(k_cu[0, 0] * p_in_cam[0] / p_in_cam[2] + k_cu[0, 2]),
         float(k_cu[1, 1] * p_in_cam[1] / p_in_cam[2] + k_cu[1, 2]))
        if p_in_cam[2] > 0.04 else None
    )

    t0 = time.monotonic()
    p_refined = p_handle_coarse.copy()
    accepted = False
    delta_mm = [0.0, 0.0, 0.0]
    bbox = None
    method = "red_hsv_closeup" if handle_type == "red_handle" else "vlm_closeup"
    # Strict per-axis gate: vertical drawer row pitch is ~64 mm, so |dZ| <= 28 mm prevents jumping rows!
    MAX_DX, MAX_DY, MAX_DZ, MAX_NORM = 0.045, 0.035, 0.028, 0.055
    search_box = None

    if handle_type == "red_handle":
        if exp_uv is not None:
            u0 = int(np.clip(round(exp_uv[0]), 60, W - 60))
            v0 = int(np.clip(round(exp_uv[1]), 50, H - 50))
            # Tight row-isolated ROI (±105 px H, ±72 px V) so upper/lower drawer rows stay out of search_box
            search_box = (max(0, u0 - 105), max(0, v0 - 72), min(W, u0 + 105), min(H, v0 + 72))
        else:
            search_box = (int(W * 0.25), int(H * 0.25), int(W * 0.75), int(H * 0.75))
        red_cu = detect_red_handle_in_drawer(
            bgr_cu,
            depth_cu,
            k_cu,
            T_bc_cu,
            search_box,
            min_depth_mm=70,
            min_area_px=350,
            expand_down_ratio=0.0,
            expand_up_ratio=0.0,
            target_uv=exp_uv,
            target_3d=p_handle_coarse,
            max_dxyz=(MAX_DX, MAX_DY, MAX_DZ),
        )
        if red_cu is not None:
            bbox = red_cu["red_bbox"]
            p_meas = red_cu["p_handle"].copy()
            p_meas[2] = max(table_z + 0.030, p_meas[2] + z_offset)
            diff = p_meas - p_handle_coarse
            if (
                abs(float(diff[0])) <= MAX_DX
                and abs(float(diff[1])) <= MAX_DY
                and abs(float(diff[2])) <= MAX_DZ
                and float(np.linalg.norm(diff)) <= MAX_NORM
            ):
                p_refined = p_meas
                accepted = True
                delta_mm = [round(float(x) * 1000.0, 1) for x in diff]
    else:
        dets = vlm.detect(rgb_cu, f"画面中离镜头最近的透明抽屉最前端拉手前沿（{query}）")
        if dets:
            if exp_uv is not None and len(dets) > 1:
                dets.sort(key=lambda d: math.hypot(0.5 * (d.bbox[0] + d.bbox[2]) - exp_uv[0], 0.5 * (d.bbox[1] + d.bbox[3]) - exp_uv[1]))
            bbox = dets[0].bbox
        elif exp_uv is not None and 20 <= exp_uv[0] <= W - 20 and 20 <= exp_uv[1] <= H - 20:
            u0, v0 = int(round(exp_uv[0])), int(round(exp_uv[1]))
            bbox = (max(0, u0 - 70), max(0, v0 - 28), min(W, u0 + 70), min(H, v0 + 28))
            method = "proj_fallback"

        if bbox is not None:
            try:
                p_meas = estimate_handle_3d_from_bbox(depth_cu, k_cu, T_bc_cu, bbox, min_depth_mm=80)
                p_meas[2] = max(table_z + 0.030, p_meas[2] + z_offset)
                diff = p_meas - p_handle_coarse
                if (
                    abs(float(diff[0])) <= MAX_DX
                    and abs(float(diff[1])) <= MAX_DY
                    and abs(float(diff[2])) <= MAX_DZ
                    and float(np.linalg.norm(diff)) <= MAX_NORM
                ):
                    p_refined = p_meas
                    accepted = True
                    delta_mm = [round(float(x) * 1000.0, 1) for x in diff]
            except RuntimeError:
                pass

    vis = bgr_cu.copy()
    if search_box is not None:
        cv2.rectangle(vis, (search_box[0], search_box[1]), (search_box[2], search_box[3]), (255, 180, 0), 1)
    if bbox is not None:
        x0, y0, x1, y1 = bbox
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 0) if accepted else (0, 165, 255), 2)
        cv2.circle(vis, ((x0 + x1) // 2, (y0 + y1) // 2), 5, (0, 0, 255), -1)
    if exp_uv is not None:
        cv2.drawMarker(vis, (int(round(exp_uv[0])), int(round(exp_uv[1]))), (255, 255, 0), cv2.MARKER_CROSS, 14, 2)
    cv2.putText(
        vis,
        f"Close-up {method} ({(time.monotonic()-t0)*1000:.0f}ms): ok={accepted} dXYZ={delta_mm}mm",
        (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 255, 0), 2,
    )
    out_path = save_path or (RUNTIME / "closeup_handle.jpg")
    cv2.imwrite(str(out_path), vis)
    info = {
        "handle_type": handle_type,
        "method": method,
        "accepted": accepted,
        "bbox": list(bbox) if bbox is not None else None,
        "delta_mm": delta_mm,
        "p_refined_m": np.round(p_refined, 4).tolist(),
        "elapsed_ms": round(1000.0 * (time.monotonic() - t0), 1),
        "image": str(out_path),
    }
    return p_refined, info

def solve_inspect_pose(
    kdl: FastKDL,
    T_fw: np.ndarray,
    p_handle: np.ndarray,
    p_pulled_front: np.ndarray,
    n_pull: np.ndarray,
    pull_m: float,
    q_seed: np.ndarray,
    table_z: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Solve an overhead look-down pose so the wrist camera looks straight into the pulled-out drawer tray."""
    T_wf = np.linalg.inv(T_fw)
    p_interior = p_pulled_front - (0.50 * pull_m) * n_pull
    p_interior[2] = max(table_z + 0.02, p_handle[2] - 0.02)

    min_tip_z = max(table_z + 0.06, p_handle[2] + 0.035)
    alt_seed = np.array([math.atan2(p_interior[1], max(0.1, p_interior[0])), 0.85, -0.90, 1.15, 0.0, 0.0])

    ext_up = float(FINGERTIP_Z - 0.1425)
    candidates = [
        (0.20 + ext_up, 0.08),
        (0.22 + ext_up, 0.10),
        (0.18 + ext_up, 0.06),
        (0.24 + ext_up, 0.13),
        (0.16 + ext_up, 0.07),
        (0.26 + ext_up, 0.16),
    ]
    for up_m, back_m in candidates:
        p_cam = p_interior + back_m * n_pull + np.array([0.0, 0.0, up_m], dtype=float)
        z_cam = p_interior - p_cam
        zn = float(np.linalg.norm(z_cam))
        if zn < 1e-4:
            continue
        z_cam /= zn
        x_cam = np.cross(z_cam, np.array([0.0, 0.0, 1.0], dtype=float))
        xn = float(np.linalg.norm(x_cam))
        if xn < 1e-4:
            x_cam = np.array([0.0, -1.0, 0.0], dtype=float)
        else:
            x_cam /= xn
        y_cam = np.cross(z_cam, x_cam)
        y_cam /= np.linalg.norm(y_cam)

        T_bc = np.eye(4, dtype=float)
        T_bc[:3, :3] = np.column_stack([x_cam, y_cam, z_cam])
        T_bc[:3, 3] = p_cam

        for roll_deg in (0.0, 180.0, -90.0, 90.0):
            ca, sa = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
            Rz = np.array([[ca, -sa, 0, 0], [sa, ca, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
            T_bf = (T_bc @ Rz) @ T_wf
            tip_z = float((T_bf @ np.array([0.0, 0.0, FINGERTIP_Z, 1.0]))[2])
            if tip_z < min_tip_z or T_bf[2, 3] < p_handle[2] + 0.08:
                continue
            q_sol = kdl.ik(T_bf, q_seed)
            if q_sol is None:
                q_sol = kdl.ik(T_bf, alt_seed)
            if q_sol is not None:
                return q_sol, p_cam
    return None


def solve_vertical_drop_pair(
    kdl: FastKDL,
    p_above: np.ndarray,
    p_release: np.ndarray,
    seed_q: np.ndarray,
    preferred_open_xy: np.ndarray | None = None,
    preferred_R: np.ndarray | None = None,
    n_pull: np.ndarray | None = None,
    state_valid_fn=None,
) -> dict | None:
    """Solve a paired (above -> release) top-down drop pose verified with:
      1. Strictly vertical PyKDL straight-line descent & extraction (locked orientation)
      2. Wrist-camera-away constraint when `n_pull` is given (keeps Gemini 305 bracket pointing
         AWAY from the drawer cabinet / upper-row handles, giving ~15 cm extra clearance!)
      3. Full-stroke MoveIt FCL collision verification (`q_above`, `q_mid`, `q_release`) when
         `state_valid_fn` is provided."""
    w_j = np.array([1.0, 1.0, 1.0, 1.5, 2.0, 2.5])
    yaw_b = math.atan2(p_above[1], max(0.1, p_above[0]))
    ik_seeds = [
        seed_q,
        np.array([yaw_b, 1.35, -1.25, 1.25, 0.0, float(seed_q[5])]),
        np.array([yaw_b, 1.55, -1.55, 1.35, 0.0, 2.4]),
        np.array([yaw_b, 1.55, -1.55, 1.35, 0.0, -2.4]),
        np.array([yaw_b, 1.35, -1.25, 1.25, 0.0, 1.57]),
        np.array([yaw_b, 1.35, -1.25, 1.25, 0.0, -1.57]),
    ]
    np2 = None
    if n_pull is not None:
        v = np.asarray(n_pull[:2], dtype=float)
        vn = float(np.linalg.norm(v))
        if vn > 1e-6:
            np2 = v / vn

    def _cam_alignment(R: np.ndarray) -> float:
        """Dot product of wrist-camera protrusion direction (-y_f) with +n_pull (away from cabinet).
        +1.0 = camera faces straight toward robot (safest!); -1.0 = camera sticks straight into upper handle!"""
        if np2 is None:
            return 1.0
        cam_xy = -R[:2, 1]
        cn = float(np.linalg.norm(cam_xy))
        if cn < 1e-6:
            return 0.0
        return float(np.dot(cam_xy / cn, np2))

    def _try_R(R: np.ndarray, tilt_val: float, require_cam_away: bool = True, check_fcl: bool = True):
        cam_align = _cam_alignment(R)
        if require_cam_away and np2 is not None and cam_align < -0.10:
            return None
        off = R @ np.array([0.0, 0.0, GRASP_PAD_Z])
        T_abv = np.eye(4, dtype=float)
        T_abv[:3, :3] = R
        T_abv[:3, 3] = p_above - off
        T_rel = np.eye(4, dtype=float)
        T_rel[:3, :3] = R
        T_rel[:3, 3] = p_release - off

        q_abv = None
        for sd in ik_seeds:
            q_abv = kdl.ik(T_abv, sd)
            if q_abv is not None:
                break
        if q_abv is None:
            return None
        traj_dn, _, _ = kdl.cartesian_line(q_abv, T_rel, linear_speed_mps=0.13)
        if traj_dn is None:
            return None
        pts_dn = traj_dn.joint_trajectory.points
        q_rel = np.array(pts_dn[-1].positions, dtype=float)
        q_mid = np.array(pts_dn[len(pts_dn) // 2].positions, dtype=float)
        if check_fcl and state_valid_fn is not None:
            if (not state_valid_fn(q_abv)) or (not state_valid_fn(q_mid)) or (not state_valid_fn(q_rel)):
                return None
        traj_up, _, _ = kdl.cartesian_line(q_rel, T_abv, linear_speed_mps=0.15)
        if traj_up is None:
            return None
        # Reward camera pointing away from drawer cabinet (+n_pull) and low wrist twist
        cam_bonus = 2.5 * (1.0 - max(0.0, cam_align)) if np2 is not None else 0.0
        cost = float(np.linalg.norm((q_abv - seed_q) * w_j)) + float(np.linalg.norm((q_rel - q_abv) * w_j)) + cam_bonus
        return {
            "q_above": q_abv,
            "q_release": q_rel,
            "T_above": T_abv,
            "T_release": T_rel,
            "traj_down": traj_dn,
            "traj_up": traj_up,
            "tilt_deg": tilt_val,
            "cam_align": round(cam_align, 3),
            "cost": cost,
        }

    # Build rich set of yaw candidates (prioritizing camera facing AWAY from drawer cabinet!)
    rad = np.array([p_above[0], p_above[1], 0.0], dtype=float)
    rn = float(np.linalg.norm(rad))
    rad = rad / rn if rn > 1e-6 else np.array([1.0, 0.0, 0.0])

    u_cands = []
    if preferred_open_xy is not None:
        u0 = np.array([preferred_open_xy[0], preferred_open_xy[1], 0.0], dtype=float)
        un = float(np.linalg.norm(u0))
        if un > 1e-6:
            u0 /= un
            u_cands.extend([u0, -u0])
    # For z_f ~ [0, 0, -1], x_f = [-n_pull_y, n_pull_x, 0] -> y_f = z_f x x_f = -n_pull -> -y_f = +n_pull (camera AWAY!)
    if np2 is not None:
        u_best = np.array([np2[1], -np2[0], 0.0], dtype=float)
        for deg in (0.0, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0):
            ca, sa = math.cos(math.radians(deg)), math.sin(math.radians(deg))
            u_cands.append(np.array([ca * u_best[0] - sa * u_best[1], sa * u_best[0] + ca * u_best[1], 0.0], dtype=float))
    u_cands.extend([np.array([0.0, 1.0, 0.0]), np.array([0.0, -1.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0])])

    # Pass A: Strictly require camera-away AND FCL collision-free; Pass B (fallback only if needed): relax cam-away
    passes = [(True, True), (False, True), (True, False), (False, False)] if state_valid_fn is not None else [(True, False), (False, False)]
    for req_cam, req_fcl in passes:
        if preferred_R is not None:
            res = _try_R(preferred_R, -1.0, require_cam_away=req_cam, check_fcl=req_fcl)
            if res is not None:
                return res

        for tilt_deg in (0.0, 10.0, 18.0, 26.0, 34.0, 42.0, 48.0):
            th = math.radians(tilt_deg)
            z_f = np.array([math.sin(th) * rad[0], math.sin(th) * rad[1], -math.cos(th)], dtype=float)
            z_f /= np.linalg.norm(z_f)
            best = None
            for u_try in u_cands:
                x_f = u_try - np.dot(u_try, z_f) * z_f
                xn = float(np.linalg.norm(x_f))
                if xn < 1e-5:
                    continue
                x_f /= xn
                y_f = np.cross(z_f, x_f)
                y_f /= np.linalg.norm(y_f)
                R = np.column_stack([x_f, y_f, z_f])
                res = _try_R(R, tilt_deg, require_cam_away=req_cam, check_fcl=req_fcl)
                if res is not None and (best is None or res["cost"] < best["cost"]):
                    best = res
            if best is not None:
                return best
    return None


def inspect_drawer_contents(vlm: VLMDetector, bgr: np.ndarray, drawer_name: str) -> dict:
    """Use the configured VLM to list objects inside the opened drawer AND pinpoint the best open drop spot."""
    h, w = bgr.shape[:2]
    img = bgr
    if w > 800:
        scale = 800.0 / w
        img = cv2.resize(bgr, (800, int(round(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise RuntimeError("Failed to encode drawer inspection JPEG")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    prompt = (
        f"你正在通过机械臂腕部相机从正上方俯视“{drawer_name}”抽屉。\n"
        "请完成三件事：\n"
        "1. 首先判断这个目标抽屉是否已经真正拉开（抽屉内部开口明显向前伸出暴露在白色柜顶外面，至少露出约 5 厘米可供垂直放入物体）；"
        "如果只看到闭合的柜顶或几乎没露出内部开口，必须输出 is_open=false；\n"
        "2. 如果已拉开，仔细辨认抽屉盒内部放着哪些物品（不要把抽屉外桌面上的东西算进去）；\n"
        "3. 如果已拉开，标出抽屉顶部完全露出来的敞开开口区域（不含被上方白色柜顶遮住的阴影后部）的归一化坐标(0-1000)："
        "tray_bbox_norm1000=[x1,y1,x2,y2]，以及这个敞开区域的【正中间】（前后居中、左右居中，不要靠后靠近柜顶，也不要贴最前边沿）"
        "作为垂直放入小物件的落点中心 drop_point_norm1000=[x,y]。\n"
        "严格只输出 JSON，不要多余文字：\n"
        '{"is_open": true, "open_cm_est": 10, "open_reason": "简述是否拉开", "is_empty": false, '
        '"items": [{"name": "物品中文名", "count": 1, "detail": "颜色/外观简述"}], '
        '"summary": "一句话中文总结抽屉里有什么", '
        '"tray_bbox_norm1000": [300, 300, 700, 700], "drop_point_norm1000": [500, 500]}'
    )
    body = {
        "model": vlm.model,
        "temperature": 0.1,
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
                return data
        except json.JSONDecodeError:
            pass
    return {"is_empty": False, "items": [], "summary": text}


def run_overhead_inspect(
    node: RRTGraspNode,
    kdl: FastKDL,
    vlm: VLMDetector,
    drawer_name: str,
    p_handle_closed: np.ndarray,
    p_handle_open: np.ndarray,
    n_pull: np.ndarray,
    open_depth_m: float,
    q_start: np.ndarray,
    table_z: float,
    vel_scale: float = 0.15,
    save_path: Path | None = None,
) -> tuple[dict, dict | None, np.ndarray | None]:
    """Move wrist camera above opened drawer, inspect contents, measure exact centered 3D drop_pose,
    and save annotated drawer_inside.jpg. Returns (inspection, drop_pose_rec, q_inspect_or_None)."""
    print(f"[INSPECT] Moving wrist camera above opened drawer '{drawer_name}' to inspect & measure drop pose...", flush=True)
    sol_ins = solve_inspect_pose(kdl, node.T_fw, p_handle_closed, p_handle_open, n_pull, open_depth_m, q_start, table_z)
    q_ins_out = None
    if sol_ins is not None:
        q_ins, p_cam_ins = sol_ins
        traj_ins, _ = node.plan_rrt_live(
            node.q, q_ins, vel_scale=vel_scale, acc_scale=vel_scale,
            table_z=table_z, exclude_centers=[(p_handle_open, 0.08)], attach_gripper=True, kdl=kdl,
        )
        err_ins = node.execute_trajectory(traj_ins, q_ins, keep_active=False)
        q_ins_out = q_ins
        print(f"      Camera positioned above drawer at {np.round(p_cam_ins, 3)} m (err {err_ins:.2f} deg).", flush=True)
    else:
        print("      [WARN] Could not solve overhead look-in IK; inspecting from current pose.", flush=True)

    bgr_in, depth_in, k_in, q_in = node.capture_fresh_rgbd(settle_s=0.20)
    T_bc_in = kdl.fk(q_in) @ node.T_fw
    inside_path = save_path or (RUNTIME / "drawer_inside.jpg")
    t_ins = time.monotonic()
    inspection = inspect_drawer_contents(vlm, bgr_in, drawer_name)
    inspection["is_open"] = bool(inspection.get("is_open", True))
    inspection["open_cm_est"] = float(inspection.get("open_cm_est", 0.0) or 0.0)
    inspection["image"] = str(inside_path)
    inspection["elapsed_ms"] = round(1000.0 * (time.monotonic() - t_ins), 1)
    print(
        f"      Overhead inspect open check: is_open={inspection['is_open']} (~{inspection['open_cm_est']:.0f}cm: {inspection.get('open_reason', '')})",
        flush=True,
    )
    if not inspection["is_open"]:
        cv2.imwrite(str(inside_path), bgr_in)
        return inspection, None, q_ins_out

    H_in, W_in = bgr_in.shape[:2]
    lat_axis = np.array([-n_pull[1], n_pull[0], 0.0], dtype=float)
    # Protruding T-handle tip sits ~3.5 cm IN FRONT of the actual drawer front inner wall!
    # Measure all interior tray positions from p_front_wall (not handle tip) so drop lands squarely INSIDE the tray.
    p_front_wall = p_handle_open - 0.035 * n_pull
    ax_geo = min(0.050, max(0.036, 0.36 * open_depth_m))
    p_geo_center = p_front_wall - ax_geo * n_pull
    p_tray_3d = np.array([p_geo_center[0], p_geo_center[1], max(table_z + 0.015, p_handle_closed[2] - 0.030)], dtype=float)
    drop_uv = None
    dp_norm = inspection.get("drop_point_norm1000")
    if isinstance(dp_norm, (list, tuple)) and len(dp_norm) == 2:
        try:
            u_px = float(np.clip(float(dp_norm[0]) * W_in / 1000.0, 20, W_in - 20))
            v_px = float(np.clip(float(dp_norm[1]) * H_in / 1000.0, 20, H_in - 20))
            drop_uv = (u_px, v_px)
            patch_d = depth_in[max(0, int(v_px) - 14):min(H_in, int(v_px) + 14), max(0, int(u_px) - 14):min(W_in, int(u_px) + 14)]
            valid_d = patch_d[(patch_d >= 90) & (patch_d < 900)]
            if valid_d.size >= 10:
                zm = float(np.median(valid_d)) * 0.001
                fx_i, fy_i, cx_i, cy_i = float(k_in[0, 0]), float(k_in[1, 1]), float(k_in[0, 2]), float(k_in[1, 2])
                p_cam_d = np.array([(u_px - cx_i) * zm / fx_i, (v_px - cy_i) * zm / fy_i, zm], dtype=float)
                p_w_d = T_bc_in[:3, :3] @ p_cam_d + T_bc_in[:3, 3]
                ax_rel = float(np.dot(p_w_d - p_front_wall, -n_pull))
                lat_rel = float(np.dot(p_w_d - p_front_wall, lat_axis))
                # Reject VLM hallucinated drop points that fall on the tabletop OUTSIDE the drawer!
                z_ok = float(p_w_d[2]) >= (float(p_handle_closed[2]) - 0.055)
                in_tray = (ax_rel >= 0.005) and (ax_rel <= open_depth_m + 0.03) and (abs(lat_rel) <= 0.065)
                if z_ok and in_tray:
                    ax_lo = min(0.034, 0.30 * open_depth_m)
                    ax_hi = min(0.054, 0.46 * open_depth_m)
                    ax_clamped = float(np.clip(ax_rel, ax_lo, max(ax_lo + 0.005, ax_hi)))
                    lat_clamped = float(np.clip(lat_rel, -0.022, 0.022))
                    p_clamped = p_front_wall - ax_clamped * n_pull + lat_clamped * lat_axis
                    p_clamped[2] = float(np.clip(p_w_d[2], max(table_z + 0.015, p_handle_closed[2] - 0.045), p_handle_closed[2] + 0.010))
                    p_tray_3d = p_clamped
                else:
                    print(
                        f"      VLM drop_point outside tray (ax={ax_rel*100:.1f}cm, lat={lat_rel*100:.1f}cm, z={p_w_d[2]:.3f}m) -> using exact geometric tray center {np.round(p_tray_3d, 3)}",
                        flush=True,
                    )
        except (ValueError, TypeError):
            pass

    p_in_cam_drop = np.linalg.inv(T_bc_in) @ np.append(p_tray_3d, 1.0)
    if p_in_cam_drop[2] > 0.05:
        drop_uv = (
            float(k_in[0, 0] * p_in_cam_drop[0] / p_in_cam_drop[2] + k_in[0, 2]),
            float(k_in[1, 1] * p_in_cam_drop[1] / p_in_cam_drop[2] + k_in[1, 2]),
        )

    z_rim = float(p_handle_closed[2])
    z_rel = max(z_rim + 0.040, p_tray_3d[2] + 0.068)
    z_abv = max(z_rel + 0.065, z_rim + 0.105, p_tray_3d[2] + 0.135)
    p_drop_above = np.array([p_tray_3d[0], p_tray_3d[1], z_abv], dtype=float)
    p_drop_release = np.array([p_tray_3d[0], p_tray_3d[1], z_rel], dtype=float)
    drop_sol = solve_vertical_drop_pair(kdl, p_drop_above, p_drop_release, q_in, n_pull=n_pull)
    drop_pose_rec = None
    if drop_sol is not None:
        drop_pose_rec = {
            "p_tray_3d_m": np.round(p_tray_3d, 4).tolist(),
            "p_drop_above_m": np.round(p_drop_above, 4).tolist(),
            "p_drop_release_m": np.round(p_drop_release, 4).tolist(),
            "T_flange_above": np.round(drop_sol["T_above"], 6).tolist(),
            "T_flange_release": np.round(drop_sol["T_release"], 6).tolist(),
            "q_above_rad": [round(float(x), 5) for x in drop_sol["q_above"]],
            "q_release_rad": [round(float(x), 5) for x in drop_sol["q_release"]],
            "tilt_deg": drop_sol["tilt_deg"],
            "drop_uv_px": [round(drop_uv[0], 1), round(drop_uv[1], 1)] if drop_uv else None,
            "measured_from": "inspect_overhead_rgbd",
        }
        print(
            f"      Recorded exact centered drop_pose (tilt={drop_sol['tilt_deg']:.0f}deg): "
            f"above={np.round(p_drop_above, 4)} -> release={np.round(p_drop_release, 4)}",
            flush=True,
        )

    vis_in = bgr_in.copy()
    tb = inspection.get("tray_bbox_norm1000")
    if isinstance(tb, (list, tuple)) and len(tb) == 4:
        try:
            tx0, ty0 = int(float(tb[0]) * W_in / 1000.0), int(float(tb[1]) * H_in / 1000.0)
            tx1, ty1 = int(float(tb[2]) * W_in / 1000.0), int(float(tb[3]) * H_in / 1000.0)
            cv2.rectangle(vis_in, (tx0, ty0), (tx1, ty1), (255, 255, 0), 2)
        except (ValueError, TypeError):
            pass
    if drop_uv is not None:
        ux, vx = int(round(drop_uv[0])), int(round(drop_uv[1]))
        cv2.circle(vis_in, (ux, vx), 8, (0, 255, 0), 2)
        cv2.drawMarker(vis_in, (ux, vx), (0, 255, 0), cv2.MARKER_CROSS, 18, 2)
        cv2.putText(vis_in, f"DROP {np.round(p_drop_release, 3).tolist()}", (max(8, ux - 90), max(22, vx - 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    cv2.imwrite(str(inside_path), vis_in)

    print(f"      === 抽屉「{drawer_name}」内部内容 ({inspection['elapsed_ms']:.0f} ms) ===", flush=True)
    if inspection.get("is_empty"):
        print("      抽屉里面是空的。", flush=True)
    else:
        for idx, it in enumerate(inspection.get("items", []), 1):
            name = it.get("name", "未知物品")
            cnt = it.get("count", 1)
            det_s = it.get("detail", "")
            suffix = f"（{det_s}）" if det_s else ""
            print(f"      {idx}. {name} ×{cnt}{suffix}", flush=True)
    if inspection.get("summary"):
        print(f"      总结：{inspection['summary']}", flush=True)
    return inspection, drop_pose_rec, q_ins_out

def draw_drawer_overlay(
    bgr: np.ndarray,
    bbox: tuple[int, int, int, int],
    p_handle: np.ndarray,
    pull_yaw_deg: float,
    pitch_deg: float,
    pull_m: float,
    extra: str = "",
) -> np.ndarray:
    vis = bgr.copy()
    x0, y0, x1, y1 = bbox
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 255, 0), 2)
    cv2.circle(vis, (cx, cy), 5, (0, 0, 255), -1)
    cv2.putText(vis, "DRAWER HANDLE", (x0, max(22, y0 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    lines = [
        f"Handle 3D: [{p_handle[0]:.3f}, {p_handle[1]:.3f}, {p_handle[2]:.3f}] m",
        f"Parallel Pull: {pull_m*100:.1f} cm | yaw={pull_yaw_deg:.1f} deg | pitch={pitch_deg:.0f} deg",
    ]
    if extra:
        lines.append(extra)
    for i, line in enumerate(lines):
        cv2.putText(vis, line, (10, 26 + i * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(vis, line, (10, 26 + i * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return vis


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["plan", "pull", "push"])
    ap.add_argument("--drawer", default="左上", help="Drawer target: 左上/右上/左下/右下 or any Chinese description")
    ap.add_argument("--scan-deg", default=",".join(str(x) for x in DEFAULT_FRONT_SCAN_DEG), help="Front scan pose (deg)")
    ap.add_argument("--skip-scan", action="store_true", help="Use current camera view without moving to front scan pose")
    ap.add_argument("--pull", type=float, default=0.08, help="Parallel horizontal pull/push distance (m)")
    ap.add_argument("--pre-dist", type=float, default=0.115, help="Close-up standoff in front of handle for precision re-localization (m)")
    ap.add_argument("--no-closeup-handle", action="store_true", help="Skip close-up handle re-localization before insertion")
    ap.add_argument("--push-in", type=float, default=0.0, help="Fingertip bite depth past handle front edge (m; default 0.0)")
    ap.add_argument("--open-width", type=float, default=0.032, help="Gripper opening when straddling handle lip (m)")
    ap.add_argument("--grip-force", type=float, default=1.1, help=f"Pinch force on handle N (capped to {MIN_GRIP_FORCE}..{MAX_GRIP_FORCE} N)")
    ap.add_argument("--z-offset", type=float, default=0.0, help="Manual vertical offset on handle height (m; default 0.0)")
    ap.add_argument("--yaw-deg", type=float, default=None, help="Manual pull axis yaw in deg (0 = straight -x); omit for auto plane fit")
    ap.add_argument("--vel", type=float, default=0.38, help="RRTConnect approach velocity scaling")
    ap.add_argument("--pull-speed", type=float, default=0.145, help="Parallel straight-line pull speed (m/s)")
    ap.add_argument("--inspect", action="store_true", help="Explicitly enable overhead inspect after pull (enabled by default)")
    ap.add_argument("--no-inspect", action="store_true", help="Skip overhead inspect after pulling drawer open")
    ap.add_argument("--close", action="store_true", help="After pulling (and optional --inspect), push the drawer closed again")
    ap.add_argument("--no-return-scan", action="store_true", help="Do not return to front scan pose after finishing")
    args = ap.parse_args()

    t_start = time.monotonic()
    RUNTIME.mkdir(parents=True, exist_ok=True)
    query = DRAWER_ALIASES.get(args.drawer.strip(), args.drawer.strip())
    kdl = FastKDL()

    rclpy.init()
    node = RRTGraspNode()
    try:
        need_move = (args.action in ("pull", "push")) or (not args.skip_scan)
        node.wait_sensors(need_camera=True, timeout=6.0)
        if need_move:
            node.open_control_gate()
            node.enter_can_control()

        # Step 1: Front scan pose via Bi-directional RRT
        scan_q = np.radians([float(x) for x in args.scan_deg.split(",")])
        if not args.skip_scan:
            err_cur = float(np.max(np.abs(np.degrees(node.q - scan_q))))
            if err_cur > 2.5:
                print(f"[1/4] Moving via Bi-directional RRT to front scan pose {np.round(np.degrees(scan_q), 1)} deg...", flush=True)
                traj_s, _ = node.plan_rrt_live(node.q, scan_q, vel_scale=args.vel, acc_scale=args.vel, kdl=kdl)
                err_s = node.execute_trajectory(traj_s, scan_q, keep_active=True)
                print(f"      Reached front scan pose (err {err_s:.2f} deg).", flush=True)
            else:
                print(f"[1/4] Already at front scan pose (err {err_cur:.2f} deg).", flush=True)

        # Step 2: Capture front RGB-D & localize drawer handle + fit horizontal pull axis
        print(f"[2/4] Detecting drawer handle: {query}...", flush=True)
        bgr, depth_mm, k_mat, q_scan = node.capture_fresh_rgbd(settle_s=0.14)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        cv2.imwrite(str(RUNTIME / "scan_color.jpg"), bgr)

        T_bc = kdl.fk(q_scan) @ node.T_fw
        pts_world = depth_to_world_cloud(depth_mm, k_mat, T_bc, stride=4)
        table_z = estimate_table_z(pts_world, default_z=0.0)
        node.set_scene(build_planning_scene(table_z, np.zeros((0, 3)), 0.03, attach_gripper=False))

        vlm = VLMDetector.from_env()
        t_v = time.monotonic()
        dets = vlm.detect(rgb, query)
        if not dets:
            raise RuntimeError(f"Drawer handle {query} not found in {RUNTIME / scan_color.jpg}")
        det = dets[0]
        p_handle, n_pull, pull_yaw_deg, h_meta = estimate_handle_and_pull_axis(
            depth_mm, k_mat, T_bc, det.bbox, override_yaw_deg=args.yaw_deg, bgr=bgr, return_meta=True
        )
        handle_type = h_meta["handle_type"]
        tcp_z = handle_tcp_z(handle_type)
        open_width_use = max(args.open_width, RED_HANDLE_OPEN_WIDTH) if handle_type == "red_handle" else args.open_width
        p_handle[2] = max(table_z + 0.030, p_handle[2] + args.z_offset)
        print(
            f"      Handle localized ({1000*(time.monotonic()-t_v):.0f} ms): type={handle_type} bbox={det.bbox} "
            f"-> 3D={np.round(p_handle, 4)} m | pull_axis={np.round(n_pull[:2], 3)} (yaw={pull_yaw_deg:.1f} deg, cues={h_meta['axis_debug']})",
            flush=True,
        )

        # Step 3: Fast in-process PyKDL pitch selection & parallel Cartesian path planning (~2 ms total!)
        t_p = time.monotonic()
        print("[3/4] Planning Bi-directional RRT approach + in-process PyKDL parallel Cartesian pull...", flush=True)
        p_pre = p_handle + args.pre_dist * n_pull
        if args.action == "push":
            p_contact = (p_handle - args.push_in * n_pull) if handle_type == "red_handle" else (p_handle + 0.015 * n_pull)
            p_end = p_contact - args.pull * n_pull
            p_retract = p_end + 0.045 * n_pull
        else:
            p_contact = p_handle - args.push_in * n_pull
            p_end = p_contact + args.pull * n_pull
            p_retract = p_end + 0.035 * n_pull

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
            q_pre = kdl.ik(T_pre, q_scan)
            if q_pre is None:
                q_pre = kdl.ik(T_pre, seed_base)
            if q_pre is None:
                continue

            traj_in, _, ms_in = kdl.cartesian_line(q_pre, T_contact, linear_speed_mps=0.15)
            if traj_in is None:
                continue
            q_contact = np.array(traj_in.joint_trajectory.points[-1].positions, dtype=float)

            traj_pull, _, ms_pull = kdl.cartesian_line(q_contact, T_end, linear_speed_mps=args.pull_speed)
            if traj_pull is None:
                continue
            q_end = np.array(traj_pull.joint_trajectory.points[-1].positions, dtype=float)

            traj_ret, _, _ = kdl.cartesian_line(q_end, T_ret, linear_speed_mps=0.19)
            q_ret = np.array(traj_ret.joint_trajectory.points[-1].positions, dtype=float) if traj_ret is not None else q_end
            chosen = (pitch_deg, R, q_pre, q_contact, q_end, q_ret, traj_in, traj_pull, traj_ret, max(ms_in, ms_pull))
            break

        if chosen is None:
            raise RuntimeError(f"Could not find a 100% PyKDL parallel pull ({args.pull*100:.0f} cm) at handle {np.round(p_handle, 3)}")

        pitch_deg, R_fixed, q_pre, q_contact, q_end, q_ret, traj_in, traj_pull, traj_ret, max_step = chosen
        pykdl_ms = 1000.0 * (time.monotonic() - t_p)
        traj_approach, dur_app = node.plan_rrt_live(
            q_scan, q_pre, vel_scale=args.vel, acc_scale=args.vel,
            table_z=table_z, exclude_centers=[(p_handle, 0.11)], attach_gripper=True, kdl=kdl,
        )
        print(
            f"      Plan OK (PyKDL {pykdl_ms:.1f} ms): pitch={pitch_deg:.0f}deg | RRT approach {dur_app:.2f}s | "
            f"parallel {args.action} {args.pull*100:.1f} cm (max_step={max_step:.1f}deg)",
            flush=True,
        )

        overlay = draw_drawer_overlay(
            bgr, det.bbox, p_handle, pull_yaw_deg, pitch_deg, args.pull,
            extra=f"Mode={handle_type} | z_off={args.z_offset*1000:+.0f}mm | push_in={args.push_in*1000:+.0f}mm | open={open_width_use*1000:.0f}mm",
        )
        if h_meta.get("red_bbox"):
            rx0, ry0, rx1, ry1 = h_meta["red_bbox"]
            cv2.rectangle(overlay, (rx0, ry0), (rx1, ry1), (0, 255, 0), 2)
            cv2.putText(overlay, "RED HANDLE (SIDE PINCH)", (rx0, max(20, ry0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 0), 2)
        cv2.imwrite(str(RUNTIME / "overlay.jpg"), overlay)

        report = {
            "action": args.action,
            "drawer": args.drawer,
            "handle_type": handle_type,
            "axis_debug": h_meta["axis_debug"],
            "query": query,
            "kinematics": "In-process C++ PyKDL (JL-WDLS)",
            "pykdl_plan_ms": round(pykdl_ms, 2),
            "z_offset_m": args.z_offset,
            "push_in_m": args.push_in,
            "bbox": list(det.bbox),
            "handle_3d_m": np.round(p_handle, 4).tolist(),
            "pull_axis_xy": np.round(n_pull[:2], 4).tolist(),
            "pull_yaw_deg": round(pull_yaw_deg, 2),
            "pitch_deg": pitch_deg,
            "pull_m": args.pull,
            "overlay_image": str(RUNTIME / "overlay.jpg"),
        }
        (RUNTIME / "plan.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

        if args.action == "plan":
            save_drawer(args.drawer, {
                "p_handle_closed_m": np.round(p_handle, 4).tolist(),
                "pull_axis_xy": np.round(n_pull[:2], 4).tolist(),
                "pull_yaw_deg": round(pull_yaw_deg, 2),
                "pitch_deg": pitch_deg,
            }, source="drawer_pull.plan")
            print(f"[DONE] Drawer plan verified in {time.monotonic()-t_start:.2f}s. Saved {RUNTIME / 'overlay.jpg'}", flush=True)
            return

        # Step 4: Execute directly using PyKDL straight-line paths (no visual servo)
        capped_force = float(np.clip(args.grip_force, MIN_GRIP_FORCE, MAX_GRIP_FORCE))
        if args.action == "push":
            if handle_type == "red_handle":
                print("[4/4] Red handle detected -> pre-opening -> RRT approach -> close-up lock -> pinching red handle to close...", flush=True)
                node.set_gripper(open_width_use, force_n=1.0)
                node.execute_trajectory(traj_approach, q_pre, keep_active=False)
                if not args.no_closeup_handle:
                    p_ref, cu_p = relocalize_handle_closeup(
                        node, kdl, vlm, query, p_handle, n_pull, table_z, z_offset=args.z_offset, handle_type="red_handle"
                    )
                    print(f"      Close-up red handle reloc ({cu_p['elapsed_ms']:.0f}ms): ok={cu_p['accepted']} dXYZ={cu_p['delta_mm']}mm", flush=True)
                    if cu_p["accepted"]:
                        p_handle = p_ref
                        p_pre_r = p_handle + 0.085 * n_pull
                        p_contact = p_handle - args.push_in * n_pull
                        p_end = p_contact - args.pull * n_pull
                        p_retract = p_end + 0.045 * n_pull
                        off_p = R_fixed @ np.array([0.0, 0.0, tcp_z])
                        def _pp(pt):
                            T = np.eye(4, dtype=float); T[:3, :3] = R_fixed; T[:3, 3] = pt - off_p; return T
                        t_al, _, _ = kdl.cartesian_line(node.q, _pp(p_pre_r), 0.06)
                        q_al = np.array(t_al.joint_trajectory.points[-1].positions, dtype=float) if t_al is not None else node.q.copy()
                        t_in_p, _, _ = kdl.cartesian_line(q_al, _pp(p_contact), 0.05)
                        if t_in_p is not None:
                            q_cp = np.array(t_in_p.joint_trajectory.points[-1].positions, dtype=float)
                            t_pu_p, _, _ = kdl.cartesian_line(q_cp, _pp(p_end), args.pull_speed)
                            if t_pu_p is not None:
                                q_ep = np.array(t_pu_p.joint_trajectory.points[-1].positions, dtype=float)
                                t_rt_p, _, _ = kdl.cartesian_line(q_ep, _pp(p_retract), 0.06)
                                if t_al is not None:
                                    node.execute_trajectory(t_al, q_al, keep_active=True)
                                traj_in, q_contact, traj_pull, q_end = t_in_p, q_cp, t_pu_p, q_ep
                                traj_ret = t_rt_p
                                q_ret = np.array(t_rt_p.joint_trajectory.points[-1].positions, dtype=float) if t_rt_p is not None else q_ep
                node.execute_trajectory(traj_in, q_contact, keep_active=False)
                g_pinch_cl = node.close_gentle(0.0, force_n=capped_force)
                print(f"      Pinched red handle to push shut -> {g_pinch_cl}", flush=True)
                err_push = node.execute_trajectory(traj_pull, q_end, keep_active=False)
                node.release_gentle(delta_m=0.025, steps=6, step_dt=0.06, force_n=0.95)
                if traj_ret is not None:
                    node.execute_trajectory(traj_ret, q_ret, keep_active=False)
            else:
                print("[4/4] Closing gripper -> RRT approach -> PyKDL parallel push...", flush=True)
                node.set_gripper(0.0, force_n=capped_force)
                node.execute_trajectory(traj_approach, q_pre, keep_active=True)
                node.execute_trajectory(traj_in, q_contact, keep_active=True)
                err_push = node.execute_trajectory(traj_pull, q_end, keep_active=traj_ret is not None)
                if traj_ret is not None:
                    node.execute_trajectory(traj_ret, q_ret, keep_active=False)
            save_drawer(args.drawer, {
                "is_open": False,
                "open_depth_m": 0.0,
                "p_handle_closed_m": np.round(p_end, 4).tolist(),
                "pull_axis_xy": np.round(n_pull[:2], 4).tolist(),
                "pull_yaw_deg": round(pull_yaw_deg, 2),
                "pitch_deg": pitch_deg,
            }, source="drawer_pull.push")
            if not args.no_return_scan:
                traj_rs, _ = node.plan_rrt_live(node.q, scan_q, vel_scale=args.vel, acc_scale=args.vel, table_z=table_z, kdl=kdl)
                err_rs = node.execute_trajectory(traj_rs, scan_q, keep_active=False)
                print(f"      Returned to front scan pose (err {err_rs:.2f} deg).", flush=True)
            print(f"[DONE] Pushed drawer closed (err {err_push:.2f} deg). Total: {time.monotonic()-t_start:.2f}s!", flush=True)
            return

        print("[4/4] Pre-opening gripper -> RRT approach -> close-up handle precision re-localization -> PyKDL insert & pull...", flush=True)
        g_open = node.set_gripper(open_width_use, force_n=1.0)
        print(f"      Gripper pre-opened -> {g_open}", flush=True)

        err_app = node.execute_trajectory(traj_approach, q_pre, keep_active=False)
        print(f"      Reached close-up pre-align pose (err {err_app:.2f} deg).", flush=True)

        closeup_info = None
        if not args.no_closeup_handle:
            p_handle_ref, closeup_info = relocalize_handle_closeup(
                node, kdl, vlm, query, p_handle, n_pull, table_z, z_offset=args.z_offset, handle_type=handle_type
            )
            print(
                f"      Close-up handle reloc ({closeup_info['method']}, {closeup_info['elapsed_ms']:.0f} ms): "
                f"accepted={closeup_info['accepted']} dXYZ={closeup_info['delta_mm']} mm -> {np.round(p_handle_ref, 4)}",
                flush=True,
            )
            report["closeup_reloc"] = closeup_info
            if closeup_info["accepted"]:
                p_handle = p_handle_ref
                p_pre_ref = p_handle + 0.085 * n_pull
                p_contact = p_handle - args.push_in * n_pull
                p_end = p_contact + args.pull * n_pull
                p_retract = p_end + 0.035 * n_pull
                offset_fixed = R_fixed @ np.array([0.0, 0.0, tcp_z])

                def _pose_r(p_tcp):
                    T = np.eye(4, dtype=float)
                    T[:3, :3] = R_fixed
                    T[:3, 3] = p_tcp - offset_fixed
                    return T

                # First align laterally/vertically at standoff 8.5 cm, then insert strictly straight along -n_pull!
                t_align, _, _ = kdl.cartesian_line(node.q, _pose_r(p_pre_ref), linear_speed_mps=0.19)
                q_align = np.array(t_align.joint_trajectory.points[-1].positions, dtype=float) if t_align is not None else node.q.copy()
                t_in, _, _ = kdl.cartesian_line(q_align, _pose_r(p_contact), linear_speed_mps=0.15)
                if t_in is not None:
                    q_c = np.array(t_in.joint_trajectory.points[-1].positions, dtype=float)
                    t_p, _, _ = kdl.cartesian_line(q_c, _pose_r(p_end), linear_speed_mps=args.pull_speed)
                    if t_p is not None:
                        q_e = np.array(t_p.joint_trajectory.points[-1].positions, dtype=float)
                        t_r, _, _ = kdl.cartesian_line(q_e, _pose_r(p_retract), linear_speed_mps=0.19)
                        if t_align is not None:
                            node.execute_trajectory(t_align, q_align, keep_active=True)
                        traj_in, q_contact, traj_pull, q_end = t_in, q_c, t_p, q_e
                        traj_ret = t_r
                        q_ret = np.array(t_r.joint_trajectory.points[-1].positions, dtype=float) if t_r is not None else q_e

        err_in = node.execute_trajectory(traj_in, q_contact, keep_active=False)
        print(f"      Inserted onto handle lip (err {err_in:.2f} deg). Pinching...", flush=True)

        g_pinch = node.close_gentle(0.0, force_n=capped_force)
        print(f"      Pinched handle -> {g_pinch}", flush=True)

        err_pull = node.execute_trajectory(traj_pull, q_end, keep_active=False)
        print(f"      Pulled drawer {args.pull*100:.1f} cm in parallel straight line (err {err_pull:.2f} deg)!", flush=True)
        p_close_ret_default = p_handle + 0.045 * n_pull
        close_pose_rec = {
            "q_push_start_rad": [round(float(x), 5) for x in q_ret],
            "p_push_start_m": np.round(p_retract, 4).tolist(),
            "p_close_end_m": np.round(p_handle, 4).tolist(),
            "p_close_retract_m": np.round(p_close_ret_default, 4).tolist(),
            "R_fixed": np.round(R_fixed, 6).tolist(),
            "pitch_deg": pitch_deg,
            "handle_type": handle_type,
            "p_handle_open_m": np.round(p_end, 4).tolist(),
        }

        g_rel = node.set_gripper(max(open_width_use + 0.01, 0.055), force_n=1.0)
        print(f"      Released handle -> {g_rel}", flush=True)

        if traj_ret is not None:
            err_ret = node.execute_trajectory(traj_ret, q_ret, keep_active=False)
            print(f"      Retracted clear of handle (err {err_ret:.2f} deg).", flush=True)

        do_inspect = not args.no_inspect
        inspection = None
        drop_pose_rec = None
        q_ins_done = None
        if do_inspect:
            inspection, drop_pose_rec, q_ins_done = run_overhead_inspect(
                node, kdl, vlm, args.drawer, p_handle, p_end, n_pull, args.pull,
                q_ret, table_z, vel_scale=args.vel, save_path=RUNTIME / "drawer_inside.jpg",
            )
            if not inspection.get("is_open", True):
                print("      [WARN] Overhead inspect indicates drawer did NOT open; retrying pull with +8mm deeper bite...", flush=True)
                p_contact_r = p_handle - (args.push_in + 0.008) * n_pull
                p_end_r = p_contact_r + args.pull * n_pull
                p_ret_r = p_end_r + 0.035 * n_pull
                p_pre_r = p_handle + 0.095 * n_pull
                off_r = R_fixed @ np.array([0.0, 0.0, tcp_z])
                def _pr(pt):
                    T = np.eye(4, dtype=float); T[:3, :3] = R_fixed; T[:3, 3] = pt - off_r; return T
                q_pre_r = kdl.ik(_pr(p_pre_r), q_pre)
                if q_pre_r is not None:
                    t_in_r, _, _ = kdl.cartesian_line(q_pre_r, _pr(p_contact_r), 0.05)
                    if t_in_r is not None:
                        q_c_r = np.array(t_in_r.joint_trajectory.points[-1].positions, dtype=float)
                        t_p_r, _, _ = kdl.cartesian_line(q_c_r, _pr(p_end_r), args.pull_speed)
                        if t_p_r is not None:
                            q_e_r = np.array(t_p_r.joint_trajectory.points[-1].positions, dtype=float)
                            t_ret_r, _, _ = kdl.cartesian_line(q_e_r, _pr(p_ret_r), 0.06)
                            q_ret_r = np.array(t_ret_r.joint_trajectory.points[-1].positions, dtype=float) if t_ret_r is not None else q_e_r
                            node.set_gripper(open_width_use, force_n=1.0)
                            t_to_pre, _ = node.plan_rrt_live(
                                node.q, q_pre_r, vel_scale=args.vel, acc_scale=args.vel,
                                table_z=table_z, exclude_centers=[(p_handle, 0.11)], attach_gripper=True, kdl=kdl,
                            )
                            node.execute_trajectory(t_to_pre, q_pre_r, keep_active=True)
                            node.execute_trajectory(t_in_r, q_c_r, keep_active=False)
                            node.close_gentle(0.0, force_n=capped_force)
                            node.execute_trajectory(t_p_r, q_e_r, keep_active=False)
                            node.set_gripper(max(open_width_use + 0.01, 0.055), force_n=1.0)
                            if t_ret_r is not None:
                                node.execute_trajectory(t_ret_r, q_ret_r, keep_active=False)
                            p_end, p_retract, q_ret = p_end_r, p_ret_r, q_ret_r
                            close_pose_rec["q_push_start_rad"] = [round(float(x), 5) for x in q_ret]
                            close_pose_rec["p_push_start_m"] = np.round(p_retract, 4).tolist()
                            inspection, drop_pose_rec, q_ins_done = run_overhead_inspect(
                                node, kdl, vlm, args.drawer, p_handle, p_end, n_pull, args.pull,
                                q_ret, table_z, vel_scale=args.vel, save_path=RUNTIME / "drawer_inside.jpg",
                            )
            report["inspection"] = inspection
            if drop_pose_rec is not None:
                report["drop_pose"] = drop_pose_rec
            if inspection.get("is_open", True):
                save_drawer(args.drawer, {
                    "is_open": True,
                    "open_depth_m": round(float(args.pull), 4),
                    "p_handle_closed_m": np.round(p_handle, 4).tolist(),
                    "p_handle_open_m": np.round(p_end, 4).tolist(),
                    "pull_axis_xy": np.round(n_pull[:2], 4).tolist(),
                    "pull_yaw_deg": round(pull_yaw_deg, 2),
                    "pitch_deg": pitch_deg,
                    "handle_type": handle_type,
                    "close_pose": close_pose_rec,
                    "drop_pose": drop_pose_rec,
                    "inspection": inspection,
                }, source="drawer_pull.inspect_refreshed")
            else:
                print("      [WARN] Drawer still not confirmed open; skipping open-memory update.", flush=True)
        else:
            save_drawer(args.drawer, {
                "is_open": True,
                "open_depth_m": round(float(args.pull), 4),
                "p_handle_closed_m": np.round(p_handle, 4).tolist(),
                "p_handle_open_m": np.round(p_end, 4).tolist(),
                "pull_axis_xy": np.round(n_pull[:2], 4).tolist(),
                "pull_yaw_deg": round(pull_yaw_deg, 2),
                "pitch_deg": pitch_deg,
                "close_pose": close_pose_rec,
            }, source="drawer_pull.pull")

        if args.close:
            offset_fixed = R_fixed @ np.array([0.0, 0.0, tcp_z])
            def _pose_fixed(p_tcp):
                T = np.eye(4, dtype=float)
                T[:3, :3] = R_fixed
                T[:3, 3] = p_tcp - offset_fixed
                return T

            p_close_end = p_handle.copy()
            p_close_ret = p_handle + 0.075 * n_pull
            # When returning from overhead inspect, pick a wider standoff (up to +11 cm) before closing
            if q_ins_done is not None:
                for st_m in (0.110, 0.095, 0.080, 0.060):
                    q_st = kdl.ik(_pose_fixed(p_end + st_m * n_pull), q_ret)
                    if q_st is not None:
                        t_chk, _, _ = kdl.cartesian_line(q_st, _pose_fixed(p_end), linear_speed_mps=0.15)
                        if t_chk is not None:
                            q_ret = q_st
                            break
            if handle_type == "red_handle":
                print("[CLOSE] Red handle mode -> pre-opening -> pinching red handle -> pushing shut in parallel straight line...", flush=True)
                node.set_gripper(open_width_use, force_n=1.0)
                if q_ins_done is not None:
                    traj_to_push, _ = node.plan_rrt_live(node.q, q_ret, vel_scale=args.vel, acc_scale=args.vel, table_z=table_z, exclude_centers=[(p_end, 0.11)], attach_gripper=True, kdl=kdl)
                    err_back = node.execute_trajectory(traj_to_push, q_ret, keep_active=True)
                    print(f"      Returned in front of red handle (err {err_back:.2f} deg).", flush=True)
                traj_cin, _, _ = kdl.cartesian_line(q_ret, _pose_fixed(p_end), linear_speed_mps=0.15)
                if traj_cin is None:
                    raise RuntimeError(f"PyKDL red-handle close-insert failed to {np.round(p_end, 3)}")
                q_cin = np.array(traj_cin.joint_trajectory.points[-1].positions, dtype=float)
                traj_cpush, _, _ = kdl.cartesian_line(q_cin, _pose_fixed(p_close_end), linear_speed_mps=args.pull_speed)
                if traj_cpush is None:
                    raise RuntimeError(f"PyKDL red-handle close-push failed to {np.round(p_close_end, 3)}")
                q_close_end = np.array(traj_cpush.joint_trajectory.points[-1].positions, dtype=float)
                traj_cret, _, _ = kdl.cartesian_line(q_close_end, _pose_fixed(p_close_ret), linear_speed_mps=0.19)
                q_close_ret = np.array(traj_cret.joint_trajectory.points[-1].positions, dtype=float) if traj_cret is not None else q_close_end

                node.execute_trajectory(traj_cin, q_cin, keep_active=False)
                g_close_prep = node.close_gentle(0.0, force_n=capped_force)
                print(f"      Pinched red handle for closing -> {g_close_prep}", flush=True)
                err_cpush = node.execute_trajectory(traj_cpush, q_close_end, keep_active=False)
                print(f"      Pushed drawer closed via red handle (err {err_cpush:.2f} deg).", flush=True)
                node.release_gentle(delta_m=0.025, steps=6, step_dt=0.06, force_n=0.95)
                if traj_cret is not None:
                    err_cret = node.execute_trajectory(traj_cret, q_close_ret, keep_active=False)
                    print(f"      Retracted clear of closed drawer (err {err_cret:.2f} deg).", flush=True)
            else:
                print("[CLOSE] Closing gripper and pushing drawer back shut in parallel straight line...", flush=True)
                g_close_prep = node.set_gripper(0.0, force_n=capped_force)
                if q_ins_done is not None:
                    traj_to_push, _ = node.plan_rrt_live(node.q, q_ret, vel_scale=args.vel, acc_scale=args.vel, table_z=table_z, exclude_centers=[(p_end, 0.11)], attach_gripper=True, kdl=kdl)
                    err_back = node.execute_trajectory(traj_to_push, q_ret, keep_active=True)
                    print(f"      Returned in front of opened drawer (err {err_back:.2f} deg).", flush=True)
                traj_cpush, _, _ = kdl.cartesian_line(q_ret, _pose_fixed(p_close_end), linear_speed_mps=args.pull_speed)
                if traj_cpush is None:
                    raise RuntimeError(f"PyKDL close-push trajectory failed to {np.round(p_close_end, 3)}")
                q_close_end = np.array(traj_cpush.joint_trajectory.points[-1].positions, dtype=float)
                traj_cret, _, _ = kdl.cartesian_line(q_close_end, _pose_fixed(p_close_ret), linear_speed_mps=0.19)
                q_close_ret = np.array(traj_cret.joint_trajectory.points[-1].positions, dtype=float) if traj_cret is not None else q_close_end

                err_cpush = node.execute_trajectory(traj_cpush, q_close_end, keep_active=traj_cret is not None)
                print(f"      Pushed drawer closed (err {err_cpush:.2f} deg).", flush=True)
                if traj_cret is not None:
                    err_cret = node.execute_trajectory(traj_cret, q_close_ret, keep_active=False)
                    print(f"      Retracted clear of closed drawer (err {err_cret:.2f} deg).", flush=True)
            report["close_drawer"] = {
                "handle_type": handle_type,
                "gripper": g_close_prep,
                "err_push_deg": round(err_cpush, 2),
            }
            save_drawer(args.drawer, {"is_open": False, "open_depth_m": 0.0}, source="drawer_pull.close")

        err_return_scan = None
        if not args.no_return_scan:
            traj_rs, _ = node.plan_rrt_live(node.q, scan_q, vel_scale=args.vel, acc_scale=args.vel, table_z=table_z, kdl=kdl)
            err_return_scan = node.execute_trajectory(traj_rs, scan_q, keep_active=False)
            print(f"      Returned to front scan pose (err {err_return_scan:.2f} deg).", flush=True)

        report["execution"] = {
            "gripper_pre_open": g_open,
            "gripper_pinch": g_pinch,
            "gripper_release": g_rel,
            "err_approach_deg": round(err_app, 2),
            "err_insert_deg": round(err_in, 2),
            "err_pull_deg": round(err_pull, 2),
            "err_return_scan_deg": round(err_return_scan, 2) if err_return_scan is not None else None,
            "total_time_s": round(time.monotonic() - t_start, 2),
        }
        (RUNTIME / "plan.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        print(f"[DONE] Drawer pulled open in {time.monotonic()-t_start:.2f}s!", flush=True)
    finally:
        node.release_arm_controller()
        node.close_control_gate()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
