#!/usr/bin/env python3
"""Autonomous Multi-Object Desk Tidying ('把桌子上的多个物体摆放整齐') for PiPER-X.

Pipeline:
  1. Overhead RGB-D scan -> discover ALL movable tabletop objects (BPU YOLOE masks + 3D depth
     cluster fallback), deduplicating nested stickers/logos and excluding fixtures/drawers.
  2. Outlier-robust PCA on every object mask -> measure exact 3D center, height, rotated short/long
     dimensions, and current long-axis orientation yaw.
  3. Compute a neat, size-sorted, aligned layout (`line`, `grid`, or `work_zone`) with dynamic
     object-aware spacing so all objects line up parallel and evenly spaced.
  4. Resolve slot occupancy & deadlocks automatically (moves objects into free slots first; uses a
     temporary staging spot if two objects block each other's slots).
  5. Execute each pick -> rotate-to-align -> gentle vertical place using our full safety stack:
     jaw-axis push declutter, 12-corner tabletop clearance guard, PCA grasp opening width (<=95 mm),
     multi-angle/multi-planner RRT, 100 Hz 7-segment S-curves, and 50 Hz torque/current retract!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("ORT_LOG_SEVERITY_LEVEL", "3")

import cv2
import numpy as np
import rclpy

SCRIPT_DIR = Path(__file__).resolve().parent
DRAWER_DIR = SCRIPT_DIR.parent / "drawer_pull"
for _p in (str(SCRIPT_DIR), str(DRAWER_DIR), "/root/ddc-wt/console/src"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cloud_scene import (
    FINGER_EXT_M,
    build_planning_scene,
    depth_to_world_cloud,
    estimate_table_z,
    voxelize_obstacles,
)
from push_declutter import (
    detect_interfering_neighbor,
    draw_declutter_overlay,
    execute_push_declutter,
    plan_push_aside,
)
from rrt_grasp import (
    DEFAULT_GRIP_FORCE,
    DEFAULT_SCAN_DEG,
    FINGERTIP_Z,
    GRASP_PAD_Z,
    MAX_GRIP_FORCE,
    MIN_GRIP_FORCE,
    PerceptionCache,
    RRTGraspNode,
    TorqueOverloadError,
    _bbox_iou,
    _ee_table_clearance_ok,
    compute_grasp_opening_and_angle,
    filter_self_points,
    sample_robust_depth,
)
from work_zone import generate_zone_candidates, load_work_zone

RUNTIME = Path("/run/ddc-tidy-desk")


@dataclass
class DeskObject:
    obj_id: int
    label: str
    score: float
    bbox: tuple[int, int, int, int]
    mask: np.ndarray | None
    center_3d: np.ndarray       # [x, y, z_top] in world frame
    height_m: float
    short_m: float              # true PCA short side (m)
    long_m: float               # true PCA long side (m)
    long_yaw_world: float       # world XY angle (rad) of object's long axis in [-pi/2, pi/2]
    short_dir_world: np.ndarray # unit 2D vector in world XY along short (grasp opening) axis
    source: str                 # "vlm+yoloe" or "vlm+rgbd"
    best_view_q: np.ndarray | None = None
    best_view_name: str = "center"
    clipped: bool = False


def _wrap_half_pi(ang: float) -> float:
    while ang > 0.5 * math.pi:
        ang -= math.pi
    while ang < -0.5 * math.pi:
        ang += math.pi
    return ang


def _project_uv(p_w: np.ndarray, k_mat: np.ndarray, T_cb: np.ndarray) -> tuple[int, int] | None:
    pc = T_cb[:3, :3] @ p_w + T_cb[:3, 3]
    if pc[2] <= 0.03:
        return None
    u = int(round(float(k_mat[0, 0] * pc[0] / pc[2] + k_mat[0, 2])))
    v = int(round(float(k_mat[1, 1] * pc[1] / pc[2] + k_mat[1, 2])))
    return (u, v)


def _measure_object_pca_3d(
    mask_bool: np.ndarray,
    depth_mm: np.ndarray,
    k_mat: np.ndarray,
    T_bf: np.ndarray,
    T_bc: np.ndarray,
    table_z: float,
) -> tuple[np.ndarray, float, float, float, float, np.ndarray] | None:
    """Compute outlier-robust 3D PCA geometry of a segmented tabletop object."""
    ys, xs = np.nonzero(mask_bool)
    if len(xs) < 40:
        return None
    # Subsample if huge
    if len(xs) > 4000:
        step = max(1, len(xs) // 4000)
        xs, ys = xs[::step], ys[::step]

    ds = depth_mm[ys, xs]
    valid = (ds >= 100) & (ds <= 1150)
    if int(np.count_nonzero(valid)) < 25:
        return None

    fx, fy, cx, cy = float(k_mat[0, 0]), float(k_mat[1, 1]), float(k_mat[0, 2]), float(k_mat[1, 2])
    us = xs[valid].astype(np.float64)
    vs = ys[valid].astype(np.float64)
    zs = ds[valid].astype(np.float64) * 0.001
    pts_cam = np.stack([(us - cx) * zs / fx, (vs - cy) * zs / fy, zs], axis=1)
    pts_w = pts_cam @ T_bc[:3, :3].T + T_bc[:3, 3]
    pts_w = filter_self_points(pts_w, T_bf)
    if len(pts_w) < 20:
        return None

    # Keep genuine object points above tabletop; allow thin flat VLM-confirmed objects (breadboards, pens, phones >= 3mm)
    above = pts_w[(pts_w[:, 2] >= table_z + 0.004) & (pts_w[:, 2] <= table_z + 0.18)]
    if len(above) < 15:
        # Ultra-flat / glossy VLM object (e.g. white breadboard): fall back to all valid points inside its mask!
        above = pts_w[(pts_w[:, 2] >= table_z - 0.012) & (pts_w[:, 2] <= table_z + 0.18)]
    if len(above) < 15:
        return None

    z_top = max(float(table_z) + 0.006, float(np.percentile(above[:, 2], 90)))
    height_m = z_top - float(table_z)
    if height_m > 0.11:
        return None

    xy = above[:, :2]
    ctr_xy = np.median(xy, axis=0)
    centered = xy - ctr_xy
    cov = (centered.T @ centered) / max(1, len(xy))
    _, eigvecs = np.linalg.eigh(cov)
    v_short = eigvecs[:, 0]
    v_long = eigvecs[:, 1]

    short_m = float(np.percentile(centered @ v_short, 97) - np.percentile(centered @ v_short, 3))
    long_m = float(np.percentile(centered @ v_long, 97) - np.percentile(centered @ v_long, 3))
    if short_m < 0.010 or long_m < 0.012:
        return None

    long_yaw = _wrap_half_pi(math.atan2(float(v_long[1]), float(v_long[0])))
    short_dir = v_short / max(1e-9, float(np.linalg.norm(v_short)))
    center_3d = np.array([ctr_xy[0], ctr_xy[1], z_top], dtype=float)
    return center_3d, height_m, short_m, long_m, long_yaw, short_dir


TIDY_ACTIVE_VLM_PROMPT_NORM1000 = """You are an autonomous active-vision robot assistant organizing a black workbench.
The image is {w}x{h} pixels, captured from an overhead wrist camera at viewpoint "{cur_view}".
Already visited viewpoints: {visited_views}.
Available unvisited camera moves (in IMAGE directions): {avail_views}.
  - "left": pan camera toward the LEFT edge of this image
  - "right": pan camera toward the RIGHT edge of this image
  - "up": move camera toward the TOP edge of this image
  - "down": move camera toward the BOTTOM edge of this image
  - "done": stop exploring (all movable desktop objects in this area are already clearly visible)

Task 1 — List ALL movable small-to-medium desktop objects visible on the black workbench (max gripper opening 9.5 cm).
STRICTLY EXCLUDE:
- The plastic multi-drawer storage cabinet and its drawers/handles
- The robot arm and black gripper fingers at the bottom
- Any human hands, arms, clothes, cables/wires, chairs, or empty tabletop
Set "clipped": true if an object is cut off by an image edge.

Task 2 — Decide "next_view":
Look closely at the LEFT, RIGHT, TOP, and BOTTOM borders of the image!
If you see any partially cut-off/clipped movable object near an edge, OR an uninspected side of the desk where more desktop items likely sit, choose the best unvisited direction from {avail_views} to move the camera and inspect it! Otherwise choose "done".

Output strict JSON ONLY, no prose:
{{"objects": [{{"label": "<short Chinese name>", "bbox_2d": [x1, y1, x2, y2], "confidence": 0.9, "clipped": false}}], "next_view": "left|right|up|down|done", "reason": "<brief Chinese explanation>"}}"""


def build_explore_views(scan_q: np.ndarray) -> dict[str, np.ndarray]:
    """5 safe high-altitude overhead camera viewpoints covering the entire reachable desk."""
    base = np.asarray(scan_q, dtype=float)
    return {
        "center": base.copy(),
        "left":   base + np.radians([+24.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        "right":  base + np.radians([-24.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        "up":     base + np.radians([0.0, +12.0, -8.0, -4.0, 0.0, 0.0]),
        "down":   base + np.radians([0.0, -10.0, +4.0, +6.0, 0.0, 0.0]),
    }


def _rgbd_mask_in_bbox(
    bgr: np.ndarray,
    depth_mm: np.ndarray,
    k_mat: np.ndarray,
    T_bf: np.ndarray,
    T_bc: np.ndarray,
    table_z: float,
    bbox: tuple[int, int, int, int],
) -> np.ndarray:
    """Extract a crisp foreground object mask inside a VLM bbox using depth height + Lab color contrast."""
    H, W = bgr.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in bbox]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(W, x1), min(H, y1)
    mask = np.zeros((H, W), dtype=np.uint8)
    if x1 <= x0 + 4 or y1 <= y0 + 4:
        return mask

    yy, xx = np.mgrid[y0:y1, x0:x1]
    ds = depth_mm[yy, xx]
    valid = (ds >= 100) & (ds <= 1150)
    if int(np.count_nonzero(valid)) < 25:
        mask[y0:y1, x0:x1] = 1
        return mask

    fx, fy, cx, cy = float(k_mat[0, 0]), float(k_mat[1, 1]), float(k_mat[0, 2]), float(k_mat[1, 2])
    zs = np.where(valid, ds.astype(np.float64) * 0.001, 0.0)
    pts_c = np.stack([(xx - cx) * zs / fx, (yy - cy) * zs / fy, zs], axis=-1).reshape(-1, 3)
    pts_w = pts_c @ T_bc[:3, :3].T + T_bc[:3, 3]
    z_w = pts_w[:, 2].reshape(y1 - y0, x1 - x0)

    fg = valid & (z_w >= float(table_z) + 0.007) & (z_w <= float(table_z) + 0.14)
    # Also combine high color contrast against dark workbench for thin flat items (pens/rulers/cards)
    roi_lab = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2LAB).astype(np.float32)
    # Estimate dark tabletop color from lowest-Z pixels around ROI border
    tbl_sel = valid & (np.abs(z_w - float(table_z)) <= 0.007)
    if int(np.count_nonzero(tbl_sel)) >= 20:
        tbl_lab = np.median(roi_lab[tbl_sel], axis=0)
        de = np.linalg.norm(roi_lab - tbl_lab[None, None, :], axis=-1)
        fg = fg | (valid & (z_w >= float(table_z) + 0.003) & (de >= 22.0))

    fg_u8 = fg.astype(np.uint8) * 255
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    if int(np.count_nonzero(fg_u8)) >= 35:
        mask[y0:y1, x0:x1] = (fg_u8 > 0).astype(np.uint8)
    else:
        mask[y0:y1, x0:x1] = 1
    return mask


def detect_all_desk_objects(
    cache: PerceptionCache,
    bgr: np.ndarray,
    depth_mm: np.ndarray,
    k_mat: np.ndarray,
    T_bf: np.ndarray,
    T_bc: np.ndarray,
    table_z: float,
    x_bounds: tuple[float, float] = (0.14, 0.445),
    y_bounds: tuple[float, float] = (-0.33, 0.33),
    max_short_m: float = 0.090,
    max_long_m: float = 0.23,
    use_vlm_first: bool = True,
    cur_view: str = "center",
    visited_views: list[str] | None = None,
    avail_views: list[str] | None = None,
    view_q: np.ndarray | None = None,
) -> tuple[list[DeskObject], str, str]:
    """VLM-first multi-object discovery + BPU YOLOE pixel-mask enrichment (followed by fast YOLOE tracking).

    1. Calls VLM ONCE on the overhead desk image to accurately identify all movable desktop objects
       (rejects drawer cabinet, gripper, human hands, background clutter).
    2. Runs fast BPU YOLOE (~25 ms) to attach crisp pixel masks to each VLM object (falls back to
       RGB-D foreground segmentation inside the VLM bbox if YOLOE missed that item).
    3. Measures exact 3D PCA geometry (center, height, short/long side, yaw) for neat aligned planning.
    """
    H, W = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    cache._init_detectors()

    # Run BPU YOLOE once (~25 ms) so we can attach crisp masks to VLM boxes (or fallback if VLM unavailable)
    yoloe_dets = cache._yoloe.infer(rgb)

    vlm_items: list[dict] = []
    next_view = "done"
    vlm_reason = ""
    vis_list = visited_views or [cur_view]
    av_list = avail_views if avail_views is not None else ["left", "right", "up", "down"]
    if use_vlm_first and cache._vlm is not None:
        t_vlm = time.monotonic()
        prompt = TIDY_ACTIVE_VLM_PROMPT_NORM1000.format(
            w=W, h=H, cur_view=cur_view,
            visited_views=json.dumps(vis_list),
            avail_views=json.dumps(av_list + ["done"]),
        )
        try:
            raw = cache._vlm._ask(rgb, prompt)
            m_obj = re.search(r"\{[\s\S]*\}", raw)
            parsed_objs = []
            if m_obj:
                data = json.loads(m_obj.group(0))
                if isinstance(data, dict):
                    parsed_objs = data.get("objects") or []
                    nv = str(data.get("next_view", "done")).strip().lower()
                    if nv in av_list:
                        next_view = nv
                    vlm_reason = str(data.get("reason", "")).strip()
            else:
                m_arr = re.search(r"\[[\s\S]*\]", raw)
                if m_arr:
                    parsed_objs = json.loads(m_arr.group(0))

            if isinstance(parsed_objs, list):
                for it in parsed_objs:
                    if not isinstance(it, dict) or not it.get("bbox_2d") or len(it["bbox_2d"]) != 4:
                        continue
                    x0, y0, x1, y1 = [float(v) for v in it["bbox_2d"]]
                    if os.environ.get("DDC_VLM_COORDS", "norm1000") == "norm1000":
                        x0, x1 = x0 * W / 1000.0, x1 * W / 1000.0
                        y0, y1 = y0 * H / 1000.0, y1 * H / 1000.0
                    x0i, y0i = max(0, int(round(x0))), max(0, int(round(y0)))
                    x1i, y1i = min(W, int(round(x1))), min(H, int(round(y1)))
                    if x1i <= x0i + 8 or y1i <= y0i + 8:
                        continue
                    edge_clipped = bool(it.get("clipped", False)) or (x0i <= 6 or y0i <= 6 or x1i >= W - 6 or y1i >= H - 6)
                    vlm_items.append(
                        {
                            "label": str(it.get("label", "物体")).strip() or "物体",
                            "bbox": (x0i, y0i, x1i, y1i),
                            "score": float(it.get("confidence", 0.85)),
                            "clipped": edge_clipped,
                        }
                    )
            print(
                f"      VLM active scan [{cur_view}] ({1000*(time.monotonic()-t_vlm):.0f} ms): "
                f"{len(vlm_items)} obj(s) | next_view='{next_view}' ({vlm_reason})",
                flush=True,
            )
        except Exception as e_vlm:
            print(f"      [Warn] VLM desk discovery failed ({e_vlm}) -> falling back to BPU YOLOE.", flush=True)

    # Enrich each VLM detection with matching BPU YOLOE mask (or RGB-D foreground mask inside VLM bbox)
    prelim: list[dict] = []
    if vlm_items:
        for vi in vlm_items:
            v_bbox = vi["bbox"]
            v_area = max(1, (v_bbox[2] - v_bbox[0]) * (v_bbox[3] - v_bbox[1]))
            if v_area > 0.45 * W * H:
                continue

            # Find best matching BPU YOLOE mask (reject tiny sub-part stickers < 25% of VLM box area!)
            best_yd = None
            best_iou = 0.28
            for yd in yoloe_dets:
                if yd.mask is None:
                    continue
                y_area = max(1, (yd.bbox[2] - yd.bbox[0]) * (yd.bbox[3] - yd.bbox[1]))
                if y_area < 0.25 * v_area or y_area > 2.5 * v_area:
                    continue
                iou = _bbox_iou(v_bbox, yd.bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_yd = yd

            if best_yd is not None:
                m_raw = best_yd.mask
                m_bool = (cv2.resize(m_raw.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0) if m_raw.shape[:2] != (H, W) else (m_raw > 0)
                src = f"vlm+yoloe(iou={best_iou:.2f})"
            else:
                m_bool = _rgbd_mask_in_bbox(bgr, depth_mm, k_mat, T_bf, T_bc, table_z, v_bbox) > 0
                src = "vlm+rgbd"

            meas = _measure_object_pca_3d(m_bool, depth_mm, k_mat, T_bf, T_bc, table_z)
            if meas is None:
                continue
            c3d, hm, sm, lm, lyaw, sdir = meas
            if not (x_bounds[0] <= c3d[0] <= x_bounds[1] and y_bounds[0] <= c3d[1] <= y_bounds[1]):
                print(f"        [Skip out-of-workspace] '{vi['label']}' xy={np.round(c3d[:2], 3)}", flush=True)
                continue
            if sm > max_short_m or lm > max_long_m:
                print(f"        [Skip too-large] '{vi['label']}' size={sm*100:.1f}x{lm*100:.1f}cm", flush=True)
                continue
            prelim.append(
                {
                    "label": vi["label"],
                    "score": vi["score"],
                    "bbox": v_bbox,
                    "area": v_area,
                    "mask": m_bool.astype(np.uint8),
                    "center_3d": c3d,
                    "height_m": hm,
                    "short_m": sm,
                    "long_m": lm,
                    "long_yaw": lyaw,
                    "short_dir": sdir,
                    "source": src,
                    "clipped": bool(vi.get("clipped", False)),
                }
            )
    else:
        # Pure-YOLOE fallback ONLY if VLM is unavailable/unconfigured
        for d in yoloe_dets:
            x0, y0, x1, y1 = [int(round(v)) for v in d.bbox]
            area = max(1, (x1 - x0) * (y1 - y0))
            if area > 0.45 * W * H or area < 200:
                continue
            m_bool = (cv2.resize(d.mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0) if (d.mask is not None and d.mask.shape[:2] != (H, W)) else ((d.mask > 0) if d.mask is not None else np.zeros((H, W), dtype=bool))
            if not np.any(m_bool):
                m_bool[max(0, y0):min(H, y1), max(0, x0):min(W, x1)] = True
            meas = _measure_object_pca_3d(m_bool, depth_mm, k_mat, T_bf, T_bc, table_z)
            if meas is None:
                continue
            c3d, hm, sm, lm, lyaw, sdir = meas
            if not (x_bounds[0] <= c3d[0] <= x_bounds[1] and y_bounds[0] <= c3d[1] <= y_bounds[1]):
                continue
            if sm > max_short_m or lm > max_long_m:
                continue
            prelim.append(
                {
                    "label": str(d.label),
                    "score": float(d.score),
                    "bbox": (x0, y0, x1, y1),
                    "area": area,
                    "mask": m_bool.astype(np.uint8),
                    "center_3d": c3d,
                    "height_m": hm,
                    "short_m": sm,
                    "long_m": lm,
                    "long_yaw": lyaw,
                    "short_dir": sdir,
                    "source": "yoloe_fallback",
                    "clipped": (x0 <= 6 or y0 <= 6 or x1 >= W - 6 or y1 >= H - 6),
                }
            )

    # Deduplicate overlapping boxes & nested sub-parts
    prelim.sort(key=lambda x: (-x["score"], -x["area"]))
    kept: list[dict] = []
    for cand in prelim:
        x0, y0, x1, y1 = cand["bbox"]
        skip = False
        for ex in kept:
            bx0, by0, bx1, by1 = ex["bbox"]
            inter = max(0, min(x1, bx1) - max(x0, bx0)) * max(0, min(y1, by1) - max(y0, by0))
            containment = inter / float(max(1, cand["area"]))
            iou = _bbox_iou(cand["bbox"], ex["bbox"])
            dist_3d = float(np.linalg.norm(cand["center_3d"][:2] - ex["center_3d"][:2]))
            if containment >= 0.65 or iou >= 0.40 or dist_3d < 0.028:
                skip = True
                break
        if not skip:
            kept.append(cand)

    # Sort neatly by size (longest first -> visually cleanest sorted arrangement!)
    kept.sort(key=lambda x: (-x["long_m"], -x["short_m"]))
    objs: list[DeskObject] = []
    for i, item in enumerate(kept, 1):
        objs.append(
            DeskObject(
                obj_id=i,
                label=item["label"],
                score=item["score"],
                bbox=item["bbox"],
                mask=item["mask"],
                center_3d=item["center_3d"],
                height_m=item["height_m"],
                short_m=item["short_m"],
                long_m=item["long_m"],
                long_yaw_world=item["long_yaw"],
                short_dir_world=item["short_dir"],
                source=item["source"],
                best_view_q=view_q.copy() if view_q is not None else None,
                best_view_name=cur_view,
                clipped=bool(item.get("clipped", False)),
            )
        )
    return objs, next_view, vlm_reason


def merge_multi_view_objects(all_objs: list[DeskObject], new_objs: list[DeskObject], match_dist_m: float = 0.048) -> list[DeskObject]:
    """Fuse 3D objects across multiple explored camera viewpoints in world frame.
    Upgrades clipped edge detections when seen cleanly unclipped from a better viewpoint!"""
    merged = list(all_objs)
    for cand in new_objs:
        matched_idx = None
        best_d = match_dist_m
        for idx, ex in enumerate(merged):
            d = float(np.linalg.norm(cand.center_3d[:2] - ex.center_3d[:2]))
            if d < best_d:
                best_d = d
                matched_idx = idx
        if matched_idx is None:
            merged.append(cand)
        else:
            ex = merged[matched_idx]
            # Prefer unclipped observation, or higher score / YOLOE-masked observation
            cand_better = (ex.clipped and not cand.clipped) or (
                (ex.clipped == cand.clipped) and ("yoloe" in cand.source and "yoloe" not in ex.source)
            ) or ((ex.clipped == cand.clipped) and cand.score > ex.score + 0.05)
            if cand_better:
                merged[matched_idx] = cand
    # Re-sort by size & reassign clean 1..N IDs
    merged.sort(key=lambda o: (-o.long_m, -o.short_m))
    for i, o in enumerate(merged, 1):
        o.obj_id = i
    return merged


def compute_tidy_slots(
    objs: list[DeskObject],
    layout: str = "line",
    align_axis: str = "x",
    gap_m: float = 0.032,
    row_x: float = 0.255,
    center_y: float = 0.0,
) -> list[dict]:
    """Assign each object a neat target (x, y) slot and unified target long-axis angle.

    Layouts:
      - `line`: single neat straight row parallel to desk front edge (auto-splits into 2 rows if > 4 items or wide)
      - `grid`: 2-row tidy matrix (front & back rows at x=0.225 and x=0.315)
      - `work_zone`: neatly spaced inside the saved 7 cm '工作区' circle
    """
    n = len(objs)
    if n == 0:
        return []

    # Target long-axis angle in world XY:
    #   align_axis == "x" -> long axes point forward/back (+X), objects lined side-by-side along Y (super neat!)
    #   align_axis == "y" -> long axes point left/right (+Y), objects stacked along X/Y
    target_long_yaw = 0.0 if align_axis == "x" else (0.5 * math.pi)
    # Grasp opening direction at placement (perpendicular to target_long_yaw):
    target_open_xy = np.array([0.0, 1.0], dtype=float) if align_axis == "x" else np.array([1.0, 0.0], dtype=float)

    if layout == "work_zone":
        wz = load_work_zone()
        cands = generate_zone_candidates(np.array(wz["center_xy_m"], dtype=float), radius_m=float(wz.get("radius_m", 0.07)))
        # ddc 12-07: keep only spots >= 5.8 cm apart (the scheduler's clear radius); the 7 cm zone holds ~3 objects,
        # extra objects are left where they are instead of looping on a slot that can never be free.
        picked = []
        for c in (cands[1:] + cands[:1]) if len(objs) > 1 else cands:  # ring spots first: 3 fit, the centre allows only 1
            if all(float(np.linalg.norm(c - q)) >= 0.058 for q in picked):
                picked.append(c)
        if len(objs) > len(picked):
            print(f"      [work_zone] only {len(picked)} spots fit in the zone; tidying the first {len(picked)} of {len(objs)} objects.", flush=True)
        slots = []
        for idx, obj in enumerate(objs[: len(picked)]):
            xy = picked[idx]
            slots.append(
                {
                    "obj": obj,
                    "slot_xy": xy,
                    "target_long_yaw": target_long_yaw,
                    "target_open_xy": target_open_xy,
                }
            )
        return slots

    # Width of each object along the row axis (Y) when aligned to target_long_yaw
    widths_y = [float(o.short_m if align_axis == "x" else o.long_m) for o in objs]
    total_span_y = sum(widths_y) + gap_m * max(0, n - 1)
    use_two_rows = (layout == "grid") or (total_span_y > 0.36) or (n > 4)

    rows: list[tuple[float, list[int]]]
    if not use_two_rows:
        rows = [(row_x, list(range(n)))]
    else:
        n_front = (n + 1) // 2
        rows = [
            (max(0.20, row_x - 0.045), list(range(0, n_front))),
            (min(0.35, row_x + 0.055), list(range(n_front, n))),
        ]

    slots: list[dict] = []
    for x_r, idxs in rows:
        if not idxs:
            continue
        ws = [max(0.038, widths_y[i]) for i in idxs]
        row_span = sum(ws) + gap_m * max(0, len(idxs) - 1)
        # Place from left (+Y) to right (-Y), centered on center_y
        y_cur = center_y + 0.5 * row_span
        for k, i in enumerate(idxs):
            y_slot = y_cur - 0.5 * ws[k]
            y_cur -= ws[k] + gap_m
            slots.append(
                {
                    "obj": objs[i],
                    "slot_xy": np.array([x_r, float(np.clip(y_slot, -0.21, 0.21))], dtype=float),
                    "target_long_yaw": target_long_yaw,
                    "target_open_xy": target_open_xy,
                }
            )
    return slots


def schedule_collision_free_moves(slots: list[dict], clear_radius_m: float = 0.058) -> list[dict]:
    """Order pick-and-place moves so we always place into currently-EMPTY slots first.
    If a cyclic deadlock exists (A sits on B's slot and B sits on A's slot), inserts a clean
    temporary staging move to break the cycle!"""
    cur_pos: dict[int, np.ndarray] = {s["obj"].obj_id: s["obj"].center_3d[:2].copy() for s in slots}
    pending: list[dict] = []
    for s in slots:
        o = s["obj"]
        dist = float(np.linalg.norm(o.center_3d[:2] - s["slot_xy"]))
        ang_err = abs(_wrap_half_pi(o.long_yaw_world - s["target_long_yaw"]))
        # Skip objects that are already sitting neatly at their slot & aligned within 14 deg!
        if dist <= 0.022 and (ang_err <= math.radians(14.0) or (o.long_m / max(0.01, o.short_m)) < 1.25):
            print(f"      [Skip] #{o.obj_id} '{o.label}' already tidy (d={dist*100:.1f}cm, dAng={math.degrees(ang_err):.0f}deg).", flush=True)
            continue
        pending.append(s)

    moves: list[dict] = []

    def _slot_is_free(target_xy: np.ndarray, ignore_id: int) -> bool:
        for oid, pxy in cur_pos.items():
            if oid == ignore_id:
                continue
            if float(np.linalg.norm(pxy - target_xy)) < clear_radius_m:
                return False
        return True

    def _find_temp_spot(ignore_id: int) -> np.ndarray:
        occupied = [p for oid, p in cur_pos.items() if oid != ignore_id] + [s["slot_xy"] for s in slots]
        best_p, best_clr = np.array([0.21, 0.19], dtype=float), -1.0
        for tx in (0.19, 0.25, 0.31, 0.36):
            for ty in (0.20, -0.20, 0.13, -0.13, 0.0):
                cand = np.array([tx, ty], dtype=float)
                clr = min((float(np.linalg.norm(cand - op)) for op in occupied), default=1.0)
                if clr > best_clr:
                    best_clr, best_p = clr, cand
        return best_p

    staged: set[int] = set()
    safety_guard = len(pending) * 3 + 4
    while pending and safety_guard > 0:
        safety_guard -= 1
        chosen_idx = None
        for idx, s in enumerate(pending):
            if _slot_is_free(s["slot_xy"], s["obj"].obj_id):
                chosen_idx = idx
                break
        if chosen_idx is not None:
            s = pending.pop(chosen_idx)
            oid = s["obj"].obj_id
            moves.append(
                {
                    "obj": s["obj"],
                    "from_xy": cur_pos[oid].copy(),
                    "to_xy": s["slot_xy"].copy(),
                    "target_open_xy": s["target_open_xy"].copy(),
                    "target_long_yaw": s["target_long_yaw"],
                    "is_staging": False,
                }
            )
            cur_pos[oid] = s["slot_xy"].copy()
        else:
            # Break cycle: stage the first pending object onto a clear temporary spot!
            s = pending[0]
            oid = s["obj"].obj_id
            # ddc 12-07: staging helps only once, and only if another pending object blocks this slot; otherwise skip it.
            pend_ids = {q["obj"].obj_id for q in pending}
            blockers = [b for b, pxy in cur_pos.items() if b != oid and float(np.linalg.norm(pxy - s["slot_xy"])) < clear_radius_m]
            if oid in staged or not any(b in pend_ids for b in blockers):
                print(f"      [Skip] #{oid} '{s['obj'].label}': slot stays blocked by {blockers}, leaving it.", flush=True)
                pending.pop(0)
                continue
            staged.add(oid)
            p_temp = _find_temp_spot(oid)
            moves.append(
                {
                    "obj": s["obj"],
                    "from_xy": cur_pos[oid].copy(),
                    "to_xy": p_temp.copy(),
                    "target_open_xy": s["target_open_xy"].copy(),
                    "target_long_yaw": s["target_long_yaw"],
                    "is_staging": True,
                }
            )
            cur_pos[oid] = p_temp.copy()
    return moves


def draw_tidy_plan_overlay(
    bgr: np.ndarray,
    k_mat: np.ndarray,
    T_bc: np.ndarray,
    table_z: float,
    objs: list[DeskObject],
    moves: list[dict],
    save_path: Path,
):
    """Draw detected objects (green), their PCA axes, numbered tidy slots (cyan), and move arrows."""
    vis = bgr.copy()
    T_cb = np.linalg.inv(T_bc)

    for o in objs:
        x0, y0, x1, y1 = o.bbox
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 220, 0), 2)
        lbl_ascii = o.label if o.label.isascii() else f"item{o.obj_id}"
        txt = f"#{o.obj_id} {lbl_ascii} ({o.short_m*100:.1f}x{o.long_m*100:.1f}cm)"
        cv2.putText(vis, txt, (x0, max(18, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 0), 2)

    for step_i, mv in enumerate(moves, 1):
        p0 = np.array([mv["from_xy"][0], mv["from_xy"][1], table_z + 0.02])
        p1 = np.array([mv["to_xy"][0], mv["to_xy"][1], table_z + 0.02])
        uv0 = _project_uv(p0, k_mat, T_cb)
        uv1 = _project_uv(p1, k_mat, T_cb)
        col = (0, 165, 255) if mv["is_staging"] else (255, 255, 0)
        if uv0 is not None and uv1 is not None:
            cv2.arrowedLine(vis, uv0, uv1, col, 2, tipLength=0.22)
            cv2.circle(vis, uv1, 8, col, 2)
            tag = f"T{step_i}" if mv["is_staging"] else f"S{mv['obj'].obj_id}"
            cv2.putText(vis, tag, (uv1[0] + 8, uv1[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)

    cv2.putText(
        vis,
        f"Tidy Desk Plan: {len(objs)} objects detected, {len(moves)} move(s)",
        (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2,
    )
    cv2.imwrite(str(save_path), vis)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["plan", "tidy"], help="'plan' detects & previews tidy layout; 'tidy' executes full desk organizing")
    ap.add_argument("--layout", choices=["line", "grid", "work_zone"], default="line", help="Target tidy arrangement layout")
    ap.add_argument("--align", choices=["x", "y"], default="x", help="Unified long-axis alignment direction ('x' front-back, 'y' left-right)")
    ap.add_argument("--gap", type=float, default=0.034, help="Gap between adjacent tidied objects (m)")
    ap.add_argument("--row-x", type=float, default=0.255, help="Center X coordinate of tidied row (m)")
    ap.add_argument("--max-items", type=int, default=8, help="Maximum number of objects to tidy")
    ap.add_argument("--max-views", type=int, default=4, help="Max camera viewpoints VLM can autonomously explore (1..5)")
    ap.add_argument("--plan-allow-move", action="store_true", help="Allow VLM active camera panning even during plan dry-run")
    ap.add_argument("--vel", type=float, default=0.38, help="RRTConnect velocity scaling")
    ap.add_argument("--voxel", type=float, default=0.03, help="Obstacle voxel size (m)")
    ap.add_argument("--grip-force", type=float, default=DEFAULT_GRIP_FORCE, help="Gripper force cap (0.5..1.2 N)")
    ap.add_argument("--z-offset", type=float, default=0.0, help="Grasp Z fine offset (m)")
    ap.add_argument("--pre-height", type=float, default=0.09, help="Pre-grasp height (m)")
    ap.add_argument("--lift-height", type=float, default=0.11, help="Transit lift height (m)")
    ap.add_argument("--push-dist", type=float, default=0.045, help="Push-aside distance for jaw-axis clutter (m)")
    ap.add_argument("--no-push-declutter", action="store_true", help="Disable pre-grasp jaw-axis push declutter")
    ap.add_argument("--skip-scan", action="store_true", help="Use current camera pose without moving to scan pose")
    ap.add_argument("--no-return-scan", action="store_true", help="Do not return to scan pose after finishing")
    ap.add_argument("--scan-deg", default=",".join(str(x) for x in DEFAULT_SCAN_DEG), help="Overhead scan joints (deg)")
    args = ap.parse_args()

    t_start = time.monotonic()
    RUNTIME.mkdir(parents=True, exist_ok=True)
    scan_q = np.radians([float(x) for x in args.scan_deg.split(",")])
    capped_force = float(np.clip(args.grip_force, MIN_GRIP_FORCE, MAX_GRIP_FORCE))

    rclpy.init()
    node = RRTGraspNode()
    cache = PerceptionCache()
    try:
        node.wait_sensors(need_camera=True, timeout=6.0)
        if args.action == "tidy":
            node.open_control_gate()

        if not args.skip_scan:
            if float(np.max(np.abs(np.degrees(node.q - scan_q)))) > 4.0:
                if args.action == "tidy":
                    print("[1/4] Moving to overhead tabletop scan pose...", flush=True)
                    traj_s, _ = node.plan_rrt_live(node.q, scan_q, vel_scale=args.vel, acc_scale=args.vel, voxel_size=args.voxel)
                    node.execute_trajectory(traj_s, scan_q, keep_active=False)
                else:
                    print("[1/4] (plan mode) Scanning from current pose without moving arm...", flush=True)

        print("[2/4] VLM-autonomous active camera exploration & multi-object discovery...", flush=True)
        explore_views = build_explore_views(scan_q)
        visited_views: list[str] = []
        explore_log: list[dict] = []
        cur_view_name = "center"
        max_views = max(1, min(5, int(args.max_views)))
        can_move_cam = (args.action == "tidy") or bool(args.plan_allow_move)
        if args.action == "plan" and args.plan_allow_move:
            node.open_control_gate()

        objs: list[DeskObject] = []
        pts_merged_list: list[np.ndarray] = []
        table_z = 0.0
        bgr_first = None
        k_first = None
        T_bc_first = None

        for v_step in range(max_views):
            visited_views.append(cur_view_name)
            avail_views = [k for k in ("left", "right", "up", "down") if k not in visited_views]

            bgr_v, depth_v, k_v, q_v = node.capture_fresh_rgbd(settle_s=0.16)
            T_bf_v = node.kdl.fk(q_v)
            T_bc_v = T_bf_v @ node.T_fw
            pts_v = filter_self_points(depth_to_world_cloud(depth_v, k_v, T_bc_v, stride=4), T_bf_v)
            if v_step == 0:
                table_z = estimate_table_z(pts_v, default_z=0.0)
                bgr_first, k_first, T_bc_first = bgr_v, k_v, T_bc_v
            if len(pts_v):
                pts_merged_list.append(pts_v)
            pts_world = np.vstack(pts_merged_list) if pts_merged_list else pts_v
            voxels_full = voxelize_obstacles(pts_world, table_z, voxel_size=args.voxel)
            node.set_scene(build_planning_scene(table_z, voxels_full, args.voxel, attach_gripper=True))

            cv2.imwrite(str(RUNTIME / f"view_{v_step+1}_{cur_view_name}.jpg"), bgr_v)
            objs_v, next_view, vlm_reason = detect_all_desk_objects(
                cache, bgr_v, depth_v, k_v, T_bf_v, T_bc_v, table_z,
                cur_view=cur_view_name, visited_views=visited_views, avail_views=avail_views, view_q=q_v,
            )
            objs = merge_multi_view_objects(objs, objs_v)
            explore_log.append(
                {
                    "step": v_step + 1,
                    "view": cur_view_name,
                    "found_in_view": len(objs_v),
                    "total_unique": len(objs),
                    "next_view": next_view,
                    "reason": vlm_reason,
                }
            )

            if next_view == "done" or next_view not in explore_views or next_view in visited_views or (v_step + 1) >= max_views:
                break
            if not can_move_cam:
                print(
                    f"      [Active Vision] VLM wants to pan camera '{next_view}' ({vlm_reason}), "
                    f"skipped in dry-run plan mode (add --plan-allow-move or run 'tidy' to pan).",
                    flush=True,
                )
                break

            q_next_view = explore_views[next_view]
            print(f"      [Active Vision] VLM panning wrist camera -> '{next_view}' ({vlm_reason})...", flush=True)
            traj_pan, dur_pan = node.plan_rrt_live(
                node.q, q_next_view, vel_scale=args.vel, acc_scale=args.vel, table_z=table_z, voxel_size=args.voxel
            )
            node.execute_trajectory(traj_pan, q_next_view, keep_active=False)
            cur_view_name = next_view

        bgr, k_mat, T_bc_scan = bgr_first, k_first, T_bc_first
        if len(objs) > args.max_items:
            objs = objs[: args.max_items]
        print(
            f"      Active exploration finished ({len(visited_views)} view(s): {visited_views}) -> "
            f"{len(objs)} unique movable object(s) (table_z={table_z:.3f} m):",
            flush=True,
        )
        for o in objs:
            print(
                f"        #{o.obj_id} '{o.label}' ({o.source}, view={o.best_view_name}, clipped={o.clipped}): "
                f"xy={np.round(o.center_3d[:2], 3)} size={o.short_m*100:.1f}x{o.long_m*100:.1f}cm "
                f"h={o.height_m*100:.1f}cm yaw={math.degrees(o.long_yaw_world):+.0f}deg",
                flush=True,
            )

        if not objs:
            print("[DONE] Desk is already clear (0 movable objects detected).", flush=True)
            return

        print(f"[3/4] Planning tidy '{args.layout}' arrangement (align={args.align}, gap={args.gap*100:.1f}cm)...", flush=True)
        slots = compute_tidy_slots(objs, layout=args.layout, align_axis=args.align, gap_m=args.gap, row_x=args.row_x)
        moves = schedule_collision_free_moves(slots)
        draw_tidy_plan_overlay(bgr, k_mat, T_bc_scan, table_z, objs, moves, RUNTIME / "tidy_plan.jpg")
        for idx, mv in enumerate(moves, 1):
            tag = "STAGING" if mv["is_staging"] else "TIDY"
            print(
                f"      Move {idx}/{len(moves)} [{tag}] #{mv['obj'].obj_id} '{mv['obj'].label}': "
                f"{np.round(mv['from_xy'], 3)} -> {np.round(mv['to_xy'], 3)}",
                flush=True,
            )

        report = {
            "action": args.action,
            "layout": args.layout,
            "align": args.align,
            "table_z_m": round(table_z, 4),
            "active_exploration": explore_log,
            "objects_detected": [
                {
                    "id": o.obj_id,
                    "label": o.label,
                    "source": o.source,
                    "center_3d_m": np.round(o.center_3d, 4).tolist(),
                    "size_cm": [round(o.short_m * 100.0, 1), round(o.long_m * 100.0, 1)],
                    "height_cm": round(o.height_m * 100.0, 1),
                    "yaw_deg": round(math.degrees(o.long_yaw_world), 1),
                }
                for o in objs
            ],
            "planned_moves": [
                {
                    "obj_id": m["obj"].obj_id,
                    "label": m["obj"].label,
                    "from_xy_m": np.round(m["from_xy"], 4).tolist(),
                    "to_xy_m": np.round(m["to_xy"], 4).tolist(),
                    "is_staging": m["is_staging"],
                }
                for m in moves
            ],
            "plan_image": str(RUNTIME / "tidy_plan.jpg"),
            "results": [],
        }

        if args.action == "plan" or not moves:
            (RUNTIME / "tidy_result.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
            print(f"[DONE] Plan preview saved to {RUNTIME / 'tidy_plan.jpg'} ({time.monotonic()-t_start:.2f}s).", flush=True)
            return

        # [4/4] Execute each tidy move with fresh re-localization + torque-protected execution!
        print(f"[4/4] Executing {len(moves)} tidy move(s)...", flush=True)
        for m_idx, mv in enumerate(moves, 1):
            obj: DeskObject = mv["obj"]
            print(f"\n--- Tidy Move {m_idx}/{len(moves)}: #{obj.obj_id} '{obj.label}' -> {np.round(mv['to_xy'], 3)} ---", flush=True)
            try:
                # Move to the exact viewpoint that saw this object best (center / left / right / up / down) for 25ms YOLOE tracking!
                q_view_obj = obj.best_view_q if obj.best_view_q is not None else scan_q
                if float(np.max(np.abs(np.degrees(node.q - q_view_obj)))) > 4.0:
                    traj_bs, _ = node.plan_rrt_live(node.q, q_view_obj, vel_scale=args.vel, acc_scale=args.vel, table_z=table_z, voxel_size=args.voxel)
                    node.execute_trajectory(traj_bs, q_view_obj, keep_active=False)
                bgr_cur, depth_cur, k_mat, q_cur = node.capture_fresh_rgbd(settle_s=0.14)
                rgb_cur = cv2.cvtColor(bgr_cur, cv2.COLOR_BGR2RGB)
                T_bf_cur = node.kdl.fk(q_cur)
                T_bc_cur = T_bf_cur @ node.T_fw
                pts_cur = filter_self_points(depth_to_world_cloud(depth_cur, k_mat, T_bc_cur, stride=4), T_bf_cur)
                vox_cur = voxelize_obstacles(pts_cur, table_z, voxel_size=args.voxel)
                node.set_scene(build_planning_scene(table_z, vox_cur, args.voxel, attach_gripper=True))

                # Re-localize the object near mv["from_xy"] (fast BPU projection!)
                p_est = np.array([mv["from_xy"][0], mv["from_xy"][1], table_z + 0.5 * obj.height_m], dtype=float)
                p_in_c = np.linalg.inv(T_bc_cur) @ np.append(p_est, 1.0)
                proj_uv = (
                    (float(k_mat[0, 0] * p_in_c[0] / p_in_c[2] + k_mat[0, 2]),
                     float(k_mat[1, 1] * p_in_c[1] / p_in_c[2] + k_mat[1, 2]))
                    if p_in_c[2] > 0.05 else None
                )
                exp_s_px = float(obj.short_m * k_mat[0, 0] / max(0.08, p_in_c[2])) if p_in_c[2] > 0.05 else None
                exp_a_px = float(obj.short_m * obj.long_m * k_mat[0, 0] * k_mat[1, 1] / max(0.01, p_in_c[2] ** 2)) if p_in_c[2] > 0.05 else None
                det_now, how_now = cache.detect_closeup_fast(
                    rgb_cur, obj.label if obj.label != "object" else "", proj_uv,
                    expected_short_px=exp_s_px, expected_area_px=exp_a_px,
                )
                print(
                    f"      [Track] #{obj.obj_id} '{obj.label}' re-localized via {how_now}: "
                    f"bbox={det_now.bbox if det_now else None}",
                    flush=True,
                )

                # Run Grasp-Anything + PCA short-axis width/angle refinement
                g2d = cache.ga.predict(rgb_cur, target_bbox=det_now.bbox if det_now else obj.bbox, target_mask=det_now.mask if det_now else obj.mask)
                depth_m = sample_robust_depth(
                    depth_cur, g2d.u, g2d.v,
                    mask=det_now.mask if det_now else obj.mask,
                    k_mat=k_mat, T_bc=T_bc_cur, table_z=table_z,
                    bbox=det_now.bbox if det_now else obj.bbox,
                )
                fx, fy, cx, cy = float(k_mat[0, 0]), float(k_mat[1, 1]), float(k_mat[0, 2]), float(k_mat[1, 2])
                p_grasp = T_bc_cur[:3, :3] @ np.array([(g2d.u - cx) * depth_m / fx, (g2d.v - cy) * depth_m / fy, depth_m]) + T_bc_cur[:3, 3]
                z_surf = float(p_grasp[2])
                obj_h = max(0.0, z_surf - table_z)
                z_auto = (table_z + 0.018) if obj_h < 0.035 else max(z_surf - min(0.014, obj_h * 0.40), table_z + 0.020)
                p_grasp[2] = max(z_auto + args.z_offset, table_z + 0.014)

                ang_use, _, open_w, _ = compute_grasp_opening_and_angle(g2d, det_now, depth_m, fx)
                v_open_world = T_bc_cur[:3, :3] @ np.array([math.cos(ang_use), -math.sin(ang_use), 0.0], dtype=float)

                # Optional jaw-axis declutter push if another messy item blocks the fingers!
                if not args.no_push_declutter:
                    nb = detect_interfering_neighbor(
                        depth_cur, k_mat, T_bf_cur, node.T_fw, table_z,
                        det_now.bbox if det_now else obj.bbox,
                        det_now.mask if det_now else obj.mask,
                        p_grasp, v_open_world[:2], open_w, bgr=bgr_cur,
                    )
                    if nb is not None:
                        p_push = plan_push_aside(node, node.kdl, nb, p_grasp, table_z, q_cur, push_dist_m=args.push_dist)
                        draw_declutter_overlay(bgr_cur, k_mat, T_bc_cur, det_now.bbox if det_now else obj.bbox, nb, p_push, RUNTIME / f"declutter_{m_idx}.jpg")
                        if p_push is not None:
                            print(f"      [Declutter] Nudging jaw-axis neighbor {p_push['stroke_m']*100:.1f} cm aside...", flush=True)
                            execute_push_declutter(node, node.kdl, p_push, q_cur, table_z, vel_scale=args.vel, voxel_size=args.voxel)

                # Plan pick (multi-angle + 12-corner tabletop guard + multi-planner RRT)
                pair, traj_pre, _ = node.plan_grasp_approach_with_retry(
                    q_cur, p_grasp, v_open_world[:2], args.pre_height, table_z=table_z,
                    vel_scale=args.vel, acc_scale=args.vel, pts_world=pts_cur, voxel_size=args.voxel,
                )
                q_pre, q_grasp = pair["q_pre"], pair["q_grasp"]
                traj_grasp = pair["traj_grasp_kdl"]
                if traj_grasp is None:
                    vox_d = voxelize_obstacles(pts_cur, table_z, voxel_size=args.voxel, exclude_center=p_grasp, exclude_radius_xy=0.11)
                    node.set_scene(build_planning_scene(table_z, vox_d, args.voxel, attach_gripper=False))
                    traj_grasp, _ = node.plan_rrt_connect(q_pre, q_grasp, vel_scale=min(0.22, args.vel), acc_scale=min(0.22, args.vel))

                # Lift straight up
                p_lift = np.array([p_grasp[0], p_grasp[1], p_grasp[2] + args.lift_height], dtype=float)
                T_lift = pair["T_grasp"].copy()
                T_lift[:3, 3] = p_lift - T_lift[:3, :3] @ np.array([0.0, 0.0, GRASP_PAD_Z])
                q_lift = node.kdl.ik(T_lift, q_grasp)
                traj_lift = None
                if q_lift is not None and float(np.max(np.abs(np.degrees(q_lift - q_grasp)))) <= 60.0:
                    tl, fl, _ = node.kdl.cartesian_line(q_grasp, T_lift, linear_speed_mps=0.22, step_m=0.005, max_joint_step_deg=12.0, min_dur_s=0.30)
                    if tl is not None and fl >= 0.999:
                        traj_lift = tl
                if traj_lift is None:
                    q_lift = q_pre
                    traj_lift, _ = node.plan_rrt_connect(q_grasp, q_lift, vel_scale=args.vel, acc_scale=args.vel)

                # Plan oriented neat placement at target slot mv["to_xy"]!
                z_place = max(float(p_grasp[2]) + 0.004, table_z + 0.020)
                p_place = np.array([mv["to_xy"][0], mv["to_xy"][1], z_place], dtype=float)
                p_place_pre = np.array([mv["to_xy"][0], mv["to_xy"][1], z_place + args.pre_height], dtype=float)

                # Solve upright aligned placement (aligns object's long axis neatly!)
                place_cands = node.solve_grasp_approach_candidates(
                    p_place, mv["target_open_xy"], args.pre_height, q_lift,
                    table_z=table_z, avoid_collisions=False, max_tilt_deg=20.0, max_candidates=4,
                )
                if not place_cands:
                    raise RuntimeError(f"No tabletop-safe placement IK at slot {np.round(p_place, 3)}")
                p_sol = place_cands[0]
                q_place_pre, q_place = p_sol["q_pre"], p_sol["q_grasp"]
                traj_pdown = p_sol["traj_grasp_kdl"]
                if traj_pdown is None:
                    traj_pdown, _ = node.plan_rrt_connect(q_place_pre, q_place, vel_scale=min(0.22, args.vel), acc_scale=min(0.22, args.vel))
                traj_pup, fpup, _ = node.kdl.cartesian_line(q_place, p_sol["T_pre"], linear_speed_mps=0.20, step_m=0.005, max_joint_step_deg=12.0, min_dur_s=0.28)
                if traj_pup is None or fpup < 0.999:
                    traj_pup, _ = node.plan_rrt_connect(q_place, q_place_pre, vel_scale=args.vel, acc_scale=args.vel)

                # Transit q_lift -> q_place_pre under live obstacles
                traj_carry, _ = node.plan_rrt_live(
                    q_lift, q_place_pre, vel_scale=args.vel, acc_scale=args.vel,
                    table_z=table_z, voxel_size=args.voxel,
                    exclude_centers=[(p_grasp, 0.10), (p_place, 0.10)], attach_gripper=True,
                )

                # Execute pick -> carry -> align & gentle place!
                node.set_gripper(open_w, force_n=DEFAULT_GRIP_FORCE)
                node.execute_trajectory(traj_pre, q_pre, keep_active=True)
                node.execute_trajectory(traj_grasp, q_grasp, keep_active=False)
                g_c = node.close_gentle(0.0, force_n=capped_force)
                node.execute_trajectory(traj_lift, q_lift, keep_active=True)
                node.execute_trajectory(traj_carry, q_place_pre, keep_active=True)
                node.execute_trajectory(traj_pdown, q_place, keep_active=False)
                node.release_gentle(delta_m=0.022, steps=8, step_dt=0.07, force_n=0.9)
                node.execute_trajectory(traj_pup, q_place_pre, keep_active=False)

                report["results"].append({"move": m_idx, "obj_id": obj.obj_id, "label": obj.label, "ok": True, "grip_close": g_c})
                print(f"      Move {m_idx} DONE! Placed #{obj.obj_id} '{obj.label}' neatly at {np.round(p_place[:2], 3)}.", flush=True)
            except TorqueOverloadError as e_ov:
                print(f"      [Safety] Move {m_idx} retracted on overload ({e_ov.reason}) -> skipping to next item.", flush=True)
                report["results"].append({"move": m_idx, "obj_id": obj.obj_id, "label": obj.label, "ok": False, "error": str(e_ov)})
            except Exception as e_mv:
                print(f"      [Warn] Move {m_idx} failed ({e_mv}) -> continuing to next item.", flush=True)
                report["results"].append({"move": m_idx, "obj_id": obj.obj_id, "label": obj.label, "ok": False, "error": str(e_mv)})

        # Return to scan pose and capture after photo!
        if not args.no_return_scan:
            traj_fin, _ = node.plan_rrt_live(node.q, scan_q, vel_scale=args.vel, acc_scale=args.vel, table_z=table_z, voxel_size=args.voxel)
            node.execute_trajectory(traj_fin, scan_q, keep_active=False)
            bgr_after, _, _, _ = node.capture_fresh_rgbd(settle_s=0.14)
            cv2.imwrite(str(RUNTIME / "tidy_after.jpg"), bgr_after)
            report["after_image"] = str(RUNTIME / "tidy_after.jpg")

        report["total_time_s"] = round(time.monotonic() - t_start, 2)
        (RUNTIME / "tidy_result.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        ok_cnt = sum(1 for r in report["results"] if r.get("ok"))
        print(f"\n[DONE] Desk tidied: {ok_cnt}/{len(moves)} moves succeeded in {report['total_time_s']:.1f}s.", flush=True)
    finally:
        node.release_arm_controller()
        node.close_control_gate()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
