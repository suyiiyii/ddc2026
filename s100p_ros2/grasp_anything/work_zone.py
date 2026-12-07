"""Saved Work-Zone ('工作区') placement memory & multi-spot free-space planner (default 7 cm radius)."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

WORK_ZONE_PATH = Path("/root/agx_arm_ws/grasp_anything/work_zone.json")
WORK_ZONE_ALIASES = {"工作区", "放置区", "work_zone", "workzone", "workspace", "工作区域"}


def is_work_zone_target(name: str | None) -> bool:
    if not name:
        return False
    s = name.strip().lower()
    return s in WORK_ZONE_ALIASES or ("工作区" in s) or ("放置区" in s)


def load_work_zone(path: Path = WORK_ZONE_PATH) -> dict:
    if not path.exists():
        raise RuntimeError(f"Work zone file not found: {path}. Please record '工作区' first.")
    data = json.loads(path.read_text())
    data.setdefault("radius_m", 0.07)
    data.setdefault("placed_items", [])
    return data


def save_work_zone(data: dict, path: Path = WORK_ZONE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def record_work_zone_item(item_name: str, xy_m: np.ndarray, path: Path = WORK_ZONE_PATH) -> None:
    data = load_work_zone(path)
    hist = list(data.get("placed_items", []))
    hist.append(
        {
            "item": str(item_name),
            "xy_m": [round(float(xy_m[0]), 4), round(float(xy_m[1]), 4)],
            "at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
    )
    data["placed_items"] = hist[-12:]
    save_work_zone(data, path)


def clear_work_zone_items(path: Path = WORK_ZONE_PATH) -> dict:
    data = load_work_zone(path)
    data["placed_items"] = []
    save_work_zone(data, path)
    return data


def generate_zone_candidates(center_xy: np.ndarray, radius_m: float = 0.07) -> list[np.ndarray]:
    """Generate evenly distributed candidate placement points strictly inside `radius_m`
    (keeping a 1.5 cm object-radius margin so placed objects stay inside the 7 cm circle)."""
    cx, cy = float(center_xy[0]), float(center_xy[1])
    r_eff = max(0.015, float(radius_m) - 0.015)  # 5.5 cm max center offset for 7.0 cm zone
    r_mid = min(0.044, r_eff)
    r_in = min(0.026, 0.55 * r_eff)

    cands = [np.array([cx, cy], dtype=float)]
    # Direction pointing slightly inward toward robot base gets tried early (easiest IK reach!)
    ang_in = math.atan2(-cy, -cx)
    for k in range(6):
        ang = ang_in + k * (math.pi / 3.0)
        cands.append(np.array([cx + r_mid * math.cos(ang), cy + r_mid * math.sin(ang)], dtype=float))
    for k in range(4):
        ang = ang_in + (math.pi / 4.0) + k * (math.pi / 2.0)
        cands.append(np.array([cx + r_in * math.cos(ang), cy + r_in * math.sin(ang)], dtype=float))
    return cands


def plan_work_zone_place(
    node,
    kdl,
    q_lift: np.ndarray,
    table_z: float,
    pts_world: np.ndarray | None = None,
    place_z_offset: float = 0.0,
    v_open_xy: np.ndarray | None = None,
    zone_path: Path = WORK_ZONE_PATH,
) -> dict:
    """Select the cleanest unoccupied & kinematically reachable placement spot inside the 7 cm
    '工作区' circle and plan paired (q_place_pre, q_place) + straight vertical PyKDL drop/retract."""
    wz = load_work_zone(zone_path)
    center_xy = np.array(wz["center_xy_m"], dtype=float)
    radius_m = float(wz.get("radius_m", 0.07))
    z_recorded = float(wz["p_pad_m"][2])
    q_recorded = np.array(wz["q_rad"], dtype=float)
    R_recorded = np.array(wz["T_flange"], dtype=float)[:3, :3]

    # Release pad height: match user's taught height (~4.0 cm pad -> 2.0 cm fingertip above table)
    z_release = max(float(table_z) + 0.036, z_recorded) + float(place_z_offset)
    z_pre = z_release + 0.095

    # Gather occupied XY points from BOTH live tabletop depth cloud AND work_zone placed history
    obs_xy = np.zeros((0, 2), dtype=float)
    if pts_world is not None and len(pts_world) > 0:
        m_hi = (pts_world[:, 2] >= float(table_z) + 0.012) & (pts_world[:, 2] <= float(table_z) + 0.20)
        in_z = np.linalg.norm(pts_world[:, :2] - center_xy, axis=1) <= (radius_m + 0.05)
        sel = m_hi & in_z
        if np.any(sel):
            obs_xy = pts_world[sel, :2]

    hist_xy = [
        np.array(it["xy_m"], dtype=float)
        for it in wz.get("placed_items", [])
        if isinstance(it.get("xy_m"), (list, tuple)) and len(it["xy_m"]) == 2
    ]

    # Rank candidates: prioritize spots with 0 nearby depth obstacles & >= 4.2 cm from previously placed items
    raw_cands = generate_zone_candidates(center_xy, radius_m=radius_m)
    scored = []
    for idx, xy in enumerate(raw_cands):
        n_obs = int(np.count_nonzero(np.linalg.norm(obs_xy - xy, axis=1) < 0.036)) if len(obs_xy) else 0
        min_hist = min((float(np.linalg.norm(xy - hx)) for hx in hist_xy), default=1.0)
        min_obs = float(np.min(np.linalg.norm(obs_xy - xy, axis=1))) if len(obs_xy) else 1.0
        clearance = min(min_hist, min_obs)
        # Clean free spots (n_obs < 8 and min_hist >= 0.042) come first; among free spots prefer center -> inward
        is_free = (n_obs < 8) and (min_hist >= 0.042)
        dist_center = float(np.linalg.norm(xy - center_xy))
        scored.append((0 if is_free else 1, -min(clearance, 0.09), n_obs, dist_center, idx, xy, clearance, is_free))

    scored.sort(key=lambda t: (t[0], t[3] if t[0] == 0 else t[1], t[2], t[4]))

    GRASP_PAD_Z = 0.1225
    from cloud_scene import FINGER_EXT_M
    GRASP_PAD_Z = 0.1425 + FINGER_EXT_M - 0.020
    R_carry = kdl.fk(q_lift)[:3, :3]

    def _try_spot(xy: np.ndarray):
        p_pre = np.array([xy[0], xy[1], z_pre], dtype=float)
        p_rel = np.array([xy[0], xy[1], z_release], dtype=float)

        # Try recorded work-zone orientation first (guaranteed reachable near taught pose!), then R_carry, then multi-angle IK
        for R_try in (R_recorded, R_carry):
            off = R_try @ np.array([0.0, 0.0, GRASP_PAD_Z])
            T_rel = np.eye(4, dtype=float); T_rel[:3, :3] = R_try; T_rel[:3, 3] = p_rel - off
            T_pre = np.eye(4, dtype=float); T_pre[:3, :3] = R_try; T_pre[:3, 3] = p_pre - off
            q_rel = kdl.ik(T_rel, q_recorded)
            if q_rel is None:
                q_rel = kdl.ik(T_rel, q_lift)
            if q_rel is None:
                continue
            q_pre = kdl.ik(T_pre, q_rel)
            if q_pre is None or float(np.max(np.abs(np.degrees(q_pre - q_rel)))) > 55.0:
                continue
            traj_dn, f_dn, _ = kdl.cartesian_line(q_pre, T_rel, linear_speed_mps=0.14, step_m=0.004, max_joint_step_deg=12.0, min_dur_s=0.32)
            if traj_dn is None or f_dn < 0.999:
                continue
            q_rel_ex = np.array(traj_dn.joint_trajectory.points[-1].positions, dtype=float)
            traj_up, f_up, _ = kdl.cartesian_line(q_rel_ex, T_pre, linear_speed_mps=0.18, step_m=0.005, max_joint_step_deg=12.0, min_dur_s=0.28)
            if traj_up is None or f_up < 0.999:
                continue
            return p_pre, p_rel, q_pre, q_rel_ex, traj_dn, traj_up

        # Fallback: multi-angle IK around this spot
        u_xy = v_open_xy if v_open_xy is not None else np.array([0.0, 1.0])
        sol_rel = node.solve_grasp_ik(p_rel, u_xy, q_recorded, avoid_collisions=False, table_z=table_z)
        if sol_rel is None:
            return None
        q_rel, T_rel, _ = sol_rel
        R_use = T_rel[:3, :3]
        T_pre = np.eye(4, dtype=float)
        T_pre[:3, :3] = R_use
        T_pre[:3, 3] = p_pre - R_use @ np.array([0.0, 0.0, GRASP_PAD_Z])
        q_pre = kdl.ik(T_pre, q_rel)
        if q_pre is None or float(np.max(np.abs(np.degrees(q_pre - q_rel)))) > 55.0:
            return None
        traj_dn, f_dn, _ = kdl.cartesian_line(q_pre, T_rel, linear_speed_mps=0.14, step_m=0.004, max_joint_step_deg=12.0, min_dur_s=0.32)
        if traj_dn is None or f_dn < 0.999:
            return None
        q_rel_ex = np.array(traj_dn.joint_trajectory.points[-1].positions, dtype=float)
        traj_up, f_up, _ = kdl.cartesian_line(q_rel_ex, T_pre, linear_speed_mps=0.18, step_m=0.005, max_joint_step_deg=12.0, min_dur_s=0.28)
        if traj_up is None or f_up < 0.999:
            return None
        return p_pre, p_rel, q_pre, q_rel_ex, traj_dn, traj_up

    for _, _, n_obs, dist_c, idx, xy, clearance, is_free in scored:
        res = _try_spot(xy)
        if res is not None:
            p_pre, p_rel, q_pre, q_rel, traj_dn, traj_up = res
            return {
                "spot_index": idx,
                "spot_xy": xy,
                "dist_from_center_cm": round(dist_c * 100.0, 1),
                "clearance_cm": round(min(clearance, 0.99) * 100.0, 1),
                "is_free_spot": is_free,
                "radius_cm": round(radius_m * 100.0, 1),
                "p_place_pre": p_pre,
                "p_place": p_rel,
                "q_place_pre": q_pre,
                "q_place": q_rel,
                "traj_place_down": traj_dn,
                "traj_place_up": traj_up,
            }

    raise RuntimeError(f"No reachable spot found inside work zone '工作区' center={np.round(center_xy, 3)} r={radius_m*100:.0f}cm")
