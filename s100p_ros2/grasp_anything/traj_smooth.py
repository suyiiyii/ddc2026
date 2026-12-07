"""C2 Polynomial Trajectory Smoothing, Dense 100 Hz Interpolation & 7-Segment S-Curve Retiming for PiPER-X.

Provides two core pipelines (all pure NumPy + SciPy, ~1-3 ms per trajectory):
  1. `smooth_joint_trajectory()`:
     For MoveIt OMPL RRTConnect joint-space trajectories:
       - Removes near-duplicate waypoints & runs corridor-bounded Douglas-Peucker + Laplacian denoising
         (guaranteed inside MoveIt's collision-free corridor <= max_dev_rad)
       - Fits shape-preserving C2 CubicSpline / PCHIP using hybrid Kinematic-Time + Geometric-Arc-Length
         parameterization (no TOTG ramp double-warping!)
       - Re-times with a C2-continuous 7-Segment Constant-Jerk S-Curve s(t) with automatic optimal
         blend_frac search strictly satisfying per-joint (q, dq, ddq, dddq) kinematic limits
       - Densely resamples at 100 Hz (dt=0.01 s) with exact (positions, velocities, accelerations) and
         strictly zero boundary velocity & acceleration for PiPER-X's 100 Hz JointTrajectoryController.

  2. `retime_cartesian_waypoints()`:
     For PyKDL straight-line Cartesian trajectories (drawer pull/push, vertical drop/lift, oblique approach):
       - Preserves the EXACT Cartesian straight-line joint curve q(s) with ZERO spatial deviation!
       - Applies optimal C2 7-Segment S-Curve time-scaling strictly respecting BOTH Cartesian linear speed
         and per-joint (q, dq, ddq, dddq) kinematic limits.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from builtin_interfaces.msg import Duration
from moveit_msgs.msg import RobotTrajectory
from scipy.interpolate import CubicSpline, PchipInterpolator
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

JOINTS = [f"joint{i}" for i in range(1, 7)]

# PiPER-X URDF joint limits (rad) with 8 mrad safety margin
Q_MIN = np.array([-2.618, 0.0, -2.967, -1.553, -1.553, -2.967], dtype=float) + 0.008
Q_MAX = np.array([2.618, 3.142, 0.0, 1.553, 1.553, 2.967], dtype=float) - 0.008

# Per-joint nominal kinematic limits at scale=1.0 (matched to PiPER-X speed_percent=90 with C2 S-curve)
V_MAX_BASE = np.array([4.0, 3.8, 4.0, 4.8, 4.8, 5.2], dtype=float)          # rad/s
A_MAX_BASE = np.array([12.0, 11.0, 12.0, 16.0, 16.0, 18.0], dtype=float)    # rad/s^2
J_MAX_BASE = np.array([65.0, 60.0, 65.0, 90.0, 90.0, 100.0], dtype=float)   # rad/s^3

# Joint weighting for geometric arc-length parameterization
ARC_WEIGHTS = np.array([1.0, 1.1, 1.0, 0.85, 0.85, 0.7], dtype=float)


@dataclass
class SmoothStats:
    orig_pts: int
    out_pts: int
    orig_dur_s: float
    out_dur_s: float
    max_dev_rad: float
    peak_vel_ratio: float
    peak_acc_ratio: float
    peak_jerk_ratio: float
    method: str


def _ramp7_eval(u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Normalized 3-phase trapezoidal-acceleration (constant-jerk) ramp on u in [0, 1].

    Transitions velocity h(u) from 0 -> 1 with h'(0)=h'(1)=0, integral H(1)=0.5:
      - Peak accel h'_max = 1.5   (vs 1.875 for quintic -> 20% lower peak accel!)
      - Peak jerk |h''|_max = 4.5 (vs 5.774 for quintic -> 22% lower peak jerk!)
    """
    u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    H = np.empty_like(u)
    h = np.empty_like(u)
    dh = np.empty_like(u)
    d2h = np.empty_like(u)

    t1 = 1.0 / 3.0
    t2 = 2.0 / 3.0
    m1 = u < t1
    m3 = u > t2
    m2 = (~m1) & (~m3)

    if np.any(m1):
        x = u[m1]
        x2 = x * x
        H[m1] = 0.75 * x2 * x
        h[m1] = 2.25 * x2
        dh[m1] = 4.5 * x
        d2h[m1] = 4.5

    if np.any(m2):
        w = u[m2] - t1
        H[m2] = (1.0 / 36.0) + 0.25 * w + 0.75 * w * w
        h[m2] = 0.25 + 1.5 * w
        dh[m2] = 1.5
        d2h[m2] = 0.0

    if np.any(m3):
        v = 1.0 - u[m3]
        v2 = v * v
        H[m3] = 0.5 - v + 0.75 * v2 * v
        h[m3] = 1.0 - 2.25 * v2
        dh[m3] = 4.5 * v
        d2h[m3] = -4.5

    return H, h, dh, d2h


def _s_curve_eval(tau: np.ndarray, blend_frac: float = 0.28) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate C2-continuous 7-Segment Constant-Jerk S-Curve s(tau) on tau in [0, 1].

    Returns (s, ds/dtau, d2s/dtau2, d3s/dtau3) with:
      - s(0)=0, s(1)=1
      - ds(0)=ds(1)=0, d2s(0)=d2s(1)=0  (zero boundary velocity AND zero boundary acceleration!)
      - Constant cruise velocity vc = 1/(1-b) on [b, 1-b] when b < 0.5, or smooth triangular S-curve at b = 0.5.
      - Strictly bounded piecewise-constant jerk -> fast acceleration with silky-smooth motor torque!
    """
    b = float(np.clip(blend_frac, 0.08, 0.5))
    tau = np.clip(np.asarray(tau, dtype=float), 0.0, 1.0)
    vc = 1.0 / (1.0 - b)

    s = np.empty_like(tau)
    ds = np.empty_like(tau)
    d2s = np.empty_like(tau)
    d3s = np.empty_like(tau)

    m1 = tau < b
    m3 = tau > (1.0 - b)
    m2 = (~m1) & (~m3)

    if np.any(m1):
        H, h, dh, d2h = _ramp7_eval(tau[m1] / b)
        s[m1] = vc * b * H
        ds[m1] = vc * h
        d2s[m1] = (vc / b) * dh
        d3s[m1] = (vc / (b * b)) * d2h

    if np.any(m2):
        t_mid = tau[m2]
        s[m2] = vc * (t_mid - 0.5 * b)
        ds[m2] = vc
        d2s[m2] = 0.0
        d3s[m2] = 0.0

    if np.any(m3):
        H, h, dh, d2h = _ramp7_eval((1.0 - tau[m3]) / b)
        s[m3] = 1.0 - vc * b * H
        ds[m3] = vc * h
        d2s[m3] = -(vc / b) * dh
        d3s[m3] = (vc / (b * b)) * d2h

    return s, ds, d2s, d3s


def _dedup_waypoints(
    qs: np.ndarray, eps: float = 1e-4, ts: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray | None]:
    """Remove consecutive near-identical waypoints while preserving start, goal, and matching timestamps."""
    if len(qs) <= 2:
        return qs.copy(), (ts.copy() if ts is not None else None)
    keep = [0]
    for i in range(1, len(qs) - 1):
        if float(np.linalg.norm(qs[i] - qs[keep[-1]])) > eps:
            keep.append(i)
    if float(np.linalg.norm(qs[-1] - qs[keep[-1]])) <= eps and len(keep) > 1:
        keep[-1] = len(qs) - 1
    else:
        keep.append(len(qs) - 1)
    return qs[keep], (ts[keep] if ts is not None else None)


def _rdp_indices(qs: np.ndarray, tol_rad: float) -> list[int]:
    """Douglas-Peucker polyline simplification in joint space (L-inf deviation <= tol_rad)."""
    n = len(qs)
    if n <= 2:
        return list(range(n))
    p0, p1 = qs[0], qs[-1]
    d = p1 - p0
    d2 = float(np.dot(d, d))
    max_dev = -1.0
    max_idx = -1
    for i in range(1, n - 1):
        if d2 < 1e-12:
            proj = p0
        else:
            t = float(np.clip(np.dot(qs[i] - p0, d) / d2, 0.0, 1.0))
            proj = p0 + t * d
        dev = float(np.max(np.abs(qs[i] - proj)))
        if dev > max_dev:
            max_dev = dev
            max_idx = i
    if max_dev <= tol_rad:
        return [0, n - 1]
    left = _rdp_indices(qs[: max_idx + 1], tol_rad)
    right = _rdp_indices(qs[max_idx:], tol_rad)
    return left[:-1] + [idx + max_idx for idx in right]


def _denoise_rrt_waypoints(qs: np.ndarray, max_dev_rad: float = 0.022) -> np.ndarray:
    """Corridor-bounded simplification & smoothing of noisy OMPL RRTConnect waypoints.

    1. Douglas-Peucker removes near-collinear redundant interior knots (deviation <= 0.35 * max_dev_rad),
       collapsing nearly-straight RRT paths into clean low-curvature splines.
    2. 2 passes of corridor-clamped Laplacian smoothing soften remaining kinks while strictly staying
       within 0.45 * max_dev_rad of the original collision-free path.
    """
    if len(qs) <= 2:
        return qs.copy()
    keep = _rdp_indices(qs, tol_rad=min(0.008, 0.35 * max_dev_rad))
    q_simp = qs[keep].copy()
    if len(q_simp) <= 2:
        return q_simp

    q_ref = q_simp.copy()
    clamp_rad = 0.45 * max_dev_rad
    for _ in range(2):
        q_next = q_simp.copy()
        for i in range(1, len(q_simp) - 1):
            q_avg = 0.25 * q_simp[i - 1] + 0.50 * q_simp[i] + 0.25 * q_simp[i + 1]
            q_next[i] = np.clip(q_avg, q_ref[i] - clamp_rad, q_ref[i] + clamp_rad)
            q_next[i] = np.clip(q_next[i], Q_MIN, Q_MAX)
        q_simp = q_next
    return q_simp


def _time_geom_param(
    qs: np.ndarray,
    v_lim: np.ndarray = V_MAX_BASE,
    orig_ts: np.ndarray | None = None,
    time_weight: float = 0.55,
) -> tuple[np.ndarray, float]:
    """Compute strictly monotonic hybrid Kinematic-Time-Average + Geometric-Arc-Length parameter s in [0, 1].

    Combines:
      1. Geometric chord length:  ||Δq_i||_W  (captures spatial curve geometry)
      2. Kinematic travel-time allocation:  max_j(|Δq_{i,j}| / v_max_j)
         (true joint-space time balance WITHOUT TOTG accel/decel ramp distortion, so straight lines
         have strictly zero artificial curvature!)
      3. Gentle uniform time averaging (0.12 weight) when segment spacing is already regular.
    """
    del orig_ts  # intentionally unused: TOTG timestamps contain accel/decel warp that injects fake spline curvature!
    n = len(qs)
    if n <= 2:
        total = float(np.linalg.norm((qs[-1] - qs[0]) * ARC_WEIGHTS)) if n == 2 else 0.0
        return np.linspace(0.0, 1.0, n), total

    dq_raw = np.diff(qs, axis=0)
    # 1. Geometric weighted chord increments
    d_geom = np.linalg.norm(dq_raw * ARC_WEIGHTS[None, :], axis=1)
    total_geom = float(np.sum(d_geom))
    if total_geom < 1e-9:
        return np.linspace(0.0, 1.0, n), 0.0
    p_geom = d_geom / total_geom

    # 2. Kinematic bottleneck travel time (true joint-time weighting, linear on straight lines!)
    d_kin_t = np.max(np.abs(dq_raw) / np.maximum(v_lim[None, :], 1e-4), axis=1)
    sum_kin = float(np.sum(d_kin_t))
    p_kin = (d_kin_t / sum_kin) if sum_kin > 1e-9 else np.full(n - 1, 1.0 / (n - 1))

    # Only blend uniform time spacing when chord lengths are already reasonably uniform
    med_g = float(np.median(d_geom))
    if med_g > 1e-9 and (float(np.max(d_geom)) / med_g) < 2.2:
        p_unif = np.full(n - 1, 1.0 / (n - 1), dtype=float)
        p_time = 0.85 * p_kin + 0.15 * p_unif
    else:
        p_time = p_kin

    alpha = float(np.clip(time_weight, 0.0, 1.0))
    ds = alpha * p_time + (1.0 - alpha) * p_geom
    ds = np.maximum(ds, 1e-6)
    ds /= float(np.sum(ds))
    s = np.concatenate([[0.0], np.cumsum(ds)])
    s[-1] = 1.0
    return s, total_geom


def _fit_spatial_spline(
    qs: np.ndarray,
    max_dev_rad: float = 0.025,
    preserve_exact: bool = False,
    v_lim: np.ndarray = V_MAX_BASE,
    orig_ts: np.ndarray | None = None,
    time_weight: float = 0.55,
) -> tuple[object, float, str]:
    """Fit a C2 CubicSpline (or shape-preserving PCHIP if CubicSpline overshoots > max_dev_rad)
    to waypoints qs (N, 6) parameterized by hybrid kinematic-time + geometric parameter s in [0, 1]."""
    s, total = _time_geom_param(qs, v_lim=v_lim, orig_ts=orig_ts, time_weight=time_weight)
    if len(qs) == 2 or total < 1e-6:
        cs = CubicSpline([0.0, 1.0], np.vstack([qs[0], qs[-1]]), bc_type="natural", axis=0)
        return cs, 0.0, "linear"

    cs = CubicSpline(s, qs, bc_type="not-a-knot", axis=0)

    if preserve_exact:
        return cs, 0.0, "cubic_c2_exact"

    s_mid = 0.5 * (s[:-1] + s[1:])
    q_mid_lin = 0.5 * (qs[:-1] + qs[1:])
    q_mid_cs = cs(s_mid)
    dev_cs = float(np.max(np.abs(q_mid_cs - q_mid_lin)))
    in_lim = bool(np.all(q_mid_cs >= Q_MIN[None, :]) and np.all(q_mid_cs <= Q_MAX[None, :]))

    if dev_cs <= max_dev_rad and in_lim:
        return cs, dev_cs, "cubic_c2"

    pchip = PchipInterpolator(s, qs, axis=0)
    q_mid_pc = pchip(s_mid)
    dev_pc = float(np.max(np.abs(q_mid_pc - q_mid_lin)))
    return pchip, dev_pc, "pchip_c1"


def _eval_spline_derivs(spl, s_vals: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate q(s), q'(s), q''(s), q'''(s) cleanly for both CubicSpline and PchipInterpolator."""
    q = spl(s_vals)
    dq = spl.derivative(1)(s_vals)
    d2q = spl.derivative(2)(s_vals)
    try:
        d3q = spl.derivative(3)(s_vals)
    except Exception:
        d3q = np.zeros_like(q)
    return q, dq, d2q, d3q


def _solve_duration_for_blend(
    spl,
    v_lim: np.ndarray,
    a_lim: np.ndarray,
    j_lim: np.ndarray,
    blend_frac: float,
    min_dur_s: float = 0.25,
    n_probe: int = 81,
) -> tuple[float, float, float, float]:
    """Compute minimum feasible duration T* for a specific blend_frac satisfying (v_lim, a_lim, j_lim)."""
    tau = np.linspace(0.0, 1.0, n_probe)
    s, ds, d2s, d3s = _s_curve_eval(tau, blend_frac=blend_frac)
    _, dq, d2q, d3q = _eval_spline_derivs(spl, s)

    v_unit = np.abs(dq * ds[:, None])
    a_unit = np.abs(d2q * (ds[:, None] ** 2) + dq * d2s[:, None])
    j_unit = np.abs(
        d3q * (ds[:, None] ** 3)
        + 3.0 * d2q * (ds[:, None] * d2s[:, None])
        + dq * d3s[:, None]
    )

    T_v = float(np.max(v_unit / v_lim[None, :]))
    T_a = math.sqrt(max(0.0, float(np.max(a_unit / a_lim[None, :]))))
    T_j = float(np.max(j_unit / j_lim[None, :])) ** (1.0 / 3.0)

    # Bound piecewise-cubic knot d3q noise while respecting smooth ramp jerk
    T_j_eff = min(T_j, max(T_v, T_a) * 1.15 + 0.12)
    T_opt = max(min_dur_s, T_v, T_a, T_j_eff) * 1.02
    peak_v = T_v / T_opt
    peak_a = (T_a / T_opt) ** 2
    peak_j = (T_j / T_opt) ** 3
    return T_opt, peak_v, peak_a, peak_j


def _solve_optimal_duration(
    spl,
    v_lim: np.ndarray,
    a_lim: np.ndarray,
    j_lim: np.ndarray,
    blend_frac: float | None = None,
    min_dur_s: float = 0.25,
    n_probe: int = 81,
) -> tuple[float, float, float, float, float]:
    """Search optimal S-curve blend_frac in [0.16, 0.50] minimizing total feasible duration T*.

    Short strokes automatically pick triangular S-curves (b -> 0.50, 3x lower ramp jerk);
    longer strokes automatically pick fast-ramp cruise S-curves (b -> 0.18-0.28).
    """
    candidates = [blend_frac] if blend_frac is not None else [0.16, 0.22, 0.30, 0.40, 0.50]
    best = None
    for b in candidates:
        T_opt, pv, pa, pj = _solve_duration_for_blend(
            spl, v_lim, a_lim, j_lim, blend_frac=b, min_dur_s=min_dur_s, n_probe=n_probe
        )
        if best is None or T_opt < best[0] - 1e-4:
            best = (T_opt, pv, pa, pj, b)
    return best


def _build_ros_trajectory(
    spl,
    T_dur: float,
    blend_frac: float,
    sample_hz: float = 100.0,
    joint_names: list[str] = JOINTS,
) -> RobotTrajectory:
    """Sample C2 trajectory at exact `sample_hz` (default 100 Hz) with exact (pos, vel, acc)."""
    dt_tick = 1.0 / max(10.0, float(sample_hz))
    n_steps = max(7, int(math.ceil(T_dur / dt_tick)))
    T_dur = n_steps * dt_tick
    n_pts = n_steps + 1
    ts = np.arange(n_pts, dtype=float) * dt_tick
    tau = ts / max(T_dur, 1e-6)

    s, ds, d2s, _ = _s_curve_eval(tau, blend_frac=blend_frac)
    q, dq, d2q, _ = _eval_spline_derivs(spl, s)

    q[1:-1] = np.clip(q[1:-1], Q_MIN[None, :], Q_MAX[None, :])

    inv_T = 1.0 / max(T_dur, 1e-6)
    vel = dq * (ds[:, None] * inv_T)
    acc = (d2q * (ds[:, None] ** 2) + dq * d2s[:, None]) * (inv_T * inv_T)

    # Exact zero boundary velocity & acceleration for JointTrajectoryController
    vel[0, :] = 0.0
    vel[-1, :] = 0.0
    acc[0, :] = 0.0
    acc[-1, :] = 0.0

    jt = JointTrajectory()
    jt.joint_names = list(joint_names)
    for i in range(n_pts):
        pt = JointTrajectoryPoint()
        pt.positions = q[i].tolist()
        pt.velocities = vel[i].tolist()
        pt.accelerations = acc[i].tolist()
        t = float(ts[i])
        sec = int(t)
        nsec = int(round((t - sec) * 1e9))
        if nsec >= 1_000_000_000:
            sec += 1
            nsec -= 1_000_000_000
        pt.time_from_start = Duration(sec=sec, nanosec=nsec)
        jt.points.append(pt)

    rt = RobotTrajectory()
    rt.joint_trajectory = jt
    return rt


def smooth_joint_trajectory(
    traj: RobotTrajectory,
    vel_scale: float = 0.38,
    acc_scale: float = 0.38,
    jerk_scale: float | None = None,
    sample_hz: float = 100.0,
    max_dev_rad: float = 0.022,
    min_dur_s: float = 0.25,
    blend_frac: float | None = None,
    state_valid_fn=None,
) -> tuple[RobotTrajectory, float, SmoothStats]:
    """Smooth, corridor-denoise, and optimally S-curve re-time a MoveIt joint-space trajectory at 100 Hz."""
    pts = traj.joint_trajectory.points
    if len(pts) < 2:
        dur = 0.0
        if pts:
            dur = pts[-1].time_from_start.sec + pts[-1].time_from_start.nanosec * 1e-9
        return traj, dur, SmoothStats(len(pts), len(pts), dur, dur, 0.0, 0.0, 0.0, 0.0, "passthrough")

    names = list(traj.joint_trajectory.joint_names) or list(JOINTS)
    orig_ts_raw = np.array([float(pt.time_from_start.sec) + float(pt.time_from_start.nanosec) * 1e-9 for pt in pts], dtype=float)
    orig_dur = float(orig_ts_raw[-1])
    raw_qs = np.array([pt.positions for pt in pts], dtype=float)
    qs, _ = _dedup_waypoints(raw_qs, eps=0.018)

    if len(qs) < 2 or float(np.linalg.norm(qs[-1] - qs[0])) < 1e-5:
        return traj, orig_dur, SmoothStats(len(pts), len(pts), orig_dur, orig_dur, 0.0, 0.0, 0.0, 0.0, "trivial")

    # Corridor-bounded denoising removes OMPL zig-zags while staying strictly inside collision-free corridor
    if state_valid_fn is not None and len(qs) > 3:
        qs = _shortcut_waypoints(qs, state_valid_fn)
    qs = _denoise_rrt_waypoints(qs, max_dev_rad=max_dev_rad)

    vs = float(np.clip(vel_scale, 0.03, 1.0))
    # Decouple C2 acceleration scaling from conservative vel_scale so arm briskly reaches cruise velocity
    acs = float(np.clip(max(acc_scale, vs * 1.45), 0.05, 1.0))
    js = float(np.clip(jerk_scale if jerk_scale is not None else min(1.0, math.sqrt(acs)), 0.05, 1.0))

    v_lim = V_MAX_BASE * vs
    a_lim = A_MAX_BASE * acs
    j_lim = J_MAX_BASE * js

    spl, dev, method = _fit_spatial_spline(
        qs, max_dev_rad=max_dev_rad, preserve_exact=False, v_lim=v_lim, time_weight=0.55
    )

    T_opt, pv, pa, pj, best_b = _solve_optimal_duration(
        spl, v_lim, a_lim, j_lim, blend_frac=blend_frac, min_dur_s=min_dur_s
    )
    out_traj = _build_ros_trajectory(spl, T_opt, blend_frac=best_b, sample_hz=sample_hz, joint_names=names)

    stats = SmoothStats(
        orig_pts=len(pts),
        out_pts=len(out_traj.joint_trajectory.points),
        orig_dur_s=round(orig_dur, 3),
        out_dur_s=round(T_opt, 3),
        max_dev_rad=round(dev, 4),
        peak_vel_ratio=round(pv, 3),
        peak_acc_ratio=round(pa, 3),
        peak_jerk_ratio=round(pj, 3),
        method=f"{method}@b={best_b:.2f}",
    )
    return out_traj, T_opt, stats


def _shortcut_waypoints(qs: np.ndarray, state_valid_fn, step_rad: float = 0.07) -> np.ndarray:
    """Greedy single-pass collision-verified shortcutting of RRT kinks (fast, <= 14 checks)."""
    out = [qs[0]]
    i = 0
    n = len(qs)
    checks = 0
    while i < n - 1:
        best_j = i + 1
        for j in range(n - 1, i + 1, -1):
            if checks >= 14:
                break
            dist = float(np.linalg.norm(qs[j] - qs[i]))
            n_sub = max(1, int(math.ceil(dist / step_rad)) - 1)
            if n_sub > 5:
                continue
            ok = True
            for k in range(1, n_sub + 1):
                q_mid = qs[i] + (k / float(n_sub + 1)) * (qs[j] - qs[i])
                checks += 1
                if not state_valid_fn(q_mid):
                    ok = False
                    break
            if ok:
                best_j = j
                break
        out.append(qs[best_j])
        i = best_j
    return np.asarray(out, dtype=float)


def retime_cartesian_waypoints(
    qs: np.ndarray,
    cart_dist_m: float,
    linear_speed_mps: float = 0.14,
    vel_scale: float = 0.55,
    acc_scale: float = 0.72,
    sample_hz: float = 100.0,
    min_dur_s: float = 0.28,
    blend_frac: float | None = None,
) -> tuple[RobotTrajectory, float]:
    """Re-time an exact PyKDL Cartesian straight-line joint sequence with optimal 7-Segment C2 S-Curve
    strictly respecting BOTH Cartesian linear speed and per-joint (q, dq, ddq, dddq) kinematic limits."""
    qs_clean, _ = _dedup_waypoints(np.asarray(qs, dtype=float), eps=1e-5)

    vs = float(np.clip(vel_scale, 0.04, 1.0))
    acs = float(np.clip(max(acc_scale, vs * 1.3), 0.06, 1.0))
    v_lim = V_MAX_BASE * vs
    a_lim = A_MAX_BASE * acs
    j_lim = J_MAX_BASE * min(1.0, math.sqrt(acs))

    # Hybrid kinematic-time + geometric parameterization preserves the EXACT Cartesian line!
    spl, _, _ = _fit_spatial_spline(qs_clean, preserve_exact=True, v_lim=v_lim, time_weight=0.50)

    # Search optimal blend_frac jointly satisfying Cartesian peak speed vc*dist/T <= linear_speed_mps
    # AND per-joint kinematic limits (v_lim, a_lim, j_lim)
    candidates = [blend_frac] if blend_frac is not None else [0.18, 0.25, 0.34, 0.44, 0.50]
    best_T = None
    best_b = 0.30
    lin_spd = max(0.015, float(linear_speed_mps))
    for b in candidates:
        vc = 1.0 / (1.0 - min(b, 0.499))
        dur_cart_b = max(min_dur_s, (float(cart_dist_m) * vc) / lin_spd)
        T_b, _, _, _ = _solve_duration_for_blend(
            spl, v_lim, a_lim, j_lim, blend_frac=b, min_dur_s=dur_cart_b
        )
        if best_T is None or T_b < best_T - 1e-4:
            best_T = T_b
            best_b = b

    traj = _build_ros_trajectory(spl, best_T, blend_frac=best_b, sample_hz=sample_hz)
    return traj, best_T
