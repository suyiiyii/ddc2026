"""Direct-grasp trials in the sim: grip candidates from geometry vs the grasp network (ddc.grasp_net) in
several views and uses. One planned candidate per trial, executed with L1 ``grasp``; success = the
object rose >= 3 cm (sim ground truth: evaluation only). Ground-truth segmentation masks stand in
for the fast layer so every variant sees the same objects.

Variants: "geom", or VIEW-MODEL-USE with
  VIEW  top   virtual top-down view re-projected from the parked overhead RGB-D
        wrist the wrist camera moved over the object (fingertips 12 cm above its top), re-projected
        crop  the overhead image cropped around the object (oblique, as it is)
        pts   top-down depth rendered from the object points planning gets (the production default)
  MODEL ga (Grasp-Anything, RGB) | jd (Jacquard, depth) | jrgbd (Jacquard, RGB-D)
  USE   net | merge | rescore (see grasp_net.hint), optionally with a weight (rescore4) and / or "all"
        (rescoreall: re-rank every candidate, not only those near the middle)

    PYTHONPATH=src python scripts/grasp_net_eval.py --scene real --rot 0 --out results.jsonl [--variants ...]
    PYTHONPATH=src python scripts/grasp_net_eval.py --summary results*.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time

import mujoco
import numpy as np

from ddc import grasp_net as gn
from ddc import poses
from ddc.backend import open_rig
from ddc.geometry import invert, transform_points
from ddc.planning import Failure, covered_by, plan_grasp, track_points
from ddc.skills import Skills
from ddc.world import WorldModel, segment_of

MODELS = {"ga": "ga-grconvnet3-rgb.onnx", "jd": "jacquard-grconvnet3-d.onnx", "jrgbd": "jacquard-grconvnet3-rgbd.onnx"}
LIFT_M = 0.03
WRIST_ABOVE_M = 0.12
IRREGULAR = ("pliers", "cutters", "scissors", "tweezers", "screwdriver", "wrench", "clamp", "cable", "banana")


def rotate_objects(world, names, deg: float) -> None:
    """Turn every loose object about the vertical through its body origin (sim setup, evaluation only)."""
    m, d = world.model, world.data
    c, s = math.cos(math.radians(deg) / 2), math.sin(math.radians(deg) / 2)
    for name in names:
        j = m.body(name).jntadr[0]
        a = m.jnt_qposadr[j]
        q = d.qpos[a + 3 : a + 7].copy()
        out = np.zeros(4)
        mujoco.mju_mulQuat(out, np.array([c, 0, 0, s]), q)
        d.qpos[a + 3 : a + 7] = out
    mujoco.mj_forward(m, d)


class Snapshot:
    def __init__(self, world):
        d = world.data
        self.world, self.state = world, (d.time, d.qpos.copy(), d.qvel.copy(), d.ctrl.copy(), d.act.copy())

    def restore(self, sk: Skills) -> None:
        d = self.world.data
        d.time, d.qpos[:], d.qvel[:], d.ctrl[:], d.act[:] = self.state[0], *(x.copy() for x in self.state[1:])
        mujoco.mj_forward(self.world.model, d)
        sk.holding = False


class CropView:
    """The overhead image cropped square around the object and resized to 224 (oblique)."""

    def __init__(self, frame, T, mask, top_z):
        vs, us = np.nonzero(mask)
        side = int(np.clip(max(np.ptp(us), np.ptp(vs)) / gn.VIEW_FILL, 64, min(frame.rgb.shape[:2])))
        cu, cv = (us.min() + us.max()) // 2, (vs.min() + vs.max()) // 2
        H, W = mask.shape
        self.u0, self.v0 = int(np.clip(cu - side // 2, 0, W - side)), int(np.clip(cv - side // 2, 0, H - side))
        self.k = side / gn.N
        sl = (slice(self.v0, self.v0 + side), slice(self.u0, self.u0 + side))
        import cv2

        self.rgb = cv2.resize(frame.rgb[sl], (gn.N, gn.N), interpolation=cv2.INTER_AREA)
        dep = frame.depth_m[sl].copy()
        dep[dep <= 0] = np.median(dep[dep > 0])
        self.height = -cv2.resize(dep, (gn.N, gn.N), interpolation=cv2.INTER_NEAREST)  # net_input negates: camera distance
        self.mask = cv2.resize(mask[sl].astype(np.uint8), (gn.N, gn.N), interpolation=cv2.INTER_NEAREST).astype(bool)
        self.frame, self.T, self.Ti, self.top = frame, T, invert(T), top_z
        self.maps = ()

    def px_of(self, xyz):  # base point -> crop pixel
        p = transform_points(self.Ti, np.asarray(xyz, float))
        i = self.frame.intrinsics
        return np.array([(i.fx * p[0] / p[2] + i.cx - self.u0) / self.k, (i.fy * p[1] / p[2] + i.cy - self.v0) / self.k])

    def base_of(self, u, v):
        U, V = self.u0 + u * self.k, self.v0 + v * self.k
        d = self.frame.depth_m[int(V) - 3 : int(V) + 4, int(U) - 3 : int(U) + 4]
        z = float(np.median(d[d > 0])) if (d > 0).any() else float(np.median(self.frame.depth_m[self.frame.depth_m > 0]))
        return transform_points(self.T, self.frame.intrinsics.deproject(U, V, z))


class CropHint(gn.Hint):
    def quality(self, xy, yaw):
        v = self.view
        q, ang, _ = v.maps
        p0 = v.px_of([xy[0], xy[1], v.top])
        p1 = v.px_of([xy[0] + 0.01 * math.cos(yaw), xy[1] + 0.01 * math.sin(yaw), v.top])
        a = math.atan2(-(p1[1] - p0[1]), p1[0] - p0[0])
        u, w = np.clip(np.floor(p0 + 0.5).astype(int), 0, gn.N - 1)
        return float(q[w, u]) * (1 + math.cos(2 * (a - ang[w, u]))) / 2


def crop_hint(net, view: CropView, use):
    view.maps = net(view.rgb, view.height)
    seeds = []
    if use in ("net", "merge"):
        for xy_px, _, _ in gn.peaks(_PixelView(view)):
            u, v = xy_px
            a = view.maps[1][int(v), int(u)]
            p0 = view.base_of(u, v)
            p1 = view.base_of(u + 5 * math.cos(a), v - 5 * math.sin(a))
            seeds.append((p0[:2], math.atan2(p1[1] - p0[1], p1[0] - p0[0])))
    return CropHint(seeds, use != "net", view)


class _PixelView:
    """peaks() on a crop: pixel coordinates out instead of base xy."""

    def __init__(self, v):
        self.maps, self.mask = v.maps, v.mask

    def to_xy(self, u, v):
        return np.array([u, v], float)


def look(rig, T):
    """Overhead frame with the arm parked, ground-truth masks: base-frame points per object name."""
    frame, masks, names = rig.cameras["overhead"].read_segmented(names=True)
    wm, segs, kept = WorldModel(), [], []
    for m_, n_ in zip(masks, names):
        if (s := segment_of(frame, T, m_, name=n_, with_crop=False)) is not None:
            segs.append(s)
            kept.append(n_)
    ids = wm.observe(segs, "gt", frame=frame)
    return frame, {n_: track_points(wm.get(k), frame, T, wm.frame_seq) for n_, k in zip(kept, ids)}


def retry_trial(rig, sk, T, name, var, nets) -> dict:
    """``Agent.pick``'s loop: up to 3 attempts, each planning n = 3 + tried and taking the first candidate more
    than 1 cm from every tried one; after a miss park, look again, plan again. Lifted >= 3 cm (true pose) = done."""
    w = rig.world
    tried, plan_s, rec = [], 0.0, dict(target=name, variant=var, irregular=any(k in name for k in IRREGULAR), tape="tape" in name)
    s_start = w.time
    for attempt in range(1, 4):
        if attempt > 1:
            sk.go_pose("park")
        frame, pts = look(rig, T)
        if name not in pts:
            rec["stop"] = "gone"
            break
        P, others = pts[name], {k: v for k, v in pts.items() if k != name}
        t0 = time.perf_counter()
        if var == "geom":
            src = False
        else:
            view_kind, mk, use = var.split("-")
            if view_kind == "top":
                allP, allC = gn.frame_points(frame, T)
                v = gn.topdown(allP, allC, P[:, :2].mean(0), gn.view_size(P), obj_pts=P)
            else:
                v = gn.topdown(np.concatenate([P, *others.values()]), None, P[:, :2].mean(0), gn.view_size(P), obj_pts=P)
            h = gn.hint(nets[mk], v, use)
            src = lambda *_: h  # noqa: E731
        plan = plan_grasp(P, others, sk.feas, 3 + len(tried), source=src)
        plan_s += time.perf_counter() - t0
        if isinstance(plan, Failure):
            cand = plan
        else:  # as Agent.pick: an untried one; after a miss the network's first if any
            fresh = [c for c in plan if all(np.linalg.norm(c.point[:2] - q.point[:2]) > 0.01 for q in tried)]
            cand = next((c for c in fresh if c.source == "net" and tried), None) or next(iter(fresh), None)
        if not hasattr(cand, "point"):
            rec["stop"] = getattr(cand, "reason", "no_untried")
            break
        tried.append(cand)
        z0 = w.object_pose(name)[2, 3]
        held = sk.grasp(cand.point, cand.width, cand.yaw)
        if w.object_pose(name)[2, 3] - z0 >= LIFT_M:
            rec.update(success_at=attempt)
            break
        if held:  # took something else: put it back, as the agent does
            sk.release_at(cand.point)
        elif sk.holding:
            rec["stop"] = "held_not_lifted"
            break
    rec.setdefault("success_at", None)
    rec.update(tried=[c.source for c in tried], plan_s=round(plan_s, 3), sim_s=round(w.time - s_start, 1))
    return rec


def summary(paths) -> None:
    """Markdown table per variant: success overall / irregular objects / the rest, planning time."""
    recs = [json.loads(line) for p in paths for line in open(p)]
    key = lambda r: (r["scene"], r["seed"], r["rot"], r["target"])  # noqa: E731
    n_var = len({r["variant"] for r in recs})
    done = {k for k in {key(r) for r in recs} if sum(key(r) == k for r in recs) == n_var}
    recs = [r for r in recs if key(r) in done]  # objects every variant was tried on (a timed-out run leaves some short)
    trials = done
    rows = []
    for var in sorted({r["variant"] for r in recs}):
        rs = [r for r in recs if r["variant"] == var]
        k = lambda xs: f"{sum(r['ok'] for r in xs)}/{len(xs)}"  # noqa: E731
        irr, reg = [r for r in rs if r["irregular"]], [r for r in rs if not r["irregular"]]
        wrist = np.mean([r["wrist_sim_s"] for r in rs])
        rows.append((sum(r["ok"] for r in rs) / max(len(rs), 1), f"| {var} | {k(rs)} | {k(irr)} | {k(reg)} | {np.mean([r['plan_s'] for r in rs]):.2f} | "
                     f"{wrist:.1f} | {sum(bool(r['error']) for r in rs)} |"))
    print(f"{len(trials)} objects x scenes\n\n| variant | success | irregular | regular | plan s (wall) | wrist move s (sim) | errors |\n|---|---|---|---|---|---|---|")
    for _, row in sorted(rows, key=lambda x: -x[0]):
        print(row)


def main(argv=None):
    if argv is None and len(sys.argv) > 1 and sys.argv[1] == "--summary":
        return summary(sys.argv[2:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", choices=("real", "clutter"), default="real")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--rot", type=float, default=0.0, help="turn every object this many degrees first (real scene)")
    ap.add_argument("--variants", nargs="+", default=None)
    ap.add_argument("--targets", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--list", action="store_true", help="print the targets (not covered) and stop")
    ap.add_argument("--retry", action="store_true", help="the agent's pick loop: up to 3 attempts, looking again after a miss "
                    "(variants: geom, pts-jd-USE, top-jd-USE)")
    a = ap.parse_args(argv)
    variants = a.variants or ["geom"] + [f"{v}-{m}-net" for v in ("top", "wrist", "crop") for m in MODELS]
    nets = {k: gn.GraspNet(gn.MODELS / f) for k, f in MODELS.items() if any(f"-{k}-" in v for v in variants)}

    rig = open_rig("sim", scene=a.scene, seed=a.seed)
    w = rig.world
    loose = [w.model.body(b).name for b in range(w.model.nbody)
             if w.model.body_jntnum[b] > 0 and w.model.jnt_type[w.model.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE]
    if a.rot:
        rotate_objects(w, loose, a.rot)
    w.settle(1.0)
    T = rig.T_base_overhead()
    sk = Skills(rig.arm, rig.cameras["overhead"], T, None, wrist=rig.cameras["wrist"], poses=poses.load(include_sim_handover=True))
    sk.go_pose("park")
    w.settle(0.3)
    T_flange_wrist = invert(rig.arm.flange_pose()) @ rig.cameras["wrist"].true_pose()  # eval only: a perfect hand-eye result
    snap = Snapshot(w)
    frame, masks, names = rig.cameras["overhead"].read_segmented(names=True)
    wm = WorldModel()
    segs, kept, kmask = [], [], {}
    for m_, n_ in zip(masks, names):
        s = segment_of(frame, T, m_, name=n_, with_crop=False)
        if s is not None:
            segs.append(s)
            kept.append(n_)
            kmask[n_] = m_
    ids = wm.observe(segs, "gt", frame=frame)
    pts = {n_: track_points(wm.get(k), frame, T, wm.frame_seq) for n_, k in zip(kept, ids)}
    allP, allC = gn.frame_points(frame, T)
    targets = a.targets or [n_ for n_ in kept if covered_by(pts[n_], {k: v for k, v in pts.items() if k != n_}) is None]
    print(f"{a.scene} seed={a.seed} rot={a.rot}: targets {targets}", file=sys.stderr, flush=True)
    if a.list:
        print(" ".join(targets))
        return rig.close()
    if a.retry:
        with open(a.out, "a") as out:
            for name in targets:
                for var in variants:
                    snap.restore(sk)
                    rig.cameras["overhead"]._rng = np.random.default_rng(0)  # the same depth noise for every variant's first look
                    rec = retry_trial(rig, sk, T, name, var, nets)
                    rec.update(scene=a.scene, seed=a.seed, rot=a.rot)
                    out.write(json.dumps(rec) + "\n")
                    out.flush()
                    print(name, var, rec["success_at"], rec["tried"], file=sys.stderr, flush=True)
        return rig.close()
    with open(a.out, "a") as out:
        for name in targets:
            P, others = pts[name], {k: v for k, v in pts.items() if k != name}
            for var in variants:
                snap.restore(sk)
                t0, extra_sim = time.perf_counter(), 0.0
                err = None
                try:
                    if var == "geom":
                        src = False
                    else:
                        view_kind, mk, use = var.split("-")
                        everywhere = use.endswith("all")  # "rescoreall": re-rank every candidate, not only near the middle
                        use = use.removesuffix("all")
                        use, weight = use.rstrip("0123456789"), float(use.lstrip("netmrgsco") or gn.NET_WEIGHT)  # "rescore4": weight 4
                        net = nets[mk]
                        if view_kind == "top":
                            v = gn.topdown(allP, allC, P[:, :2].mean(0), gn.view_size(P), obj_pts=P)
                            h = gn.hint(net, v, use)
                        elif view_kind == "pts":
                            allp = np.concatenate([P, *others.values()])
                            v = gn.topdown(allp, None, P[:, :2].mean(0), gn.view_size(P), obj_pts=P)
                            if net.channels != 1:
                                v.rgb = np.full((gn.N, gn.N, 3), 128, np.uint8)
                            h = gn.hint(net, v, use)
                        elif view_kind == "wrist":
                            c = P[:, :2].mean(0)
                            s0 = w.time
                            sk.move_to([c[0], c[1], float(np.percentile(P[:, 2], 80)) + WRIST_ABOVE_M])
                            extra_sim = w.time - s0
                            wf = rig.cameras["wrist"].read()
                            Tw = rig.arm.flange_pose() @ T_flange_wrist
                            WP, WC = gn.frame_points(wf, Tw)
                            keep = WP[:, 2] < 0.10  # the fingers in view are not on the table
                            v = gn.topdown(WP[keep], WC[keep], c, gn.view_size(P), obj_pts=P)
                            h = gn.hint(net, v, use)
                        else:
                            v = CropView(frame, T, kmask[name], float(np.percentile(P[:, 2], 80)))
                            h = crop_hint(net, v, use)
                        src = lambda *_: h  # noqa: E731
                        h.weight = weight
                        if everywhere:
                            h.near = np.inf
                    plan = plan_grasp(P, others, sk.feas, 1, source=src)
                except Exception as e:  # a variant crashing is a result too
                    plan, err = Failure("no_grip"), repr(e)
                plan_s = time.perf_counter() - t0
                rec = dict(scene=a.scene, seed=a.seed, rot=a.rot, target=name, variant=var, plan_s=round(plan_s, 3),
                           wrist_sim_s=round(extra_sim, 2), irregular=any(k in name for k in IRREGULAR), error=err)
                if isinstance(plan, Failure):
                    rec.update(ok=False, reason=plan.reason)
                else:
                    c = plan[0]
                    z0 = w.object_pose(name)[2, 3]
                    s0 = w.time
                    held = sk.grasp(c.point, c.width, c.yaw, open_w=c.open_w)
                    rise = w.object_pose(name)[2, 3] - z0
                    rec.update(ok=bool(rise >= LIFT_M), held=bool(held), rise_m=round(float(rise), 4), grasp_sim_s=round(w.time - s0, 2),
                               point=[round(float(x), 4) for x in c.point], yaw_deg=round(math.degrees(c.yaw), 1), width=round(c.width, 4))
                out.write(json.dumps(rec) + "\n")
                out.flush()
                print(name, var, rec.get("ok"), rec.get("reason", ""), f"{plan_s:.2f}s", err or "", file=sys.stderr, flush=True)
    rig.close()


if __name__ == "__main__":
    main()
