"""The agent's pick loop in the sim, geometry vs the grasp network as the retry after a miss (opt-in).

As ``Agent.pick``: up to 3 attempts; the first plans with geometry only (the network only when geometry
has no feasible grip), after a miss the arm parks, looks again and plans with ``planning.candidate_source``
(the network's grips first), taking the first grip that is not ``same_grip`` as a tried one. Success = the
object rose >= 3 cm (sim ground truth: evaluation only). Ground-truth segmentation masks stand in for the
fast layer so both variants see the same objects; every variant's first look gets the same depth noise.
Variants: "geom" and "net" (DDC_GRASP_NET set to grasp_net.DEFAULT_MODEL unless already set). docs/grasp-net.md has the results (the earlier
first-choice comparison of views, weights and uses ran with this script at 9f05eac).

    PYTHONPATH=src python scripts/grasp_net_eval.py --scene real --rot 0 --out results.jsonl [--targets ...]
    PYTHONPATH=src python scripts/grasp_net_eval.py --summary results*.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time

import os

import mujoco
import numpy as np

from ddc import grasp_net, planning, poses
from ddc.backend import open_rig
from ddc.planning import Failure, covered_by, plan_grasp, same_grip, track_points
from ddc.skills import Skills
from ddc.world import WorldModel, segment_of

LIFT_M = 0.03
IRREGULAR = ("pliers", "cutters", "scissors", "tweezers", "screwdriver", "wrench", "clamp", "cable", "banana")
VARIANTS = ("geom", "net")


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


class Snapshot:
    def __init__(self, world):
        d = world.data
        self.world, self.state = world, (d.time, d.qpos.copy(), d.qvel.copy(), d.ctrl.copy(), d.act.copy())

    def restore(self, sk: Skills) -> None:
        d = self.world.data
        d.time, d.qpos[:], d.qvel[:], d.ctrl[:], d.act[:] = self.state[0], *(x.copy() for x in self.state[1:])
        mujoco.mj_forward(self.world.model, d)
        sk.holding = False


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


def trial(rig, sk, T, name, var) -> dict:
    w = rig.world
    tried, plan_s, rec = [], 0.0, dict(target=name, variant=var, irregular=any(k in name for k in IRREGULAR), tape="tape" in name)
    s_start = w.time
    for attempt in range(1, 4):
        if attempt > 1:
            sk.go_pose("park")
        _, pts = look(rig, T)
        if name not in pts:
            rec["stop"] = "gone"
            break
        P, others = pts[name], {k: v for k, v in pts.items() if k != name}
        t0 = time.perf_counter()
        net = planning.candidate_source if var == "net" else None
        plan = plan_grasp(P, others, sk.feas, 3 + len(tried), source=net if tried else None)
        if net and not tried and isinstance(plan, Failure) and isinstance(p := plan_grasp(P, others, sk.feas, 3, source=net), list):
            plan = p
        plan_s += time.perf_counter() - t0
        cand = plan if isinstance(plan, Failure) else next((c for c in plan if not any(same_grip(c, q) for q in tried)), None)
        if not hasattr(cand, "point"):
            rec["stop"] = getattr(cand, "reason", "no_untried")
            break
        tried.append(cand)
        z0 = w.object_pose(name)[2, 3]
        held = sk.grasp(cand.point, cand.width, cand.yaw, open_w=cand.open_w)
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
    """Markdown table: success within 1 / 2 / 3 attempts per group, paired against geometry."""
    by: dict = {}
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            by.setdefault((r["scene"], r["seed"], r["rot"], r["target"]), {})[r["variant"]] = r
    full = {k: v for k, v in by.items() if all(x in v for x in VARIANTS)}
    groups = {"all": lambda r: True, "irregular": lambda r: r["irregular"],
              "regular (no tape)": lambda r: not r["irregular"] and not r["tape"], "tapes": lambda r: r["tape"]}
    print(f"{len(full)} objects\n\n| variant | group | within 1 | within 2 | within 3 | paired vs geom | plan s / pick |\n|---|---|---|---|---|---|---|")
    for var in VARIANTS:
        for g, f in groups.items():
            ks = [k for k in full if f(full[k][var])]
            rs = [full[k][var] for k in ks]
            n = max(len(rs), 1)
            within = [f"{sum(1 for r in rs if r['success_at'] and r['success_at'] <= j)}/{len(rs)}" for j in (1, 2, 3)]
            win = sum(1 for k in ks if full[k][var]["success_at"] and not full[k]["geom"]["success_at"])
            loss = sum(1 for k in ks if not full[k][var]["success_at"] and full[k]["geom"]["success_at"])
            print(f"| {var} | {g} | {' | '.join(within)} | {'-' if var == 'geom' else f'+{win} / -{loss}'} | {sum(r['plan_s'] for r in rs) / n:.2f} |")


def main(argv=None):
    if argv is None and len(sys.argv) > 1 and sys.argv[1] == "--summary":
        return summary(sys.argv[2:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", choices=("real", "clutter"), default="real")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--rot", type=float, default=0.0, help="turn every object this many degrees first (real scene)")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    ap.add_argument("--targets", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--list", action="store_true", help="print the targets (not covered) and stop")
    a = ap.parse_args(argv)
    os.environ.setdefault("DDC_GRASP_NET", grasp_net.DEFAULT_MODEL)  # the "net" variant opts in
    rig = open_rig("sim", scene=a.scene, seed=a.seed)
    w = rig.world
    loose = [w.model.body(b).name for b in range(w.model.nbody)
             if w.model.body_jntnum[b] > 0 and w.model.jnt_type[w.model.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE]
    if a.rot:
        rotate_objects(w, loose, a.rot)
    w.settle(1.0)
    T = rig.T_base_overhead()
    sk = Skills(rig.arm, rig.cameras["overhead"], T, None, poses=poses.load(include_sim_handover=True))
    sk.go_pose("park")
    w.settle(0.3)
    snap = Snapshot(w)
    _, pts = look(rig, T)
    targets = a.targets or [n for n, P in pts.items() if covered_by(P, {k: v for k, v in pts.items() if k != n}) is None]
    print(f"{a.scene} seed={a.seed} rot={a.rot}: targets {targets}", file=sys.stderr, flush=True)
    if a.list:
        print(" ".join(targets))
        return rig.close()
    with open(a.out, "a") as out:
        for name in targets:
            for var in a.variants:
                snap.restore(sk)
                rig.cameras["overhead"]._rng = np.random.default_rng(0)  # the same depth noise for every variant's first look
                rec = trial(rig, sk, T, name, var)
                rec.update(scene=a.scene, seed=a.seed, rot=a.rot)
                out.write(json.dumps(rec) + "\n")
                out.flush()
                print(name, var, rec["success_at"], rec["tried"], file=sys.stderr, flush=True)
    rig.close()


if __name__ == "__main__":
    main()
