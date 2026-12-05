"""Tidy-desk assignment demo on the sim clutter desk (Metis special prize, plan preview only: nothing is moved).

    uv run python scripts/arrange_demo.py                      # seed 7, exact vs local SA, overlay to /tmp
    uv run python scripts/arrange_demo.py --solver metis-sa    # + Metis SA (METIS_API_KEY; uses no CIM quota)
    uv run python scripts/arrange_demo.py --solver metis-cim   # + Metis CIM Fast, 1 sample (charges 1 of the quota)

"工具整理到左边、日用品放右边，常用的放近一点". Input stands in for the world model with the sim's true object poses
(an evaluation shortcut: the app itself must take them from the world model, see 团队用语「仿真只模拟硬件」).
Left / right / near are as seen in the overhead image (near = image bottom, the user's side), as the Agent uses them.
"""
from __future__ import annotations

import argparse
import json
import sys

import cv2
import numpy as np

from ddc import arrange
from ddc.backend import open_rig
from ddc.geometry import invert, transform_points
from ddc.sim.scene import clutter_objects
from ddc.skills import MAX_GRASP_WIDTH, Workspace

# name -> (category, frequent). mug: too wide for the gripper; apple: out of reach (seed 7) — the pre-filter drops them.
PICK = {"phillips_screwdriver": ("tool", True), "needle_nose_pliers": ("tool", False), "diagonal_cutters": ("tool", False),
        "black_tape": ("tool", False), "marker": ("daily", True), "rubiks_cube": ("daily", False),
        "mug": ("daily", False), "apple": ("daily", False)}
PREFER = {"tool": "左", "daily": "右"}
# Candidate spots in the base frame (m) and the longest side each holds; two small ones show the size filter.
# +x is image-down (the user's side): the x = 0.34 row is "near".
SPOTS = [((x, y), 0.10 if (x, y) in ((0.24, -0.12), (0.24, 0.12)) else 0.22)
         for x in (0.24, 0.34) for y in (-0.22, -0.12, 0.12, 0.22)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--solver", choices=["metis-sa", "metis-cim"], action="append", default=[],
                    help="also call Metis (needs METIS_API_KEY; metis-cim charges --samples CIM Fast samples)")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--out", default="/tmp/arrange_demo.png")
    a = ap.parse_args(argv)

    rig = open_rig("sim", scene="clutter", seed=a.seed)
    try:
        cam = rig.cameras["overhead"]
        frame = cam.read()
        T_cam_base = invert(cam.true_pose())  # sim truth extrinsics: drawing only
    finally:
        rig.close()
    objs = {o.name: o for o in clutter_objects(a.seed)}  # the settled poses the rig was built from
    K = frame.intrinsics
    px = lambda xy: tuple(int(v) for v in K.project(transform_points(T_cam_base, np.array([[*xy, 0.0]])))[0])
    ws = Workspace()
    items = []
    for n, (name, (cat, freq)) in enumerate(PICK.items()):
        o = objs[name]
        xy = tuple(map(float, o.pose[:2]))
        ext = sorted(2 * np.asarray(o.size[:2]))  # body-frame footprint: a crude stand-in for the mask's
        items.append(arrange.Item(chr(65 + n), name, cat, xy, float(ext[1]), graspable=ext[0] <= MAX_GRASP_WIDTH,
                                  reachable=ws.contains_xy(xy), frequent=freq))
    cx, h = K.cx, frame.rgb.shape[0]
    slots = []
    for n, (xy, cap) in enumerate(SPOTS):
        u, v = px(xy)
        slots.append(arrange.Slot(f"S{n + 1}", xy, "左" if u < cx else "右", cap, ws.contains_xy(xy), near=xy[0] > 0.3))
    p = arrange.problem(items, slots, PREFER)
    q = arrange.build_qubo(p)
    print(f"seed {a.seed}: {len(items)} 件候选 → {len(p.items)} 件 × {len(slots)} 槽，{len(p.pairs)} 个变量；"
          f"剔除 {p.skipped}")
    print(f"QUBO: |Q|max={int(np.abs(q['Q']).max())}  Ising max={arrange.ising_range(q['Q'])}  (限 {arrange.QUBO_MAX})  "
          f"scale={q['scale']}/m  P={q['penalty']}  取整误差≤{q['round_err_m'] * 100:.2f} cm")
    runs = [arrange.solve(p, "exact"), arrange.solve(p, "sa", seed=0)]
    for s in a.solver:
        backend = "sa" if s == "metis-sa" else "cim_fast"  # shortcut: backend names are assumed, see arrange._body
        runs.append(arrange.solve(p, "metis", backend=backend, sample_number=a.samples) | {"solver": s})
    for r in runs:
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, ensure_ascii=False))

    img = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
    cv2.line(img, (int(cx), 0), (int(cx), h), (90, 90, 90), 1)
    for s in slots:
        cv2.circle(img, px(s.xy), 10, (0, 200, 255) if s.near else (255, 160, 0), 2)
        cv2.putText(img, f"{s.id}{'*' if s.near else ''}", np.add(px(s.xy), (12, 4)), 0, 0.4, (255, 255, 255), 1)
    by_id = {it.id: it for it in items}
    for it in items:
        cv2.putText(img, it.id, np.add(px(it.xy), (-4, -8)), 0, 0.5, (0, 255, 0) if it.id not in p.skipped else (0, 0, 255), 2)
    best = runs[0]
    for iid, sid in best["assignment"]:
        cv2.arrowedLine(img, px(by_id[iid].xy), px(next(s.xy for s in slots if s.id == sid)), (0, 255, 0), 2, tipLength=0.08)
    sa = f"{runs[1]['cost']:.3f}" if runs[1]["valid"] else "invalid"
    cv2.putText(img, f"exact cost {best['cost']:.3f}  local SA {sa}  (* = near the user)",
                (8, 18), 0, 0.5, (255, 255, 255), 1)
    cv2.imwrite(a.out, img)
    print(f"叠加图：{a.out}")
    return 0 if all(r["valid"] for r in runs) else 1


if __name__ == "__main__":
    sys.exit(main())
