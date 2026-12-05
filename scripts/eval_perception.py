"""Evaluate the YOLOE fast layer against MuJoCo segmentation rendering (ground truth, evaluation only).

    uv run python scripts/eval_perception.py --scene real
    uv run python scripts/eval_perception.py --scene clutter --seed 7 1 2

Per scene and arm pose (park: how the Agent looks; ready: arm in view) one overhead frame goes through
``YoloeFastPerception`` exactly as in the app (noisy depth, calibrated extrinsics). Ground truth is one
mask per loose object from segmentation rendering, located with clean depth and the camera's true pose.
Reports: objects in view (and how many of them the old segmentation-rendering layer put into the world
model: it dropped every top above HELD_Z), detected (mask IoU >= 0.5), false positives (fast-layer segments matching no
object), mean IoU of the detected, xy / top-height error of their located position against the truth's.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from ddc.backend import open_rig
from ddc.geometry import transform_points
from ddc.robot import READY_JOINTS
from ddc.skills import Workspace
from ddc.world import FAST_SCORE, HELD_Z, WorldModel, YoloeFastPerception, segment_of
from ddc.yoloe import YoloeDetector

IOU_HIT = 0.5


def centre(frame, T, mask) -> np.ndarray:
    """Median xy of the mask's depth points: where the object is, independent of the grasp point
    ``locate`` picks (on a tape ring that point can land on either side of the hole)."""
    vs, us = np.nonzero(mask & (frame.depth_m > 0))
    return np.median(transform_points(T, frame.intrinsics.deproject(us, vs, frame.depth_m[vs, us]))[:, :2], axis=0)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum()) / max(int((a | b).sum()), 1)


def evaluate(scene: str, seed: int | None, det: YoloeDetector, verbose: bool) -> list[dict]:
    rig = open_rig("sim", scene=scene, seed=seed)
    rows = []
    try:
        rig.world.settle(0.3)
        cam, T = rig.cameras["overhead"], rig.T_base_overhead()
        T_true = cam.true_pose()
        fp = YoloeFastPerception(WorldModel(), cam, det, T, rig.arm, Workspace())
        for pose_name, q in (("park", np.zeros(6)), ("ready", READY_JOINTS)):
            rig.arm.move_j(q)
            frame, gt_masks, names = cam.read_segmented(names=True)
            cam.noise = False
            clean = cam.read()
            cam.noise = True
            gt, old = [], 0
            for m, n in zip(gt_masks, names):
                s = segment_of(clean, T_true, m, with_crop=False) if m.sum() >= fp.min_area else None
                if s is not None:
                    gt.append((n, m, s.located))
                    old += s.located.top_z < HELD_Z  # the old fast layer dropped tops above HELD_Z (pile tops too)
            t0 = time.monotonic()
            masks = fp.masks(frame.rgb)
            ms = 1000 * (time.monotonic() - t0)
            segs = fp.segments(frame, masks, T)
            pairs = sorted(((iou(s.mask, g[1]), i, j) for i, s in enumerate(segs) for j, g in enumerate(gt)), reverse=True)
            hit_s, hit_g, ious, dxy, dz, dc = set(), set(), [], [], [], []
            for v, i, j in pairs:
                if v < IOU_HIT:
                    break
                if i in hit_s or j in hit_g:
                    continue
                hit_s.add(i), hit_g.add(j), ious.append(v)
                a, b = segs[i].located.position, gt[j][2].position
                dxy.append(float(np.linalg.norm(a[:2] - b[:2]))), dz.append(abs(float(a[2] - b[2])))
                dc.append(float(np.linalg.norm(centre(frame, T, segs[i].mask) - centre(clean, T_true, gt[j][1]))))
                if verbose:
                    print(f"    {gt[j][0]:<22} IoU {v:.2f} mask px {int(segs[i].mask.sum())} vs {int(gt[j][1].sum())}, "
                          f"grasp-point err {1000 * dxy[-1]:.0f} mm, centre err {1000 * dc[-1]:.0f} mm, len {100 * segs[i].located.length:.1f} vs {100 * gt[j][2].length:.1f} cm")
            row = dict(scene=f"{scene}{'' if seed is None else f' seed {seed}'}", pose=pose_name, gt=len(gt), old=old, hit=len(hit_g),
                       fp=len(segs) - len(hit_s), raw=len(masks), iou=float(np.mean(ious)) if ious else 0.0,
                       dxy_med=1000 * float(np.median(dxy)) if dxy else 0.0, dc_med=1000 * float(np.median(dc)) if dc else 0.0,
                       dc_max=1000 * max(dc, default=0.0), dxy_max=1000 * max(dxy, default=0.0),
                       dz_med=1000 * float(np.median(dz)) if dz else 0.0, ms=ms,
                       missed=[gt[j][0] for j in range(len(gt)) if j not in hit_g],
                       false=[tuple(np.round(segs[i].located.position[:2], 2)) for i in range(len(segs)) if i not in hit_s])
            rows.append(row)
            if verbose:
                print(f"  {row['scene']} {pose_name}: missed {row['missed']}; false at {row['false']}", flush=True)
    finally:
        rig.close()
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", choices=["default", "tools", "real", "clutter"], default="real")
    ap.add_argument("--seed", type=int, nargs="*", default=[None])
    ap.add_argument("--score", type=float, default=FAST_SCORE, help="YOLOE score threshold (app default FAST_SCORE)")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    det = YoloeDetector(score_thres=a.score)
    det.infer(np.zeros((720, 1280, 3), np.uint8))  # warm-up: CoreML compiles on the first frame (~5 s)
    rows = [r for s in a.seed for r in evaluate(a.scene, s, det, a.verbose)]
    print("| 场景 | 机械臂 | 视野内物体 | 旧快层(分割渲染)进世界模型 | YOLOE 检出 | 检出率 | 误检 | 平均 IoU | 中心误差中位/最大 mm | 抓取点误差中位/最大 mm | 顶面高差中位 mm | YOLOE 每帧 ms |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['scene']} | {r['pose']} | {r['gt']} | {r['old']} | {r['hit']} | {r['hit'] / max(r['gt'], 1):.0%} | {r['fp']} | {r['iou']:.2f} "
              f"| {r['dc_med']:.1f} / {r['dc_max']:.1f} | {r['dxy_med']:.1f} / {r['dxy_max']:.1f} | {r['dz_med']:.1f} | {r['ms']:.0f} |")


if __name__ == "__main__":
    main()
