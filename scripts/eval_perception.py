"""Evaluate the fast layers (YOLOE, geometry) against MuJoCo segmentation rendering (ground truth, evaluation only).

    uv run python scripts/eval_perception.py --scene real
    uv run python scripts/eval_perception.py --scene clutter --seed 7 1 2

Per scene and arm pose (park: how the Agent looks; ready: arm in view) one overhead frame goes through
``YoloeFastPerception`` and ``GeometryFastPerception`` exactly as in the app (noisy depth, calibrated extrinsics). Ground truth is one
mask per loose object from segmentation rendering, located with clean depth and the camera's true pose.
Reports: objects in view (and how many of them the old segmentation-rendering layer put into the world
model: it dropped every top above HELD_Z), detected (mask IoU >= 0.5), false positives (fast-layer segments matching no
object), mean IoU of the detected, xy / top-height error of their located position against the truth's, and
the time per frame (geometry: a full segmentation; a step with nothing changed is in the stability run).

Stability (``--stability``): each layer steps in its world model at park, through a round of arm poses over the
bench and back at park; reports which objects in view at the start are still in the world model at the end
(matched by xy to the truth) and the mean step time with the arm still.

``--close-up``: 抓前近景复检 before / after. Per detected object, the Agent's ``_close_up`` (wrist camera ~19 cm over
it, YOLOE only) exactly as before a grasp, with the global view from ``--overview`` (wrist: the scan pose; overhead:
arm parked); grasp-point (located position) and centre error of each look against the truth from the same view
(segmentation rendering, clean depth, true camera pose). ``--overview wrist`` also works without ``--close-up``: the table then rates the wrist camera at the scan pose.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from ddc import poses
from ddc.agent import LLM, Agent
from ddc.backend import open_rig
from ddc.geometry import transform_points
from ddc.occupancy import arm_line, base_xyz, fit_plane
from ddc.robot import READY_JOINTS
from ddc.skills import Skills, Workspace
from ddc.geomperception import GeometryFastPerception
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


def layers(rig, cam, T, det) -> dict:
    return {"yoloe": YoloeFastPerception(WorldModel(), cam, det, T, rig.arm, Workspace()),
            "geometry": GeometryFastPerception(WorldModel(), cam, det, T, rig.arm, Workspace())}


def evaluate(scene: str, seed: int | None, det: YoloeDetector, verbose: bool, overview: str = "overhead") -> list[dict]:
    rig = open_rig("sim", scene=scene, seed=seed)
    rows = []
    try:
        rig.world.settle(0.3)
        wrist = overview == "wrist"
        cam, T_cam = (rig.cameras["wrist"], rig.T_base_wrist()) if wrist else (rig.cameras["overhead"], rig.T_base_overhead())
        fps = layers(rig, cam, T_cam, det)
        looks = (("scan", np.array(poses.SIM_DEFAULTS["scan"])),) if wrist else (("park", np.zeros(6)), ("ready", READY_JOINTS))
        for pose_name, q in looks:
            rig.arm.move_j(q)
            T_true = cam.true_pose()
            T = T_cam() if callable(T_cam) else T_cam
            frame, gt_masks, names = cam.read_segmented(names=True)
            cam.noise = False
            clean = cam.read()
            cam.noise = True
            gt, old = [], 0
            for m, n in zip(gt_masks, names):
                s = segment_of(clean, T_true, m, with_crop=False) if m.sum() >= fps["yoloe"].min_area else None
                if s is not None:
                    gt.append((n, m, s.located))
                    old += s.located.top_z < HELD_Z  # the old fast layer dropped tops above HELD_Z (pile tops too)
            for layer, fp in fps.items():
                t0 = time.monotonic()
                if layer == "yoloe":
                    masks = fp.masks(frame.rgb)
                    segs = fp.segments(frame, masks, T)  # timed with the segments, like geometry's full step
                else:
                    fp.plane = fp.plane if fp.plane is not None else fit_plane(base_xyz(frame, T, 2).reshape(-1, 3))
                    segs = fp.instances(frame, T, arm_line(rig.arm))[0]
                    masks = segs
                ms = 1000 * (time.monotonic() - t0)
                rows.append(score(f"{scene}{'' if seed is None else f' seed {seed}'}", pose_name, layer, frame, T, clean, T_true, gt, old,
                                  segs, len(masks), ms, verbose))
    finally:
        rig.close()
    return rows


def score(scene, pose_name, layer, frame, T, clean, T_true, gt, old, segs, raw, ms, verbose) -> dict:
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
            print(f"    [{layer}] {gt[j][0]:<22} IoU {v:.2f} mask px {int(segs[i].mask.sum())} vs {int(gt[j][1].sum())}, "
                  f"grasp-point err {1000 * dxy[-1]:.0f} mm, centre err {1000 * dc[-1]:.0f} mm, len {100 * segs[i].located.length:.1f} vs {100 * gt[j][2].length:.1f} cm")
    row = dict(scene=scene, pose=pose_name, layer=layer, gt=len(gt), old=old, hit=len(hit_g),
               fp=len(segs) - len(hit_s), raw=raw, iou=float(np.mean(ious)) if ious else 0.0,
               dxy_med=1000 * float(np.median(dxy)) if dxy else 0.0, dc_med=1000 * float(np.median(dc)) if dc else 0.0,
               dc_max=1000 * max(dc, default=0.0), dxy_max=1000 * max(dxy, default=0.0),
               dz_med=1000 * float(np.median(dz)) if dz else 0.0, ms=ms,
               missed=[gt[j][0] for j in range(len(gt)) if j not in hit_g],
               false=[tuple(np.round(segs[i].located.position[:2], 2)) for i in range(len(segs)) if i not in hit_s])
    if verbose:
        print(f"  {scene} {pose_name} [{layer}]: missed {row['missed']}; false at {row['false']}", flush=True)
    return row


# ready, then swung left and right at ready height (TCP 0.15 m up): over the bench without knocking the clutter piles
STABILITY_POSES = [READY_JOINTS, np.r_[0.6, READY_JOINTS[1:]], np.r_[-0.6, READY_JOINTS[1:]]]


def stability(scene: str, seed: int | None, det: YoloeDetector) -> list[dict]:
    """Objects in view at park, a round of arm poses with a step at each, back at park: who is still there."""
    rig = open_rig("sim", scene=scene, seed=seed)
    rows = []
    try:
        rig.world.settle(0.3)
        cam, T = rig.cameras["overhead"], rig.T_base_overhead()
        rig.arm.move_j(np.zeros(6))
        cam.noise = False
        _, gt_masks, names = cam.read_segmented(names=True)
        cam.noise = True
        truth = {n: s.located.position for n, m in zip(names, gt_masks)
                 if m.sum() >= 50 and (s := segment_of(cam.read(), cam.true_pose(), m, with_crop=False)) is not None}
        fps = layers(rig, cam, T, det)
        start = {}
        for k, fp in fps.items():
            fp.step()
            start[k] = set(fp.world.tracks)
        for q in STABILITY_POSES:
            rig.arm.move_j(q)
            for fp in fps.values():
                fp.step()
        rig.arm.move_j(np.zeros(6))
        still = {}
        for k, fp in fps.items():
            for _ in range(5):  # let a geometry layer's pending misses settle (MISS_LIMIT changed steps)
                fp.step()
            times = []
            for _ in range(5):
                fp.step()
                times.append(fp.seconds)
            still[k] = times
        reads = []
        for _ in range(5):
            t0 = time.monotonic()
            cam.read()
            reads.append(time.monotonic() - t0)
        for k, fp in fps.items():
            def found(objs):
                return {n for n, p in truth.items() if any(np.linalg.norm(t.position[:2] - p[:2]) < 0.04 for t in objs)}
            at_start = found([fp.world.tracks[i] for i in start[k]])
            at_end = found(fp.world.objects())
            rows.append(dict(scene=f"{scene}{'' if seed is None else f' seed {seed}'}", layer=k, truth=len(truth), start=len(at_start),
                             end=len(at_end), kept=len(start[k] & {t.id for t in fp.world.objects()}), n_obj=len(fp.world.objects()), n_start=len(start[k]), lost=sorted(at_start - at_end), absent=sorted(set(truth) - at_end), gone=sum(not t.present for t in fp.world.tracks.values()),
                             ms=1000 * float(np.mean(still[k])), read_ms=1000 * float(np.mean(reads))))
    finally:
        rig.close()
    return rows


def evaluate_close_up(scene: str, seed: int | None, det: YoloeDetector, overview: str, verbose: bool) -> dict:
    """Grasp-point / centre error of every detected object from the global view and after the close-up look."""
    rig = open_rig("sim", scene=scene, seed=seed)
    try:
        rig.world.settle(0.3)
        wrist = overview == "wrist"
        view, T = (rig.cameras["wrist"], rig.T_base_wrist()) if wrist else (rig.cameras["overhead"], rig.T_base_overhead())
        skills = Skills(rig.arm, view, T, det, wrist=rig.cameras["wrist"], poses=poses.load(), T_base_wrist=rig.T_base_wrist())
        agent = Agent(skills, LLM("http://llm.invalid/v1", "k", "m"))  # never asked: only its close-up step runs
        agent.fast = YoloeFastPerception(agent.world, view, det, T, rig.arm, skills.ws)
        agent.scan_pose = "scan" if wrist else None
        skills.go_pose(agent.scan_pose or "park")
        frame, gt_masks, names = view.read_segmented(names=True)
        view.noise = False
        clean = view.read()
        view.noise = True
        T_true = view.true_pose()
        agent.fast.step()
        far = {t.id: (t.located.position.copy(), agent._points(t)) for t in agent.world.objects()}
        out = {"scene": f"{scene}{'' if seed is None else f' seed {seed}'}", "overview": overview, "far": [], "close": [], "far_c": [],
               "close_c": [], "n": 0, "found": 0}
        for t in agent.world.objects():
            j = max(range(len(gt_masks)), key=lambda j: iou(t.mask, gt_masks[j]), default=None)
            if j is None or iou(t.mask, gt_masks[j]) < IOU_HIT or (g := segment_of(clean, T_true, gt_masks[j], with_crop=False)) is None:
                continue
            # Each look against the truth from the same view (segmentation, clean depth, true pose): the grasp point a
            # mask gives depends on the view (a tape ring's inside point, the far end of a tilted view).
            out["n"] += 1
            pos, pts = far[t.id]
            agent._close_up(t)
            hit = t.id in agent._close
            out["found"] += hit
            truth = [(g.located.position, centre(clean, T_true, gt_masks[j]))]
            if hit:  # the close-up's own truth: the object's segmentation in the close-up frame, clean depth, true pose
                wrist = rig.cameras["wrist"]
                wrist.noise = False
                cf, cm, cn = wrist.read_segmented(names=True)
                wrist.noise = True
                Tw = wrist.true_pose()
                m = cm[cn.index(names[j])] if names[j] in cn else None
                cg = None if m is None else segment_of(cf, Tw, m, with_crop=False)
                if cg is None:
                    hit = False
                else:
                    truth.append((cg.located.position, centre(cf, Tw, m)))
            close, close_pts = (t.located.position, agent._close[t.id][1]) if hit else (pos, pts)
            for k, a, P, (tp, tc) in (("far", pos, pts, truth[0]), ("close", close, close_pts, truth[-1])):
                out[k].append(float(np.linalg.norm(a[:2] - tp[:2])))
                out[k + "_c"].append(float(np.linalg.norm(np.median(P[:, :2], axis=0) - tc)))
            if verbose:
                print(f"    {names[j]:<22} grasp point {1000 * out['far'][-1]:.0f} -> {1000 * out['close'][-1]:.0f} mm, "
                      f"centre {1000 * out['far_c'][-1]:.0f} -> {1000 * out['close_c'][-1]:.0f} mm{'' if hit else ' (close-up missed it)'}", flush=True)
        return out
    finally:
        rig.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", choices=["default", "tools", "real", "clutter"], default="real")
    ap.add_argument("--seed", type=int, nargs="*", default=[None])
    ap.add_argument("--score", type=float, default=FAST_SCORE, help="YOLOE score threshold (app default FAST_SCORE)")
    ap.add_argument("--stability", action="store_true", help="also the arm-round stability run per scene")
    ap.add_argument("--overview", choices=["overhead", "wrist"], default="overhead", help="global view: overhead camera or wrist camera at the scan pose")
    ap.add_argument("--close-up", action="store_true", help="grasp-point error before / after the close-up look (抓前近景复检)")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    det = YoloeDetector(score_thres=a.score)
    det.infer(np.zeros((720, 1280, 3), np.uint8))  # warm-up: CoreML compiles on the first frame (~5 s)
    if a.close_up:
        rows = [evaluate_close_up(a.scene, s, det, a.overview, a.verbose) for s in a.seed]
        print("| 场景 | 全局视角 | 检出物体 | 近景找回 | 抓取点误差 远景→近景 中位/最大 mm | 中心误差 远景→近景 中位/最大 mm |")
        print("|---|---|---|---|---|---|")
        for r in rows:
            mm = lambda k: f"{1000 * np.median(r[k]):.1f} / {1000 * max(r[k]):.1f}" if r[k] else "-"
            print(f"| {r['scene']} | {r['overview']} | {r['n']} | {r['found']} | {mm('far')} → {mm('close')} | {mm('far_c')} → {mm('close_c')} |")
        return
    rows = [r for s in a.seed for r in evaluate(a.scene, s, det, a.verbose, a.overview)]
    print("| 场景 | 机械臂 | 快层 | 视野内物体 | 旧快层(分割渲染)进世界模型 | 检出 | 检出率 | 误检 | 平均 IoU | 中心误差中位/最大 mm | 抓取点误差中位/最大 mm | 顶面高差中位 mm | 每帧 ms |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['scene']} | {r['pose']} | {r['layer']} | {r['gt']} | {r['old']} | {r['hit']} | {r['hit'] / max(r['gt'], 1):.0%} | {r['fp']} | {r['iou']:.2f} "
              f"| {r['dc_med']:.1f} / {r['dc_max']:.1f} | {r['dxy_med']:.1f} / {r['dxy_max']:.1f} | {r['dz_med']:.1f} | {r['ms']:.0f} |")
    if a.stability:
        st = [r for s in a.seed for r in stability(a.scene, s, det)]
        print()
        print("| 场景 | 快层 | 视野内物体 | 开局在世界模型 | 动一圈回 park 后还在 | 丢了 | 最后不在世界模型里 | 开局物体编号仍在 | 最后世界模型物体数 | gone 记录 | 静止每步 ms（含读相机 ms） |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in st:
            print(f"| {r['scene']} | {r['layer']} | {r['truth']} | {r['start']} | {r['end']} | {', '.join(r['lost']) or '-'} | {', '.join(r['absent']) or '-'} | {r['kept']}/{r['n_start']} | {r['n_obj']} | {r['gone']} | {r['ms']:.1f}（{r['read_ms']:.1f}） |")


if __name__ == "__main__":
    main()
