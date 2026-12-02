"""Capture MuJoCo drawer replays and bundle the offline viewer (see docs/drawers.md)."""

import argparse
import base64
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from drawer_physics_check import (
    BOTTOM, CUBES, add_r1c1_opening_options, check_drawer, r1c1_opening, r1c1_tab_offset, run_bottom,
)


DRAWER = "r1c1"
ROBOT_MESHES = ("base_link", *(f"link{i}" for i in range(1, 7)), "flange",
                "gripper_base", "gripper_link1", "gripper_link2")
HERE = Path(__file__).resolve().parent
PHASES = ("approach", "engage", "pull", "release", "open_end", "pick", "handover", "retreat", "close", "close_end",
          "manual_close", "manual_close_end")
ARUCO_SIZE = 0.011  # visual only, in metres


def export_geometry(model, box, drawer_ids, output):
    import mujoco as mj
    import numpy as np
    import trimesh

    mesh_names = {model.mesh(name).id: name for name in ROBOT_MESHES}
    robot_geoms = {i: mesh_names[mesh] for i, mesh in enumerate(model.geom_dataid)
                   if model.geom_type[i] == mj.mjtGeom.mjGEOM_MESH and mesh in mesh_names}
    if set(robot_geoms.values()) != set(ROBOT_MESHES):
        raise RuntimeError("incomplete PiPER-X mesh")
    base = next(i for i, name in robot_geoms.items() if name == "base_link")
    moving = {name: i for i, name in robot_geoms.items() if i != base}
    moving["wrist_camera_body"] = model.geom("wrist_camera_body").id
    payloads = {}
    for did in drawer_ids:
        name = CUBES[did][1]
        g = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, name)
        if g >= 0:
            payloads[name] = g
    moving.update(payloads)
    dynamic = set(moving.values())
    labels = {f"{did}_label" for did in drawer_ids}
    drawer_bodies = {model.body(f"drawer_{did}").id: did for did in drawer_ids}

    scene = trimesh.Scene()
    for group in ("cabinet", "drawer", "table", "payload"):
        scene.graph.update(frame_to=group, matrix=np.eye(4))
    if len(drawer_ids) > 1:
        for did in drawer_ids:
            scene.graph.update(frame_from="drawer", frame_to=did, matrix=np.eye(4))
    robot = trimesh.Scene()
    for group in ("base", "arm"):
        robot.graph.update(frame_to=group, matrix=np.eye(4))
    rest = mj.MjData(model)
    mj.mj_kinematics(model, rest)
    origins = {did: rest.xpos[body].copy() for body, did in drawer_bodies.items()}
    mounting_body = model.geom_bodyid[base]
    mounting = rest.xpos[mounting_body].copy()
    forward = rest.xmat[mounting_body].reshape(3, 3)[:, 0].copy()
    cabinet = rest.xpos[model.body("drawer_box").id].copy()
    table = model.geom("table").id
    table_top = rest.geom_xpos[table, 2] + model.geom_size[table, 2]
    for i in range(model.ngeom):
        name = model.geom(i).name
        body_id = model.geom_bodyid[i]
        body = model.body(body_id).name
        if i in robot_geoms:
            group = "base" if i == base else "arm"
            mesh_id = model.geom_dataid[i]
            name = robot_geoms[i]
            v, nv = model.mesh_vertadr[mesh_id], model.mesh_vertnum[mesh_id]
            f, nf = model.mesh_faceadr[mesh_id], model.mesh_facenum[mesh_id]
            mesh = trimesh.Trimesh(model.mesh_vert[v:v + nv], model.mesh_face[f:f + nf], process=False)
        else:
            if i in dynamic:
                group = "payload" if name in payloads else "arm"
            elif body_id in drawer_bodies:
                group = "drawer" if len(drawer_ids) == 1 else drawer_bodies[body_id]
            elif body == "drawer_box" or body.startswith("drawer_"):
                group = "cabinet"
            elif name == "table":
                group = "table"
                name = "table_surface"
            else:
                continue
            size = model.geom_size[i]
            kind = model.geom_type[i]
            if kind == mj.mjtGeom.mjGEOM_BOX:
                mesh = trimesh.creation.box(extents=(ARUCO_SIZE, ARUCO_SIZE, 2 * size[2]) if name in labels else 2 * size)
            elif kind == mj.mjtGeom.mjGEOM_ELLIPSOID:
                mesh = trimesh.creation.icosphere(subdivisions=3)
                mesh.apply_scale(size)
            else:
                raise ValueError(f"unsupported geom {name}: {kind}")
        rgba = np.rint(model.geom_rgba[i] * 255).astype(np.uint8)
        if name in labels:
            rgba = [0xFF, 0xBE, 0x56, 0xFF]
        mesh.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
            baseColorFactor=rgba, metallicFactor=0, roughnessFactor=0.78,
            alphaMode="BLEND" if rgba[3] < 255 else "OPAQUE"))
        transform = np.eye(4)
        if i not in dynamic:
            transform[:3, :3] = rest.geom_xmat[i].reshape(3, 3)
            transform[:3, 3] = rest.geom_xpos[i]
        if i == base:
            footprint = np.ptp(trimesh.transform_points(mesh.vertices, transform), axis=0)
        target_scene = robot if group in ("base", "arm") else scene
        target_scene.add_geometry(mesh, node_name=name, geom_name=name, parent_node_name=group, transform=transform)

    output.with_suffix(".glb").write_bytes(scene.export(file_type="glb"))
    output.with_suffix(".arm.glb").write_bytes(robot.export(file_type="glb"))
    mounting_info = dict(center=mounting.tolist(), forward=forward.tolist(), cabinet=cabinet.tolist(),
                         cabinet_width=box.width, table_top=table_top, footprint=footprint.tolist(),
                         front_bottom_z=origins[drawer_ids[0]][2])
    return moving, rest, origins, mounting_info


def mesh_poses(model, rest, qpos, moving):
    import mujoco as mj
    import numpy as np

    rest.qpos[:] = qpos
    mj.mj_kinematics(model, rest)
    quat = np.empty(4)
    result = []
    for g in moving.values():
        mj.mju_mat2Quat(quat, rest.geom_xmat[g])
        result.append([*rest.geom_xpos[g], *quat[[1, 2, 3, 0]]])
    return np.round(result, 7).tolist()


def capture(revision, output, opening, force_n, tab_offset, open_close_only, locate_tab):
    import mujoco as mj
    import numpy as np

    from ddc.drawers import SIM_OPEN_MIN_RATIO, SIM_OPEN_OVERRUN_MAX, DrawerBox
    from ddc.sim.drawer_plan import Planner

    box = DrawerBox()
    planner = Planner(box, tab_offsets={DRAWER: tab_offset} if tab_offset is not None else {})
    records = []
    model = None
    steps = 0
    peak_record = None
    slide = None

    def observe(world, phase):
        nonlocal model, steps, peak_record, slide
        if model is None:
            model = world.model
            slide = model.joint(f"drawer_{DRAWER}").qposadr[0]
        phase = PHASES.index(phase)
        record = None
        if steps % 20 == 0 or records[-1][1] != phase:
            record = (world.time, phase, world.data.qpos.copy())
            records.append(record)
        if phase <= PHASES.index("open_end") and (peak_record is None or world.data.qpos[slide] > peak_record[2][slide]):
            peak_record = record or (world.time, phase, world.data.qpos.copy())
        steps += 1  # 500 Hz simulation -> 25 Hz playback, plus exact phase boundaries and peak

    # Without RGB-D, allow the archived SU-117 checker to provide the comparison replay.
    localization = {"locate_tab": True} if locate_tab else {}
    try:
        with TemporaryDirectory(prefix="ddc-drawer-web-") as scratch:
            report = check_drawer(planner, DRAWER, Path(scratch), opening=opening, force_n=force_n,
                                  trace_grasp=True, capture=observe, open_close_only=open_close_only,
                                  **localization)
    finally:
        planner.world.close()
    if not records:
        raise RuntimeError(f"{revision}: {report['reason']}")
    if not any(r is peak_record for r in records):
        records.append(peak_record)
        records.sort(key=lambda r: r[0])
    if not report.get("open_replayed") or not report.get("close_replayed"):
        print(f"{revision}: incomplete open/close: {report['reason']}")
    if report.get("motion_trace", {}).get("label_clearance_mm", 0) <= 0:
        raise RuntimeError(f"{revision}: finger sweep does not clear the reserved label lane")
    if model is not None:
        drawer = model.body(f"drawer_{DRAWER}").id
        peak = next(i for i, r in enumerate(records) if r is peak_record)
        moving, rest, origins, mounting_info = export_geometry(model, box, (DRAWER,), output)
        origin = origins[DRAWER]

        t0 = records[0][0]
        open_end = next(i for i, (_, p, _) in enumerate(records) if p == PHASES.index("open_end"))
        first = report["pull_contact"]["first"]
        last = report["pull_contact"]["last"]
        contact = next((i for i, (time, phase, _) in enumerate(records)
                        if phase == PHASES.index("pull") and first[0] <= round(time, 3) <= last[0]), None) if first else None
        frames = []
        for time, phase, qpos in records:
            parts = mesh_poses(model, rest, qpos, moving)
            frames.append([round(time - t0, 3), phase, round(1000 * qpos[slide], 4),
                           (rest.xpos[drawer] - origin).round(7).tolist(), parts])
        limits = [1000 * box.max_pull * SIM_OPEN_MIN_RATIO, 1000 * (box.max_pull + SIM_OPEN_OVERRUN_MAX)]
        travel = report["pulled_mm"]
        clearance = report["motion_trace"].get("wrist_retreat_clearance", {})
        retreat = None
        if clearance:
            closest = clearance["cube"]["time_s"]
            retreat = min((i for i, (_, phase, _) in enumerate(records) if PHASES[phase] == "retreat"),
                          key=lambda i: abs(records[i][0] - closest))
        close_replayed = report.get("close_replayed", False)
        capture = dict(revision=revision, mujoco=mj.__version__, target=origin.tolist(),
                       pinch=contact, peak=peak, open_end=open_end, frames=frames, travel=round(travel, 4),
                       limits=np.round(limits, 3).tolist(), passed=report["open_verified"],
                       close_replayed=close_replayed, residual=report.get("residual_mm"),
                       closed=report.get("close_verified", False),
                       pitch=report["pitch_deg"], yaw=report["yaw_deg"],
                       opening="tab" if tab_offset is not None else "hook" if opening["hook_lift"] else "pinch",
                       approach_mm=report["open_approach_mm"], phases=PHASES, animated=list(moving),
                       retreat=retreat, retreat_clearance=clearance, tab_detection=report.get("tab_detection"),
                       mounting=mounting_info)
        output.with_suffix(".json").write_text(json.dumps(capture, separators=(",", ":")), encoding="utf-8")
        print(f"{revision}: MuJoCo {mj.__version__}, {len(frames)} frames, peak {frames[peak][2]:.4f} mm, "
              f"open end {travel:.4f} mm, close_replayed={close_replayed}, residual={capture['residual']}")


def bundle(new, old, tuned, modules, output, model_license, comparison):
    models = {}
    primary_glb = new.with_suffix(".glb").read_bytes()
    arm_glb = new.with_suffix(".arm.glb").read_bytes()
    for name, prefix in (("new", new), ("tuned", tuned), ("old", old)):
        models[name] = json.loads(prefix.with_suffix(".json").read_text())
        glb = primary_glb if name == "new" else prefix.with_suffix(".glb").read_bytes()
        if name != "tuned" or glb != primary_glb:
            models[name]["glb"] = base64.b64encode(glb).decode("ascii")
        if name != "new" and prefix.with_suffix(".arm.glb").read_bytes() != arm_glb:
            raise ValueError(f"{name}: PiPER-X geometry differs from the primary replay")
    models["new"]["armGlb"] = base64.b64encode(arm_glb).decode("ascii")
    figure = f"""<figure class="comparison">
      <figcaption class="muted">形状对照：比赛视频 00:52.2、图集 02、SU-110 静态渲染。</figcaption>
      <img alt="比赛视频、参考商品侧视和 SU-110 仿真斜片并排对照"
           src="data:image/png;base64,{base64.b64encode(comparison.read_bytes()).decode('ascii')}">
    </figure>"""
    write_page(models, modules, output, model_license, figure)


def write_page(models, modules, output, model_license, comparison=""):
    modules = modules.resolve()
    built = subprocess.run([str(modules / ".bin" / "esbuild"), str(HERE / "drawer_web.js"),
                            "--bundle", "--minify", "--format=iife", "--legal-comments=inline"],
                           env={**os.environ, "NODE_PATH": str(modules)}, check=True, capture_output=True, text=True).stdout
    licenses = "\n\n".join(path.read_text() for path in (modules / "three" / "LICENSE", model_license))
    page = (HERE / "drawer_web.html").read_text(encoding="utf-8")
    page = (page.replace("<!-- LICENSES -->", f"<!--\n{licenses}-->")
            .replace("/* MODEL_DATA */", json.dumps(models, separators=(",", ":")))
            .replace("<!-- COMPARISON -->", comparison)
            .replace("/* VIEWER_JS */", built.replace("</script", r"<\/script")))
    content = page.encode("utf-8")
    if len(content) > 15_000_000:
        raise ValueError(f"offline HTML exceeds 15 MB: {len(content):,} bytes")
    with output.open("xb") as handle:
        handle.write(content)
    print(f"{output}: {len(content):,} bytes")


def capture_bottom(out, modules, model_license, *, partial=False, manual_r1c2=False, middle_only=False):
    import mujoco as mj

    from ddc.drawers import DrawerBox

    box = DrawerBox()
    drawers = ("r1c2",) if middle_only else BOTTOM
    model = None
    records = []
    steps = 0

    def record(world, did, phase):
        nonlocal model, steps
        model = world.model
        phase = PHASES.index(phase)
        # 12.5 samples per simulated second = 25 per video second at 2×, plus stage boundaries.
        if steps % 40 == 0 or records[-1][1:3] != (did, phase):
            records.append((world.time, did, phase, world.data.qpos.copy()))
        steps += 1

    with TemporaryDirectory(prefix="ddc-bottom-web-") as scratch:
        results = run_bottom(box, drawers, Path(scratch), continuous=True, capture=record, manual_r1c2=manual_r1c2)
    (out / "replay-physics.json").write_text(
        json.dumps({"mujoco": mj.__version__, "continuous": not middle_only,
                    "manual_r1c2": manual_r1c2, "results": results}, indent=2, ensure_ascii=False) + "\n")
    write_bottom_reference(results, out / "仿真参考，不能直接给真机回放.json", box)
    passed = tuple(r["drawer"] for r in results if r["status"] == "pass")
    if not passed or (passed != drawers and not partial):
        raise RuntimeError("requested replay did not pass; see replay-physics.json")
    if passed != drawers:
        records = [row for row in records if row[1] in passed]
        results = [r for r in results if r["status"] == "pass"]
        revision, stem = f"部分验证 · {' → '.join(passed)}", "drawer-partial"
    elif middle_only:
        revision, stem = "r1c2 单格 · 人工关（仿真）", "drawer-r1c2-manual"
    elif manual_r1c2:
        revision, stem = "底排三格 · r1c2 人工关（仿真）", "drawer-bottom-manual"
    else:
        revision, stem = "底排三格 · 连续整链", "drawer-bottom"

    prefix = out / "bottom"
    moving, rest, _, mounting = export_geometry(model, box, BOTTOM, prefix)
    slides = [model.joint(f"drawer_{did}").qposadr[0] for did in BOTTOM]
    first = records[0][0]
    frames = []
    for time, did, phase, qpos in records:
        offsets = [-round(float(qpos[s]), 7) for s in slides]
        frames.append([round(time - first, 3), phase, -1000 * offsets[BOTTOM.index(did)], offsets,
                       mesh_poses(model, rest, qpos, moving), did])
    cells = {r["drawer"]: {"start": next(i for i, f in enumerate(frames) if f[-1] == r["drawer"]),
                            "travel": r["pulled_mm"], "residual": r["residual_mm"],
                            "manual": r.get("close_mode") == "simulated_manual"}
             for r in results}
    replay = dict(revision=revision, mujoco=mj.__version__, opening="tab", mounting=mounting,
                  phases=PHASES, animated=list(moving), frames=frames, cells=cells, drawer_ids=BOTTOM,
                  glb=base64.b64encode(prefix.with_suffix(".glb").read_bytes()).decode("ascii"),
                  armGlb=base64.b64encode(prefix.with_suffix(".arm.glb").read_bytes()).decode("ascii"))
    write_page({"new": replay}, modules, out / f"{stem}.html", model_license)
    video(model, rest, records, slides, results, out / f"{stem}.mp4")


def video(model, rest, records, slides, results, output):
    from bisect import bisect_right

    import cv2
    import mujoco as mj

    width, height, fps = 960, 540, 25
    speed = 2
    camera = mj.MjvCamera()
    camera.lookat[:] = (.24, 0., .15)
    camera.distance, camera.azimuth, camera.elevation = .99, 315, -27
    names = ("Approach", "Grip tab", "Pull", "Release tab", "Open verified", "Pick cube",
             "Handover", "Clear handover area", "Push front panel", "Close verified",
             "Operator closes (simulated)", "Operator close verified (sim)")
    times = [row[0] for row in records]
    start, end = times[0], times[-1]
    by_drawer = {r["drawer"]: r for r in results}
    args = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo", "-pixel_format", "rgb24",
            "-video_size", f"{width}x{height}", "-framerate", str(fps), "-i", "pipe:0",
            "-an", "-c:v", "libx264", "-threads", "2", "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(output)]
    with mj.Renderer(model, height, width) as renderer, subprocess.Popen(args, stdin=subprocess.PIPE) as encoder:
        for i in range(round(((end - start) / speed + 2) * fps)):
            time = min(end, start + i * speed / fps)
            _, did, phase, qpos = records[bisect_right(times, time) - 1]
            rest.qpos[:] = qpos
            mj.mj_forward(model, rest)
            renderer.update_scene(rest, camera)
            frame = renderer.render()
            cv2.rectangle(frame, (0, 0), (width, 56), (23, 32, 40), -1)
            cv2.rectangle(frame, (0, height - 38), (width, height), (23, 32, 40), -1)
            cv2.putText(frame, f"DDC 2026  |  SIMULATION ONLY  |  {time - start:05.2f} s  |  {speed}x",
                        (16, 21), cv2.FONT_HERSHEY_SIMPLEX, .52, (171, 224, 227), 1, cv2.LINE_AA)
            travel = qpos[slides[BOTTOM.index(did)]] * 1000
            report = by_drawer[did]
            opened = f"{report['pulled_mm']:.2f}" if phase >= PHASES.index("open_end") else f"{travel:.2f} (live)"
            residual = f"{report['residual_mm']:.2f}" if PHASES[phase] in ("close_end", "manual_close_end") else "--"
            cv2.putText(frame, f"{did}  |  {names[phase]}  |  Pull: {opened} mm  |  Closed residual: {residual} mm",
                        (16, 45), cv2.FONT_HERSHEY_SIMPLEX, .59, (245, 245, 245), 1, cv2.LINE_AA)
            finished = [
                f"{r['drawer']}{' (manual)' if r.get('close_mode') == 'simulated_manual' else ''}: "
                f"{r['pulled_mm']:.2f} / {r['residual_mm']:.2f} mm"
                for r in results if time >= r["end_s"]
            ]
            scope = "r1c2 closes by operator (simulated)  |  " if any(
                r.get("close_mode") == "simulated_manual" for r in results) else ""
            footer = ("Verified pull / closed residual: " + "   |   ".join(finished)
                      if finished else scope + " -> ".join(by_drawer))
            cv2.putText(frame, footer, (16, height - 13), cv2.FONT_HERSHEY_SIMPLEX, .51, (222, 237, 240), 1, cv2.LINE_AA)
            encoder.stdin.write(frame.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("ffmpeg could not encode the recorded replay")


def write_bottom_reference(results, output, box):
    from math import degrees

    warning = "仿真参考，不能直接给真机回放"
    output.write_text(json.dumps({"警告": warning, "frame": "arm base: +X toward closed cabinet, +Z up",
                                  "orientation": "TCP rotation matrix; columns are local XYZ axes in base frame",
                                  "drawer_box_front_mm": round(1000 * box.x_front, 3),
                                  "handle_from_vertical_deg": round(degrees(box.handle_angle), 3),
                                  "cells": {r["drawer"]: r["reference"] for r in results if r["status"] == "pass"}},
                                 indent=2, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    record = commands.add_parser("capture", help="import ddc from PYTHONPATH at the specified source revision")
    record.add_argument("revision")
    record.add_argument("output", type=Path, help="prefix for the GLB and recorded frames")
    add_r1c1_opening_options(record)
    build = commands.add_parser("bundle", help="embed the GLBs, frames and viewer in one new HTML file")
    for arg in ("new", "old", "modules", "output", "model_license"):
        build.add_argument(arg, type=Path)
    build.add_argument("--comparison", required=True, type=Path, help="PNG comparison to embed in the viewer")
    build.add_argument("--tuned", required=True, type=Path, help="prefix for the alternate replay")
    tools = commands.add_parser("tools", help="bundle captured tool trials in one offline 3D HTML file")
    tools.add_argument("archive", type=Path, help="JSON array of captured tool trial clips")
    tools.add_argument("output", type=Path, help="new standalone HTML file")
    bottom = commands.add_parser("bottom", help="run the continuous bottom row and export an offline HTML, MP4 and reference poses")
    bottom.add_argument("--partial", action="store_true", help="export only the verified continuous prefix if a drawer fails")
    bottom.add_argument("--manual-r1c2", action="store_true", help="model operator closure for r1c2 after handover")
    bottom.add_argument("--middle-only", action="store_true", help="record the r1c2 manual case independently")
    for arg in ("out", "modules", "model_license"):
        bottom.add_argument(arg, type=Path)
    args = parser.parse_args()
    if args.command == "capture":
        try:
            tab_offset = r1c1_tab_offset(args)
        except ValueError as err:
            parser.error(str(err))
        capture(args.revision, args.output, r1c1_opening(args), args.force_n, tab_offset,
                args.open_close_only, args.locate_tab)
    elif args.command == "tools":
        from tool_grasp_web import write_page

        write_page(json.loads(args.archive.read_text(encoding="utf-8")), args.output)
    elif args.command == "bottom":
        if args.middle_only and not args.manual_r1c2:
            parser.error("--middle-only requires --manual-r1c2")
        capture_bottom(args.out, args.modules, args.model_license, partial=args.partial,
                       manual_r1c2=args.manual_r1c2, middle_only=args.middle_only)
    else:
        bundle(args.new, args.old, args.tuned, args.modules, args.output, args.model_license, args.comparison)


if __name__ == "__main__":
    main()
