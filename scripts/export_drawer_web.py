"""Export the r1c1 MuJoCo replay and bundle the offline viewer (see docs/drawers.md)."""

import argparse
import base64
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from drawer_physics_check import add_r1c1_opening_options, check_drawer, r1c1_opening, r1c1_tab_offset


DRAWER = "r1c1"
GRIPPER = ("gripper_base", "gripper_link1", "gripper_link2")
HERE = Path(__file__).resolve().parent
PHASES = ("approach", "engage", "pull", "release", "open_end", "pick", "handover", "retreat", "close", "close_end")
ARUCO_SIZE = 0.011  # visual only, in metres


def capture(revision, output, opening, force_n, tab_offset, open_close_only, locate_tab):
    import mujoco as mj
    import numpy as np
    import trimesh

    from ddc.drawers import SIM_OPEN_MIN_RATIO, SIM_OPEN_OVERRUN_MAX, DrawerBox
    from ddc.sim.drawer_plan import Planner

    box = DrawerBox()
    planner = Planner(box, r1c1_tab_offset=tab_offset)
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

    try:
        with TemporaryDirectory(prefix="ddc-drawer-web-") as scratch:
            report = check_drawer(planner, DRAWER, Path(scratch), opening=opening, force_n=force_n,
                                  trace_grasp=True, capture=observe, open_close_only=open_close_only,
                                  locate_tab=locate_tab)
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
        geom_ids = {model.mesh(name).id: name for name in GRIPPER}
        gripper = {geom_ids[mesh]: i for i, mesh in enumerate(model.geom_dataid)
                   if model.geom_type[i] == mj.mjtGeom.mjGEOM_MESH and mesh in geom_ids}
        if set(gripper) != set(GRIPPER):
            raise RuntimeError("missing PiPER-X gripper geoms")
        moving = dict(gripper)
        for name in ("wrist_camera_body", "red_block"):
            g = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, name)
            if g >= 0:
                moving[name] = g
        dynamic = set(moving.values())

        scene = trimesh.Scene()
        for group in ("cabinet", "drawer", "table", "gripper", "payload"):
            scene.graph.update(frame_to=group, matrix=np.eye(4))
        rest = mj.MjData(model)
        mj.mj_kinematics(model, rest)
        origin = rest.xpos[drawer].copy()
        for i in range(model.ngeom):
            name = model.geom(i).name
            body = model.body(model.geom_bodyid[i]).name
            if i in gripper.values():
                group = "gripper"
                mesh_id = model.geom_dataid[i]
                name = model.mesh(mesh_id).name
                v, nv = model.mesh_vertadr[mesh_id], model.mesh_vertnum[mesh_id]
                f, nf = model.mesh_faceadr[mesh_id], model.mesh_facenum[mesh_id]
                mesh = trimesh.Trimesh(model.mesh_vert[v:v + nv], model.mesh_face[f:f + nf], process=False)
            else:
                if i in dynamic:
                    group = "payload" if name == "red_block" else "gripper"
                elif model.geom_bodyid[i] == drawer:
                    group = "drawer"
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
                    if name == f"{DRAWER}_label":
                        mesh = trimesh.creation.box(extents=(ARUCO_SIZE, ARUCO_SIZE, 2 * size[2]))
                    else:
                        mesh = trimesh.creation.box(extents=2 * size)
                elif kind == mj.mjtGeom.mjGEOM_ELLIPSOID:
                    mesh = trimesh.creation.icosphere(subdivisions=3)
                    mesh.apply_scale(size)
                else:
                    raise ValueError(f"unsupported geom {name}: {kind}")
            rgba = np.rint(model.geom_rgba[i] * 255).astype(np.uint8)
            if name == f"{DRAWER}_label":
                rgba = [0xFF, 0xBE, 0x56, 0xFF]
            mesh.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
                baseColorFactor=rgba, metallicFactor=0, roughnessFactor=0.78,
                alphaMode="BLEND" if rgba[3] < 255 else "OPAQUE"))
            transform = np.eye(4)
            if i not in dynamic:
                transform[:3, :3] = rest.geom_xmat[i].reshape(3, 3)
                transform[:3, 3] = rest.geom_xpos[i]
            scene.add_geometry(mesh, node_name=name, geom_name=name, parent_node_name=group, transform=transform)

        t0 = records[0][0]
        open_end = next(i for i, (_, p, _) in enumerate(records) if p == PHASES.index("open_end"))
        first = report["pull_contact"]["first"]
        last = report["pull_contact"]["last"]
        contact = next((i for i, (time, phase, _) in enumerate(records)
                        if phase == PHASES.index("pull") and first[0] <= round(time, 3) <= last[0]), None) if first else None
        frames = []
        quat = np.empty(4)
        for time, phase, qpos in records:
            rest.qpos[:] = qpos
            mj.mj_kinematics(model, rest)
            parts = []
            for g in moving.values():
                mj.mju_mat2Quat(quat, rest.geom_xmat[g])
                parts.append([*rest.geom_xpos[g], *quat[[1, 2, 3, 0]]])
            frames.append([round(time - t0, 3), phase, round(1000 * qpos[slide], 4),
                           (rest.xpos[drawer] - origin).round(7).tolist(), np.round(parts, 7).tolist()])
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
                       retreat=retreat, retreat_clearance=clearance, tab_detection=report.get("tab_detection"))
        output.with_suffix(".glb").write_bytes(scene.export(file_type="glb"))
        output.with_suffix(".json").write_text(json.dumps(capture, separators=(",", ":")), encoding="utf-8")
        print(f"{revision}: MuJoCo {mj.__version__}, {len(frames)} frames, peak {frames[peak][2]:.4f} mm, "
              f"open end {travel:.4f} mm, close_replayed={close_replayed}, residual={capture['residual']}")


def bundle(new, old, tuned, modules, output, model_license, comparison):
    modules = modules.resolve()
    built = subprocess.run([str(modules / ".bin" / "esbuild"), str(HERE / "drawer_web.js"),
                            "--bundle", "--minify", "--format=iife", "--legal-comments=inline"],
                           env={**os.environ, "NODE_PATH": str(modules)}, check=True, capture_output=True, text=True).stdout
    models = {}
    primary_glb = new.with_suffix(".glb").read_bytes()
    for name, prefix in (("new", new), ("tuned", tuned), ("old", old)):
        models[name] = json.loads(prefix.with_suffix(".json").read_text())
        glb = primary_glb if name == "new" else prefix.with_suffix(".glb").read_bytes()
        if name != "tuned" or glb != primary_glb:
            models[name]["glb"] = base64.b64encode(glb).decode("ascii")
    licenses = "\n\n".join(path.read_text() for path in (modules / "three" / "LICENSE", model_license))
    page = (HERE / "drawer_web.html").read_text(encoding="utf-8")
    comparison_data = base64.b64encode(comparison.read_bytes()).decode("ascii")
    page = (page.replace("<!-- LICENSES -->", f"<!--\n{licenses}-->")
            .replace("/* MODEL_DATA */", json.dumps(models, separators=(",", ":")))
            .replace("<!-- COMPARISON_PNG -->", comparison_data)
            .replace("/* VIEWER_JS */", built.replace("</script", r"<\/script")))
    content = page.encode("utf-8")
    if len(content) > 10_000_000:
        raise ValueError(f"offline HTML exceeds 10 MB: {len(content):,} bytes")
    with output.open("xb") as handle:
        handle.write(content)
    print(f"{output}: {len(content):,} bytes")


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
    else:
        bundle(args.new, args.old, args.tuned, args.modules, args.output, args.model_license, args.comparison)


if __name__ == "__main__":
    main()
