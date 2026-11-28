"""Export the r1c1 MuJoCo replay and bundle the offline viewer (see docs/drawers.md)."""

import argparse
import base64
import json
import os
import subprocess
from pathlib import Path


DRAWER = "r1c1"
GRIPPER = ("gripper_base", "gripper_link1", "gripper_link2")
HERE = Path(__file__).resolve().parent


def capture(revision, output):
    import mujoco as mj
    import numpy as np
    import trimesh

    from ddc.drawers import SIM_OPEN_MIN_RATIO, SIM_OPEN_OVERRUN_MAX, DrawerBox, play_keys
    from ddc.sim.drawer_plan import Planner
    from ddc.sim.scene import SceneConfig, SimObject
    from ddc.sim.world import SimWorld

    box = DrawerBox()
    planner = Planner(box)
    try:
        plan = planner.best(DRAWER)
        if not plan.ok:
            raise RuntimeError(f"{revision} {plan.stage}: {plan.reason}")
        keys = plan.open_keys.round(5)  # same precision as drawer_physics_check.py
        # Reproduce the physical check's payload and starting position, not the commanded animation.
        cube_side = 0.030
        pick, _ = planner.plan_pick(DRAWER, obj_w=cube_side, obj_h=cube_side)
        objects = []
        if pick is not None:
            x, y, z = planner.pick_spot[DRAWER]
            objects.append(SimObject("red_block", "box", (cube_side / 2,) * 3,
                                     (0.85, 0.15, 0.15, 1), (x + box.max_pull, y), z=z))
    finally:
        planner.world.close()

    world = SimWorld(SceneConfig(objects=objects, drawer_box=box, wrist_camera_geom=True))
    try:
        model, data = world.model, world.data
        drawer = model.body(f"drawer_{DRAWER}").id
        slide = model.joint(f"drawer_{DRAWER}").qposadr[0]
        geom_ids = {model.mesh(name).id: name for name in GRIPPER}
        gripper = {geom_ids[mesh]: i for i, mesh in enumerate(model.geom_dataid)
                   if model.geom_type[i] == mj.mjtGeom.mjGEOM_MESH and mesh in geom_ids}
        if set(gripper) != set(GRIPPER):
            raise RuntimeError("missing PiPER-X gripper geoms")

        scene = trimesh.Scene()
        for group in ("cabinet", "drawer", "table", "gripper"):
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
                if model.geom_bodyid[i] == drawer:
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
                    mesh = trimesh.creation.box(extents=2 * size)
                elif kind == mj.mjtGeom.mjGEOM_ELLIPSOID:
                    mesh = trimesh.creation.icosphere(subdivisions=3)
                    mesh.apply_scale(size)
                else:
                    raise ValueError(f"unsupported geom {name}: {kind}")
            rgba = np.rint(model.geom_rgba[i] * 255).astype(np.uint8)
            mesh.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
                baseColorFactor=rgba, metallicFactor=0, roughnessFactor=0.78,
                alphaMode="BLEND" if rgba[3] < 255 else "OPAQUE"))
            transform = np.eye(4)
            if group != "gripper":
                transform[:3, :3] = rest.geom_xmat[i].reshape(3, 3)
                transform[:3, 3] = rest.geom_xpos[i]
            scene.add_geometry(mesh, node_name=name, geom_name=name, parent_node_name=group, transform=transform)

        world.settle(0.3)
        t0 = world.time
        pinch_key = keys[np.flatnonzero(keys[:, 6] == 0)[0], :6]
        grip = model.actuator("gripper").id
        joints = [model.actuator(f"joint{i}").id for i in range(1, 7)]
        records = [(t0, 0, data.qpos.copy())]

        def observe():
            previous = records[-1][1]
            if data.ctrl[grip] == 0:
                phase = 1 if previous < 2 and np.max(np.abs(data.ctrl[joints] - pinch_key)) < 1e-9 else 2
            else:
                phase = 3 if previous >= 2 else 0
            records.append((world.time, phase, data.qpos.copy()))

        world.add_step_hook(observe)
        if not play_keys(world.arm, keys):
            raise RuntimeError(f"{revision}: open-key replay aborted")
        pinch = max(i for i, (_, phase, _) in enumerate(records) if phase == 1)
        # Keep every 20th physics step (25 Hz), exact phase boundaries, and the last sample.
        indices = set(range(0, len(records), 20)) | {len(records) - 1, pinch}
        indices.update(i for i in range(1, len(records)) if records[i][1] != records[i - 1][1])
        frames = []
        quat = np.empty(4)
        for i in sorted(indices):
            time, phase, qpos = records[i]
            rest.qpos[:] = qpos
            mj.mj_kinematics(model, rest)
            parts = []
            for name in GRIPPER:
                g = gripper[name]
                mj.mju_mat2Quat(quat, rest.geom_xmat[g])
                parts.append([*rest.geom_xpos[g], *quat[[1, 2, 3, 0]]])
            frames.append([round(time - t0, 3), phase, round(1000 * qpos[slide], 4),
                           (rest.xpos[drawer] - origin).round(7).tolist(), np.round(parts, 7).tolist()])
        limits = [1000 * box.max_pull * SIM_OPEN_MIN_RATIO, 1000 * (box.max_pull + SIM_OPEN_OVERRUN_MAX)]
        travel = float(1000 * data.qpos[slide])
        capture = dict(revision=revision, mujoco=mj.__version__, target=origin.tolist(),
                       pinch=sorted(indices).index(pinch), frames=frames, travel=round(travel, 4),
                       limits=np.round(limits, 3).tolist(), passed=limits[0] <= travel <= limits[1],
                       pitch=plan.pitch, yaw=plan.yaw,
                       approach_mm=round(1000 * keys[0, 6], 3),
                       pinch_qpos=records[pinch][2].round(7).tolist())
        output.with_suffix(".glb").write_bytes(scene.export(file_type="glb"))
        output.with_suffix(".json").write_text(json.dumps(capture, separators=(",", ":")), encoding="utf-8")
        print(f"{revision}: MuJoCo {mj.__version__}, {len(frames)} frames, pinch {frames[capture['pinch']][0]:.3f} s, "
              f"pitch/yaw {plan.pitch}/{plan.yaw}°, final {travel:.4f} mm, required {limits[0]:g}–{limits[1]:g} mm")
    finally:
        world.close()


def bundle(new, old, modules, output, model_license, comparison):
    modules = modules.resolve()
    built = subprocess.run([str(modules / ".bin" / "esbuild"), str(HERE / "drawer_web.js"),
                            "--bundle", "--minify", "--format=iife", "--legal-comments=inline"],
                           env={**os.environ, "NODE_PATH": str(modules)}, check=True, capture_output=True, text=True).stdout
    models = {}
    for name, prefix in [("new", new), ("old", old)]:
        models[name] = json.loads(prefix.with_suffix(".json").read_text())
        models[name]["glb"] = base64.b64encode(prefix.with_suffix(".glb").read_bytes()).decode("ascii")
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
    build = commands.add_parser("bundle", help="embed both GLBs, frames and viewer in one new HTML file")
    for arg in ("new", "old", "modules", "output", "model_license"):
        build.add_argument(arg, type=Path)
    build.add_argument("--comparison", required=True, type=Path, help="PNG comparison to embed in the viewer")
    args = parser.parse_args()
    if args.command == "capture":
        capture(args.revision, args.output)
    else:
        bundle(args.new, args.old, args.modules, args.output, args.model_license, args.comparison)


if __name__ == "__main__":
    main()
