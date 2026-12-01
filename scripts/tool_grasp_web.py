"""Capture MuJoCo tool-trial poses and bundle them in an offline 3D replay.

`capture_clip(model, records, trial)` uses records of (time, phase, qpos), including a
single actual initial record for a trial rejected before motion. Clip dictionaries can
be archived as a JSON array for `export_drawer_web.py tools ARCHIVE OUTPUT`.
"""

from __future__ import annotations

import base64
import gzip
import html
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
MIN_FRAME_INTERVAL = 0.04  # ~25 Hz, in addition to the endpoints of every recorded phase
ARM_BODIES = {f"link{i}" for i in range(1, 7)} | {"gripper_link1", "gripper_link2"}


def _b64(data):
    return base64.b64encode(data).decode("ascii")


def _pack(array):
    return _b64(array.tobytes())


def _mesh(model, index, resolution):
    import numpy as np

    v, n = model.mesh_vertadr[index], model.mesh_vertnum[index]
    f, m = model.mesh_faceadr[index], model.mesh_facenum[index]
    vertices = model.mesh_vert[v:v + n]
    faces = model.mesh_face[f:f + m]
    if resolution:
        # Cluster the dense vendor STL for display only, leaving critical jaw meshes exact.
        _, mapping, counts = np.unique(np.rint(vertices / resolution).astype(np.int32), axis=0,
                                       return_inverse=True, return_counts=True)
        mapping = mapping.reshape(-1)
        simplified = np.zeros((len(counts), 3))
        np.add.at(simplified, mapping, vertices)
        vertices = simplified / counts[:, None]
        faces = mapping[faces]
        a, b, c = faces.T
        faces = faces[(a != b) & (b != c) & (c != a)]
        faces = faces[np.unique(np.sort(faces, axis=1), axis=0, return_index=True)[1]]
    return [_pack(vertices.astype("<f4", copy=False)), _pack(faces.astype("<u4", copy=False))]


def _sample(records):
    previous_t = float("-inf")
    for i, (t, phase, qpos) in enumerate(records):
        if (i == 0 or i + 1 == len(records) or t - previous_t >= MIN_FRAME_INTERVAL - 1e-9
                or records[i - 1][1] != phase or records[i + 1][1] != phase):
            yield t, phase, qpos
            previous_t = t


def _json_value(value):
    # Optional metrics may contain NumPy scalars or arrays.
    return value.tolist()


def capture_clip(model, records, trial, *, clutter=False):
    """Return a JSON-serializable clip with world body poses and body-local geoms."""
    import mujoco as mj
    import numpy as np

    if not records:
        raise ValueError("tool replay requires at least one recorded qpos")
    data = mj.MjData(model)
    bodies = {}
    meshes = []
    mesh_indices = {}
    types = {int(getattr(mj.mjtGeom, f"mjGEOM_{kind.upper()}")): kind
             for kind in ("box", "cylinder", "ellipsoid", "sphere", "capsule", "mesh")}
    for g in range(model.ngeom):
        geom = model.geom(g)
        body_id = int(model.geom_bodyid[g])
        body_name = model.body(body_id).name
        kind = types.get(int(model.geom_type[g]))
        mesh_id = int(model.geom_dataid[g]) if kind == "mesh" else None
        mesh_name = model.mesh(mesh_id).name if mesh_id is not None else ""
        name = geom.name or mesh_name
        if name.startswith("payload_") or body_name.startswith("payload_"):
            group = "payload"
        elif body_name in ARM_BODIES or mesh_name == "base_link" or name == "wrist_camera_body":
            group = "arm"
        elif name == "table":
            group = "table"
        elif body_name == "drawer_box":
            group = "cabinet"
        elif body_name.startswith("drawer_"):
            group = "drawer"
        elif clutter:
            group = "scene"
        else:
            continue
        if clutter and model.geom_type[g] == mj.mjtGeom.mjGEOM_PLANE:
            kind = "plane"
        if kind is None:
            raise ValueError(f"unsupported tool replay geom {name!r}: {model.geom_type[g]}")
        rgba = np.rint(model.geom_rgba[g] * 255).astype(np.uint8).tolist()
        row = dict(name=name, group=group, kind=kind, size=model.geom_size[g].round(7).tolist(), rgba=rgba,
                   pose=np.r_[model.geom_pos[g], model.geom_quat[g]].round(7).tolist())
        if mesh_id is not None:
            if mesh_id not in mesh_indices:
                mesh_indices[mesh_id] = len(meshes)
                resolution = 0.005 if group == "arm" and not mesh_name.startswith("gripper_link") else None
                meshes.append(_mesh(model, mesh_id, resolution))
            row["mesh"] = mesh_indices[mesh_id]
        bodies.setdefault(body_id, dict(name=body_name, geoms=[]))["geoms"].append(row)

    if not any(g["group"] == "payload" for b in bodies.values() for g in b["geoms"]):
        raise ValueError("tool replay model contains no payload_ geoms")

    samples = records if clutter else list(_sample(records))
    body_ids = list(bodies)
    poses = np.empty((len(samples), len(body_ids), 7), dtype="<f4")
    frames = []
    start = samples[0][0]
    for i, (t, phase, qpos) in enumerate(samples):
        data.qpos[:] = qpos
        mj.mj_kinematics(model, data)
        poses[i, :, :3] = data.xpos[body_ids]
        poses[i, :, 3:] = data.xquat[body_ids]
        frames.append([round(float(t - start), 6), str(phase)])

    for body, pose in zip(bodies.values(), poses[0]):
        body["pose"] = pose.astype(float).round(7).tolist()
    moving = np.flatnonzero(np.any(poses != poses[0], axis=(0, 2)))
    motion = poses[:, moving, :]
    encoding = {}
    if clutter:
        # Signed 16-bit absolute coordinates. A tabletop-sized workspace retains
        # sub-millimetre precision; quaternions use the full unit range.
        xyz_scale = max(1., float(np.max(np.abs(motion[:, :, :3]), initial=0.))) / 32767
        scales = np.array([xyz_scale] * 3 + [1 / 32767] * 4)
        motion = np.rint(motion / scales).astype("<i2")
        encoding["motion_scales"] = scales.tolist()
    return {
        **json.loads(json.dumps(trial, default=_json_value)),
        "mujoco": mj.__version__,
        "bodies": list(bodies.values()),
        "meshes": meshes,
        "frames": frames,
        "moving": moving.tolist(),
        **encoding,
        "motion": _pack(motion),
    }


def write_page(clips, output):
    """Embed archived clips in one standalone HTML file; return its path."""
    clips = list(clips)
    if not clips:
        raise ValueError("tool replay archive is empty")
    # The same robot meshes appear in every clip. Keep a single copy in the HTML.
    meshes = {}
    scenes = []
    for clip in clips:
        indices = [meshes.setdefault(tuple(mesh), len(meshes)) for mesh in clip["meshes"]]
        bodies = [{**body, "geoms": [{**geom, "mesh": indices[geom["mesh"]]} if "mesh" in geom else geom
                                     for geom in body["geoms"]]} for body in clip["bodies"]]
        scenes.append({**clip, "bodies": bodies})
        del scenes[-1]["meshes"]
    archive = json.dumps(dict(clips=scenes, meshes=list(meshes)), ensure_ascii=False, separators=(",", ":"),
                         allow_nan=False).encode("utf-8")
    encoded = _b64(gzip.compress(archive, mtime=0))
    license_text = (HERE.parent / "assets" / "sim" / "piper_x" / "LICENSE").read_text(encoding="utf-8")
    content = ((HERE / "tool_grasp_web.html").read_text(encoding="utf-8")
               .replace("<!-- ARCHIVE -->", encoded)
               .replace("<!-- MODEL LICENSE -->", html.escape(license_text))).encode("utf-8")
    if len(content) >= 10_000_000:
        raise ValueError(f"offline tool replay HTML exceeds 10 MB: {len(content):,} bytes; split the archive by scenario")
    output = Path(output)
    with output.open("xb") as handle:
        handle.write(content)
    print(f"{output}: {len(clips)} clips, {len(content):,} bytes")
    return output

