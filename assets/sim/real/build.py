"""Rebuild the ``--scene real`` assets in this directory from the downloaded originals.

    uv sync --extra sim --extra assets   # build-time only, not runtime deps
    uv run python assets/sim/real/build.py <download-dir>

<download-dir> holds the untouched originals listed in each object's SOURCE.md:
  037_scissors/google_16k/, 043_phillips_screwdriver/google_16k/   (YCB google_16k tarballs, extracted)
  0c200a38985140589da0ebcb99426eaf.glb, c3d42b5b89d141b3b33c29bc34b44717.glb   (Objaverse)
  ycb/<id>/google_16k/, gso/<name>/   (``--scene clutter`` scans, see CLUTTER_SCANS; GSO zips from
                                       fuel.gazebosim.org, extracted)
Object names after <download-dir> rebuild only those objects.
Self-built objects (tapes, solder spool, tweezers, RDK X5 box) are generated here from
``ddc.sim.dimensions``. Output frame for every object: metres, bounding box centred at the origin,
long axis +x with the handle end toward -x, thin axis +z.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import coacd
import fast_simplification
import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree

from ddc.sim.dimensions import tool_m

OUT = Path(__file__).resolve().parent


# -- output --------------------------------------------------------------------------------------
def write_obj(path: Path, v: np.ndarray, f: np.ndarray, uv: np.ndarray | None = None, fuv: np.ndarray | None = None) -> None:
    """``fuv``: per-face UV indices when they differ from the vertex indices (MuJoCo keeps them apart)."""
    lines = [f"v {x:.5f} {y:.5f} {z:.5f}" for x, y, z in v]
    if uv is not None:
        lines += [f"vt {a:.4f} {b:.4f}" for a, b in uv]
        ft = f if fuv is None else fuv
        lines += [f"f {a}/{ta} {b}/{tb} {c}/{tc}" for (a, b, c), (ta, tb, tc) in zip(f + 1, ft + 1)]
    else:
        lines += [f"f {a} {b} {c}" for a, b, c in f + 1]
    path.write_text("\n".join(lines) + "\n")


def write_collision(d: Path, v: np.ndarray, f: np.ndarray, max_hulls: int, threshold: float = 0.04) -> int:
    parts = coacd.run_coacd(coacd.Mesh(v, f), threshold=threshold, max_convex_hull=max_hulls, seed=1)
    for old in d.glob("collision_*.obj"):
        old.unlink()
    for i, (pv, pf) in enumerate(parts):
        write_obj(d / f"collision_{i}.obj", pv, pf)
    return len(parts)


# -- source meshes -------------------------------------------------------------------------------
def align(meshes: list[trimesh.Trimesh], size: tuple[float, float, float] | None) -> None:
    """In place: principal axes -> x (long), y, z (thin); wider half toward -x; scale to ``size``."""
    v = np.vstack([m.vertices for m in meshes])
    c = v.mean(0)
    _, vecs = np.linalg.eigh(np.cov((v - c).T))
    R = vecs[:, ::-1].T  # rows: longest, middle, thinnest
    if np.linalg.det(R) < 0:
        R[2] *= -1
    p = (v - c) @ R.T
    if np.ptp(p[p[:, 0] > 0, 1]) > np.ptp(p[p[:, 0] < 0, 1]):  # handle end (wider) to -x
        R[:2] *= -1
    p = (v - c) @ R.T
    lo, hi = p.min(0), p.max(0)
    scale = np.ones(3) if size is None else np.asarray(size) / (hi - lo)
    for m in meshes:
        m.vertices = ((m.vertices - c) @ R.T - (lo + hi) / 2) * scale


def decimate(m: trimesh.Trimesh, faces: int) -> trimesh.Trimesh:
    if len(m.faces) <= faces:
        return m
    v, f = fast_simplification.simplify(m.vertices, m.faces, target_reduction=1 - faces / len(m.faces))
    return trimesh.Trimesh(v, f)


def objaverse_pliers(name: str, glb: Path, size, faces: int) -> None:
    """Sketchfab/Objaverse pliers: per-material flat colours. Blue (2,131,207) parts = handle."""
    scene = trimesh.load(glb)
    handle, metal = [], []
    for node in scene.graph.nodes_geometry:
        T, gname = scene.graph[node]
        g = scene.geometry[gname].copy()
        g.apply_transform(T)
        rgba = np.asarray(g.visual.material.baseColorFactor)
        (handle if rgba[2] > 150 and rgba[0] < 50 else metal).append(trimesh.Trimesh(g.vertices, g.faces))
    h, m = trimesh.util.concatenate(handle), trimesh.util.concatenate(metal)
    align([h, m], size)
    total = len(h.faces) + len(m.faces)
    h, m = decimate(h, faces * len(h.faces) // total), decimate(m, faces * len(m.faces) // total)
    d = OUT / name
    d.mkdir(exist_ok=True)
    write_obj(d / "handle.obj", h.vertices, h.faces)
    write_obj(d / "metal.obj", m.vertices, m.faces)
    both = trimesh.util.concatenate([h, m])
    print(name, "faces", len(both.faces), "extent mm", np.round(both.extents * 1000, 1),
          "hulls", write_collision(d, both.vertices, both.faces, 12))


def ycb(name: str, src: Path, tex_px: int = 1024) -> None:
    m = trimesh.load(src / "textured.obj", process=False)
    uv = np.asarray(m.visual.uv)
    align([m], None)
    d = OUT / name
    d.mkdir(exist_ok=True)
    write_obj(d / "visual.obj", m.vertices, m.faces, uv)
    Image.open(src / "texture_map.png").convert("RGB").resize((tex_px, tex_px), Image.LANCZOS).save(d / "texture.png", optimize=True)
    print(name, "faces", len(m.faces), "extent mm", np.round(m.extents * 1000, 1),
          "hulls", write_collision(d, m.vertices, m.faces, 16))


# -- self-built ----------------------------------------------------------------------------------
def ring(r_in: float, r_out: float, h: float, n: int = 72):
    """Closed hollow cylinder (annulus prism) with separate vertices per face set: sharp rims."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    cs = np.c_[np.cos(a), np.sin(a)]
    vs, fs = [], []

    def quad_strip(p0, p1, flip):
        base = sum(len(x) for x in vs)
        vs.append(np.vstack([p0, p1]))
        for i in range(n):
            j = (i + 1) % n
            q = (base + i, base + j, base + n + j, base + n + i)
            fs.extend([(q[0], q[1], q[2]), (q[0], q[2], q[3])] if not flip else [(q[0], q[2], q[1]), (q[0], q[3], q[2])])

    lo, hi = np.full((n, 1), -h / 2), np.full((n, 1), h / 2)
    quad_strip(np.c_[cs * r_out, lo], np.c_[cs * r_out, hi], False)  # outer wall
    quad_strip(np.c_[cs * r_in, lo], np.c_[cs * r_in, hi], True)  # inner wall
    quad_strip(np.c_[cs * r_out, hi], np.c_[cs * r_in, hi], False)  # top
    quad_strip(np.c_[cs * r_out, lo], np.c_[cs * r_in, lo], True)  # bottom
    return np.vstack(vs), np.array(fs)


def tape(name: str) -> None:
    outer, inner, thick = (tool_m(name, k) for k in ("outer_diameter", "inner_diameter", "thickness"))
    d = OUT / name
    d.mkdir(exist_ok=True)
    core = 0.0025  # light plastic core visible inside the roll (video frames)
    write_obj(d / "roll.obj", *ring(inner / 2 + core, outer / 2, thick))
    write_obj(d / "core.obj", *ring(inner / 2, inner / 2 + core + 0.0002, thick + 0.0006))


def solder_spool() -> None:
    flange, coil, height, core = (tool_m("solder_spool", k) for k in ("flange_diameter", "coil_diameter", "height", "core_diameter"))
    d = OUT / "solder_spool"
    d.mkdir(exist_ok=True)
    fh = 0.004
    v, f = ring(core / 2, flange / 2, fh)
    top, bot = v + [0, 0, height / 2 - fh / 2], v - [0, 0, height / 2 - fh / 2]
    write_obj(d / "flanges.obj", np.vstack([top, bot]), np.vstack([f, f + len(v)]))
    # Wound wire: outer wall with UVs so a stripe texture shows the turns.
    n, rows = 96, 2
    a = np.linspace(0, 2 * np.pi, n + 1)
    zs = np.linspace(-height / 2 + fh, height / 2 - fh, rows)
    V = np.array([[coil / 2 * math.cos(t), coil / 2 * math.sin(t), z] for z in zs for t in a])
    UV = np.array([[t / (2 * np.pi), r / (rows - 1)] for r in range(rows) for t in a])
    F = np.array([(i, i + 1, i + n + 2) for i in range(n)] + [(i, i + n + 2, i + n + 1) for i in range(n)])
    write_obj(d / "coil.obj", V, F, UV)
    tex = np.zeros((64, 256, 3), np.uint8)
    rng = np.random.default_rng(3)
    for y in range(64):  # one row per wire turn: bright crest, dark grooves
        tex[y] = (95 + 70 * math.sin(math.pi * (y % 4) / 4) + rng.integers(-12, 12)) * np.array([1.0, 1.0, 1.02])
    Image.fromarray(np.clip(tex, 0, 255).astype(np.uint8)).save(d / "texture.png", optimize=True)
    write_obj(d / "hub.obj", *ring(core / 2 - 0.004, core / 2, height))
    # Printed sticker on the top flange (generic text, no brand), planar UVs.
    R = flange / 2 - 0.002
    v, f = ring(core / 2 + 0.001, R, 0.0003)
    v = v + [0, 0, height / 2 + 0.0002]
    write_obj(d / "label.obj", v, f, np.c_[v[:, 0] / (2 * R) + 0.5, 0.5 - v[:, 1] / (2 * R)])
    px = 512
    img = Image.new("RGB", (px, px), (30, 90, 170))
    g = ImageDraw.Draw(img)
    g.ellipse((150, 150, px - 150, px - 150), fill=(235, 235, 230))
    font = _font(46)
    g.text((px / 2, 95), "SOLDER WIRE", font=font, fill=(255, 255, 255), anchor="mm")
    g.text((px / 2, px - 95), "Sn63Pb37  0.8mm", font=_font(40), fill=(255, 220, 60), anchor="mm")
    img.save(d / "label.png", optimize=True)


def _font(size: int):
    try:
        return ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", size)
    except OSError:
        return ImageFont.load_default()


def prism(outline: np.ndarray, z0: float, z1: float):
    """Convex 2D outline extruded from z0 to z1."""
    x, y = outline.T
    if np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y) < 0:
        outline = outline[::-1]
    n = len(outline)
    v = np.vstack([np.c_[outline, np.full(n, z0)], np.c_[outline, np.full(n, z1)]])
    f = [(0, i + 1, i) for i in range(1, n - 1)] + [(n, n + i, n + i + 1) for i in range(1, n - 1)]
    for i in range(n):
        j = (i + 1) % n
        f += [(i, j, n + j), (i, n + j, n + i)]
    return v, np.array(f)


def tweezers() -> None:
    length, width, thick = (tool_m("tweezers", k) for k in ("length", "max_width", "thickness"))
    d = OUT / "tweezers"
    d.mkdir(exist_ok=True)
    L, W, t = length / 2, width / 2, thick / 2
    vs, fs = [], []
    for s in (1, -1):  # two legs: 1.5 mm wide at the tip, 4 mm at the back, tips nearly touching
        v, f = prism(np.array([[-L, s * W], [-L, s * (W - 0.004)], [L, s * 0.0006], [L, s * 0.0021]]), -t, t)
        fs.append(f + sum(len(x) for x in vs))
        vs.append(v)
    v, f = prism(np.array([[-L, -W], [-L + 0.012, -W], [-L + 0.012, W], [-L, W]]), -t, t)  # joined back end
    fs.append(f + sum(len(x) for x in vs))
    vs.append(v)
    write_obj(d / "visual.obj", np.vstack(vs), np.vstack(fs))


def rdk_box() -> None:
    """Black retail box: an approximation of the RDK X5 box in the venue photo, not artwork from it."""
    L, W, H = (tool_m("rdk_x5_box", k) for k in ("length", "width", "height"))
    d = OUT / "rdk_x5_box"
    d.mkdir(exist_ok=True)
    px = 1024
    img = Image.new("RGB", (px, px), (18, 18, 20))
    g = ImageDraw.Draw(img)
    top = (0, 0, px, px // 2)  # atlas: top face upper half, sides lower half
    for i in range(240):  # orange-to-red diagonal band on the right of the lid
        c = (240 - i // 3, 150 - i // 2, 40)
        g.line([(px - 420 + i, 0), (px - 620 + i, px // 2)], fill=c, width=2)
    g.rectangle((40, 40, 300, 130), fill=(235, 235, 230))  # barcode sticker
    for x in range(55, 285, 7):
        g.rectangle((x, 60, x + (3 if x % 3 else 1), 115), fill=(20, 20, 20))
    font = _font(150)
    g.text((330, 330), "RDK X5", font=font, fill=(240, 240, 240), anchor="lm")
    g.rectangle((0, px // 2, px, px), fill=(22, 22, 24))
    g.text((40, px * 3 // 4), "RDK X5", font=font, fill=(200, 200, 200), anchor="lm")
    img.save(d / "texture.png", optimize=True)
    write_obj(d / "visual.obj", *_atlas_box(L, W, H))


def _atlas_box(L: float, W: float, H: float):
    """Cube with per-face UVs (u along x/y, v up): the lid uses the upper atlas half, sides the lower."""
    x, y, z = L / 2, W / 2, H / 2
    faces = {  # corner order CCW seen from outside
        "top": ([(-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z)], True),
        "bottom": ([(-x, y, -z), (x, y, -z), (x, -y, -z), (-x, -y, -z)], False),
        "front": ([(x, -y, -z), (x, y, -z), (x, y, z), (x, -y, z)], False),
        "back": ([(-x, y, -z), (-x, -y, -z), (-x, -y, z), (-x, y, z)], False),
        "left": ([(-x, -y, -z), (x, -y, -z), (x, -y, z), (-x, -y, z)], False),
        "right": ([(x, y, -z), (-x, y, -z), (-x, y, z), (x, y, z)], False),
    }
    V, UV, F = [], [], []
    for corners, lid in faces.values():
        b = len(V)
        V += corners
        # OBJ vt v counts from the image bottom (MuJoCo 3.17, checked by rendering): the lid takes the
        # upper half, readable from above; sides the lower half, upright.
        UV += [(0, 0.5), (1, 0.5), (1, 1), (0, 1)] if lid else [(0, 0), (1, 0), (1, 0.5), (0, 0.5)]
        F += [(b, b + 1, b + 2), (b, b + 2, b + 3)]
    return np.array(V), np.array(F), np.array(UV, float)


# -- clutter scene -------------------------------------------------------------------------------
# name -> (source dir under <download-dir>, target faces, texture px, max convex hulls)
CLUTTER_SCANS = {
    "mug": ("ycb/025_mug/google_16k", 6000, 1024, 8),
    "marker": ("ycb/040_large_marker/google_16k", 3000, 512, 3),
    "flat_screwdriver": ("ycb/044_flat_screwdriver/google_16k", 4000, 512, 5),
    "adjustable_wrench": ("ycb/042_adjustable_wrench/google_16k", 4000, 512, 6),
    "gelatin_box": ("ycb/009_gelatin_box/google_16k", 3000, 1024, 2),
    "potted_meat_can": ("ycb/010_potted_meat_can/google_16k", 5000, 1024, 3),
    "banana": ("ycb/011_banana/google_16k", 4000, 512, 4),
    "apple": ("ycb/013_apple/google_16k", 4000, 512, 2),
    "rubiks_cube": ("ycb/077_rubiks_cube/google_16k", 3000, 512, 2),
    "medium_clamp": ("ycb/050_medium_clamp/google_16k", 4000, 512, 6),
    "sugar_box": ("ycb/004_sugar_box/google_16k", 3000, 1024, 2),
    "usb_stick": ("gso/Kingston_DT4000MR_G2_Management_Ready_USB_64GB", 3000, 512, 2),
    "mouse": ("gso/Razer_Taipan_White_Ambidextrous_Gaming_Mouse", 8000, 1024, 8),
    "green_tape": ("gso/3M_Vinyl_Tape_Green_1_x_36_yd", 4000, 512, 8),
    "pencil_case": ("gso/Wishbone_Pencil_Case", 5000, 1024, 3),
}


def decimate_uv(m: trimesh.Trimesh, faces: int):
    """Quadric decimation that keeps the texture: every corner of a new face takes the UV of the
    nearest point on the original surface, sampled slightly inside the face so seams stay sharp."""
    v, f = fast_simplification.simplify(m.vertices, m.faces, target_reduction=max(0.0, 1 - faces / len(m.faces)))
    corners = v[f]  # (n, 3, 3)
    pts = (0.85 * corners + 0.15 * corners.mean(1, keepdims=True)).reshape(-1, 3)
    k = 6  # nearest original faces by centroid, then the exact closest of those (no rtree needed)
    _, cand = cKDTree(m.triangles_center).query(pts, k=k)
    near = trimesh.triangles.closest_point(m.triangles[cand.ravel()], np.repeat(pts, k, 0))
    best = np.linalg.norm(near - np.repeat(pts, k, 0), axis=1).reshape(-1, k).argmin(1)
    tri = cand[np.arange(len(pts)), best]
    bary = trimesh.triangles.points_to_barycentric(m.triangles[tri], near.reshape(-1, k, 3)[np.arange(len(pts)), best])
    uv = np.einsum("ij,ijk->ik", np.clip(np.nan_to_num(bary, nan=1 / 3), 0, 1), np.asarray(m.visual.uv)[m.faces[tri]])
    return v, f, uv, np.arange(len(uv)).reshape(-1, 3)


def scan(name: str, src: Path, faces: int, tex_px: int, hulls: int) -> None:
    """YCB / GSO textured scan kept in its upright source frame (both are z-up, metres), bounding box
    centred at the origin, decimated to ``faces`` with the texture preserved."""
    obj = src / "textured.obj" if (src / "textured.obj").exists() else src / "meshes" / "model.obj"
    tex = src / "texture_map.png" if (src / "texture_map.png").exists() else src / "materials" / "textures" / "texture.png"
    m = trimesh.load(obj, process=False)
    m.vertices -= m.bounds.mean(0)
    v, f, uv, fuv = decimate_uv(m, faces)
    d = OUT / name
    d.mkdir(exist_ok=True)
    write_obj(d / "visual.obj", v, f, uv, fuv)
    Image.open(tex).convert("RGB").resize((tex_px, tex_px), Image.LANCZOS).save(d / "texture.png", optimize=True)
    print(name, "faces", len(f), "extent mm", np.round(np.ptp(v, 0) * 1000, 1),
          "hulls", write_collision(d, v, f, hulls, threshold=0.05))


def notebook() -> None:
    """A5 hard-cover notebook, self-built: dark blue cover with a white label and an elastic band."""
    L, W, H = 0.210, 0.148, 0.012
    d = OUT / "notebook"
    d.mkdir(exist_ok=True)
    px = 1024
    img = Image.new("RGB", (px, px), (28, 46, 92))
    g = ImageDraw.Draw(img)
    g.rectangle((px * 0.18, px * 0.12, px * 0.62, px * 0.24), fill=(236, 233, 222))  # label (lid: upper half)
    g.text((px * 0.40, px * 0.18), "NOTES", font=_font(70), fill=(40, 40, 40), anchor="mm")
    g.rectangle((px * 0.88, 0, px * 0.905, px // 2), fill=(15, 15, 18))  # elastic band
    g.rectangle((0, px // 2, px, px), fill=(240, 238, 230))  # page block on the sides
    for yy in range(px // 2 + 6, px, 6):
        g.line([(0, yy), (px, yy)], fill=(214, 212, 205))
    img.save(d / "texture.png", optimize=True)
    write_obj(d / "visual.obj", *_atlas_box(L, W, H))
    write_obj(d / "collision_0.obj", *_atlas_box(L, W, H)[:2])


def usb_cable() -> None:
    """Self-built USB cable: a 4 mm black tube along a loose planar S-curve with a little sag, a plug
    at each end. Rigid (one body); collision is one thin box per segment."""
    d = OUT / "usb_cable"
    d.mkdir(exist_ok=True)
    t = np.linspace(0, 1, 60)
    path = np.c_[0.30 * (t - 0.5), 0.07 * np.sin(2.6 * np.pi * t) + 0.02 * np.sin(7 * np.pi * t),
                 0.004 * np.sin(5 * np.pi * t)]
    r, n = 0.002, 10
    V, F = [], []
    for i, p in enumerate(path):
        tan = path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)]
        tan /= np.linalg.norm(tan)
        side = np.cross(tan, [0, 0, 1])
        side /= np.linalg.norm(side)
        up = np.cross(side, tan)
        for a in np.linspace(0, 2 * np.pi, n, endpoint=False):
            V.append(p + r * (np.cos(a) * side + np.sin(a) * up))
    for i in range(len(path) - 1):
        for k in range(n):
            a, b = i * n + k, i * n + (k + 1) % n
            F += [(a, b, b + n), (a, b + n, a + n)]
    V, F = np.array(V), np.array(F)
    parts = [(V, F)]
    for end, length in ((0, 0.018), (-1, 0.012)):  # USB-A at one end, USB-C at the other
        tan = path[end] - path[end + (1 if end == 0 else -1)]
        tan /= np.linalg.norm(tan)
        bv, bf, _ = _atlas_box(length, 0.012 if end == 0 else 0.008, 0.0045)
        yaw = math.atan2(tan[1], tan[0])
        Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
        parts.append((bv @ Rz.T + path[end] + tan * length / 2, bf))
    v = np.vstack([p[0] for p in parts])
    f = np.vstack([p[1] + sum(len(q[0]) for q in parts[:i]) for i, p in enumerate(parts)])
    c = (v.min(0) + v.max(0)) / 2
    write_obj(d / "visual.obj", v - c, f)
    for old in d.glob("collision_*.obj"):
        old.unlink()
    for i in range(0, len(path) - 1, 3):  # one box per 3 tube segments
        a, b = path[i] - c, path[min(i + 3, len(path) - 1)] - c
        seg = b - a
        yaw = math.atan2(seg[1], seg[0])
        bv, bf, _ = _atlas_box(np.hypot(seg[0], seg[1]) + 0.002, 2 * r, 2 * r + abs(seg[2]))
        Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
        write_obj(d / f"collision_{i // 3}.obj", bv @ Rz.T + (a + b) / 2, bf)
    print("usb_cable extent mm", np.round(np.ptp(v, 0) * 1000, 1))


def main(dl: Path, only: list[str]) -> None:
    pliers = lambda name, glb: objaverse_pliers(  # noqa: E731
        name, dl / glb, tuple(tool_m(name, k) for k in ("length", "max_width", "thickness")), 6000)
    builders = {
        "needle_nose_pliers": lambda: pliers("needle_nose_pliers", "0c200a38985140589da0ebcb99426eaf.glb"),
        "diagonal_cutters": lambda: pliers("diagonal_cutters", "c3d42b5b89d141b3b33c29bc34b44717.glb"),
        "scissors": lambda: ycb("scissors", dl / "037_scissors" / "google_16k"),
        "phillips_screwdriver": lambda: ycb("phillips_screwdriver", dl / "043_phillips_screwdriver" / "google_16k"),
        "red_tape": lambda: tape("red_tape"),
        "black_tape": lambda: tape("black_tape"),
        "solder_spool": solder_spool,
        "tweezers": tweezers,
        "rdk_x5_box": rdk_box,
        **{name: (lambda name=name, a=a: scan(name, dl / a[0], *a[1:])) for name, a in CLUTTER_SCANS.items()},
        "notebook": notebook,
        "usb_cable": usb_cable,
    }
    for name in only or builders:
        builders[name]()


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
