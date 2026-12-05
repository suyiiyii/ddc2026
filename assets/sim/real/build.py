"""Rebuild the ``--scene real`` assets in this directory from the downloaded originals.

    uv sync --extra sim --extra assets   # build-time only, not runtime deps
    uv run python assets/sim/real/build.py <download-dir>

<download-dir> holds the untouched originals listed in each object's SOURCE.md:
  037_scissors/google_16k/, 043_phillips_screwdriver/google_16k/   (YCB google_16k tarballs, extracted)
  0c200a38985140589da0ebcb99426eaf.glb, c3d42b5b89d141b3b33c29bc34b44717.glb   (Objaverse)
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

from ddc.sim.dimensions import tool_m

OUT = Path(__file__).resolve().parent


# -- output --------------------------------------------------------------------------------------
def write_obj(path: Path, v: np.ndarray, f: np.ndarray, uv: np.ndarray | None = None) -> None:
    lines = [f"v {x:.5f} {y:.5f} {z:.5f}" for x, y, z in v]
    if uv is not None:
        lines += [f"vt {a:.4f} {b:.4f}" for a, b in uv]
        lines += [f"f {a}/{a} {b}/{b} {c}/{c}" for a, b, c in f + 1]
    else:
        lines += [f"f {a} {b} {c}" for a, b, c in f + 1]
    path.write_text("\n".join(lines) + "\n")


def write_collision(d: Path, v: np.ndarray, f: np.ndarray, max_hulls: int) -> int:
    parts = coacd.run_coacd(coacd.Mesh(v, f), threshold=0.04, max_convex_hull=max_hulls, seed=1)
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
    # Cube with per-face UVs (u along x/y, v up), lid uses the upper atlas half.
    x, y, z = L / 2, W / 2, H / 2
    faces = {  # corner order CCW seen from outside
        "top": ([(-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z)], top),
        "bottom": ([(-x, y, -z), (x, y, -z), (x, -y, -z), (-x, -y, -z)], None),
        "front": ([(x, -y, -z), (x, y, -z), (x, y, z), (x, -y, z)], None),
        "back": ([(-x, y, -z), (-x, -y, -z), (-x, -y, z), (-x, y, z)], None),
        "left": ([(-x, -y, -z), (x, -y, -z), (x, -y, z), (-x, -y, z)], None),
        "right": ([(x, y, -z), (-x, y, -z), (-x, y, z), (x, y, z)], None),
    }
    V, UV, F = [], [], []
    for corners, region in faces.values():
        b = len(V)
        V += corners
        # MuJoCo samples OBJ vt with v measured from the image top.
        UV += [(0, 0), (1, 0), (1, 0.5), (0, 0.5)] if region else [(0, 0.5), (1, 0.5), (1, 1), (0, 1)]
        F += [(b, b + 1, b + 2), (b, b + 2, b + 3)]
    write_obj(d / "visual.obj", np.array(V), np.array(F), np.array(UV, float))


def main(dl: Path) -> None:
    objaverse_pliers("needle_nose_pliers", dl / "0c200a38985140589da0ebcb99426eaf.glb",
                     tuple(tool_m("needle_nose_pliers", k) for k in ("length", "max_width", "thickness")), 6000)
    objaverse_pliers("diagonal_cutters", dl / "c3d42b5b89d141b3b33c29bc34b44717.glb",
                     tuple(tool_m("diagonal_cutters", k) for k in ("length", "max_width", "thickness")), 6000)
    ycb("scissors", dl / "037_scissors" / "google_16k")
    ycb("phillips_screwdriver", dl / "043_phillips_screwdriver" / "google_16k")
    tape("red_tape")
    tape("black_tape")
    solder_spool()
    tweezers()
    rdk_box()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
