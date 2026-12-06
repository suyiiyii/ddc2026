"""Workbench scene: table, PiPER-X at the origin, loose objects, an overhead Gemini 335 and a wrist
Gemini 305.

World frame == arm base frame: origin at the centre of the arm's mounting face, +x forward, +z up,
table top at z = 0. Keeping these identical means "base frame" coordinates from perception can be
sent to the arm without another transform.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import mujoco
import numpy as np

from .. import robot
from ..drawers import DrawerBox
from .dimensions import cabinet_m

REPO_ROOT = Path(__file__).resolve().parents[3]
PIPER_XML = REPO_ROOT / "assets" / "sim" / "piper_x" / "piper_x.xml"
REAL_ASSETS = REPO_ROOT / "assets" / "sim" / "real"


@dataclass(frozen=True)
class SimPart:
    shape: str  # "box" | "cylinder" | "mesh"
    size: tuple[float, ...]
    pos: tuple[float, float, float]
    rgba: tuple[float, float, float, float]
    yaw: float = 0.0
    mass: float = 0.001
    collision: bool = True
    mesh: str = ""  # OBJ under assets/sim/real (shape "mesh")
    texture: str = ""  # PNG under assets/sim/real, mapped by the OBJ's UVs
    visible: bool = True  # False: geom group 3, which the cameras do not render (collision proxy)


@dataclass(frozen=True)
class SimObject:
    name: str
    shape: str  # "box" | "cylinder" | "compound"
    size: tuple[float, ...]  # overall MuJoCo half-sizes
    rgba: tuple[float, float, float, float]
    xy: tuple[float, float]
    yaw: float = 0.0
    mass: float = 0.05
    z: float = 0.0
    parts: tuple[SimPart, ...] = ()
    pose: tuple[float, ...] = ()  # absolute body (x, y, z, qw, qx, qy, qz); overrides xy / yaw / z

    @property
    def half_height(self) -> float:
        return self.size[2] if self.shape in ("box", "compound") else self.size[1]


@dataclass(frozen=True)
class CameraMount:
    name: str
    width: int
    height: int
    fovy_deg: float  # vertical field of view of the depth-aligned colour stream
    min_depth: float  # metres; closer readings are reported as 0 like the real sensor
    max_depth: float
    # Depth imperfections of the real sensor (on site 2026-12-05: 86 % valid on the overhead 335, ~91 % on
    # the wrist 305; holes at edges and on thin or shiny things). shortcut: tuned on the valid share only,
    # no material model (shiny metal reads fine here); measure the error spread on site if grasps miss.
    depth_sigma: float = 0.004  # Gaussian noise sigma = depth_sigma * z**2 (m), ~1 mm at 0.5 m
    edge_holes: float = 0.6  # chance a pixel beside a > 1 cm depth jump reads 0
    blob_holes: float = 0.0  # share of 16 x 16 px blocks that read 0


# Datasheet values (Orbbec Gemini 330 series V1.6, Gemini 305 V1.1) at the colour modes we will use.
# Full resolution matters: hand-eye calibration at 640x360 was ~10x less accurate (sim-measured).
GEMINI_335 = CameraMount("overhead", 1280, 720, fovy_deg=55.0, min_depth=0.10, max_depth=3.0, blob_holes=0.01)
GEMINI_305 = CameraMount("wrist", 1280, 800, fovy_deg=68.0, min_depth=0.04, max_depth=0.6, blob_holes=0.09)


def venue_overhead(x: float = 0.59, height: float = 0.339, tilt_deg: float = 47.1):
    """(pos, target) of the overhead 335 as mounted at the venue (ddc-ops records/2026-12-05-2000: 33.9 cm
    above the desk, optical axis 47.1 deg off vertical, on the people's side looking back at the arm).
    ``x`` (camera in front of the base) is an estimate: the base sits at about v = 200 of 720 in the
    on-site photo, 60 deg off vertical, i.e. 0.339 * tan(60 deg) = 0.59 m. Not measured."""
    return (x, 0.0, height), (x - height * math.tan(math.radians(tilt_deg)), 0.0, 0.0)


# The drawer demo keeps the old high mount: from the venue mount the 0.28 m cabinet (x from 0.38) fills the view.
DRAWER_OVERHEAD = ((0.55, 0.0, 0.75), (0.30, 0.0, 0.0))


def default_objects() -> list[SimObject]:
    return [
        SimObject("red_block", "box", (0.02, 0.02, 0.02), (0.85, 0.15, 0.15, 1), (0.30, 0.10)),
        SimObject("blue_cylinder", "cylinder", (0.018, 0.035), (0.15, 0.30, 0.85, 1), (0.25, -0.12)),
        SimObject("green_block", "box", (0.03, 0.015, 0.015), (0.15, 0.70, 0.25, 1), (0.40, -0.02), yaw=0.6),
        SimObject("yellow_block", "box", (0.015, 0.015, 0.025), (0.95, 0.80, 0.10, 1), (0.20, 0.20)),
    ]


def open_box(name: str, rgba, xy, inner: tuple[float, float], depth: float, wall: float = 0.005, yaw: float = 0.0) -> SimObject:
    """An open-topped box (floor and four walls), ``inner`` (x, y) metres inside, ``depth`` tall."""
    L, W, h = inner[0] / 2 + wall, inner[1] / 2 + wall, depth / 2
    parts = (
        SimPart("box", (L, W, wall / 2), (0, 0, -h + wall / 2), rgba, mass=0.03),
        SimPart("box", (wall / 2, W, h), (L - wall / 2, 0, 0), rgba, mass=0.02),
        SimPart("box", (wall / 2, W, h), (-L + wall / 2, 0, 0), rgba, mass=0.02),
        SimPart("box", (L, wall / 2, h), (0, W - wall / 2, 0), rgba, mass=0.02),
        SimPart("box", (L, wall / 2, h), (0, -W + wall / 2, 0), rgba, mass=0.02),
    )
    return SimObject(name, "compound", (L, W, h), rgba, xy, yaw=yaw, mass=0.11, parts=parts)


def _pliers(name: str, handle_rgba, xy, yaw: float, *, cutters: bool = False) -> SimObject:
    from .dimensions import tool_m

    key = "diagonal_cutters" if cutters else "needle_nose_pliers"
    length, width, thick = (tool_m(key, k) for k in ("length", "max_width", "thickness"))
    steel = (0.42, 0.45, 0.47, 1.0)
    parts = [
        SimPart("box", (length * 0.22, width * 0.10, thick / 2), (-length * 0.24, width * 0.20, 0), handle_rgba, yaw=-0.10, mass=0.035),
        SimPart("box", (length * 0.22, width * 0.10, thick / 2), (-length * 0.24, -width * 0.20, 0), handle_rgba, yaw=0.10, mass=0.035),
        SimPart("box", (length * 0.18, 0.0035, thick * 0.35), (length * 0.11, width * 0.08, 0), steel, yaw=-0.05, mass=0.025),
        SimPart("box", (length * 0.18, 0.0035, thick * 0.35), (length * 0.11, -width * 0.08, 0), steel, yaw=0.05, mass=0.025),
        SimPart("cylinder", (0.008, thick / 2), (0, 0, 0), steel, mass=0.012),
    ]
    jaw_half = length * (0.09 if cutters else 0.16)
    jaw_x = length * (0.27 if cutters else 0.34)
    jaw_y = width * (0.08 if cutters else 0.045)
    parts.extend(
        [
            SimPart("box", (jaw_half, 0.0025, thick * 0.28), (jaw_x, jaw_y, 0), steel, yaw=-0.04, mass=0.012),
            SimPart("box", (jaw_half, 0.0025, thick * 0.28), (jaw_x, -jaw_y, 0), steel, yaw=0.04, mass=0.012),
        ]
    )
    return SimObject(name, "compound", (length / 2, width / 2, thick / 2), handle_rgba, xy, yaw=yaw, mass=0.16, parts=tuple(parts))


def _tape(name: str, rgba, xy) -> SimObject:
    from .dimensions import tool_m

    outer, inner, thick = (tool_m(name, k) for k in ("outer_diameter", "inner_diameter", "thickness"))
    radius = (outer + inner) / 4
    radial = (outer - inner) / 2
    count = 16
    tangent = 2 * math.pi * radius / count * 0.62
    parts = tuple(
        SimPart(
            "box",
            (radial / 2, tangent / 2, thick / 2),
            (radius * math.cos(a), radius * math.sin(a), 0),
            rgba,
            yaw=a,
            mass=0.055 / count,
        )
        for a in (2 * math.pi * i / count for i in range(count))
    )
    return SimObject(name, "compound", (outer / 2, outer / 2, thick / 2), rgba, xy, mass=0.055, parts=parts)


def _solder_spool(xy) -> SimObject:
    from .dimensions import tool_m

    flange, coil, height, core = (tool_m("solder_spool", k) for k in ("flange_diameter", "coil_diameter", "height", "core_diameter"))
    white, silver = (0.92, 0.92, 0.88, 1.0), (0.62, 0.64, 0.66, 1.0)
    flange_h = 0.004
    parts = (
        SimPart("cylinder", (flange / 2, flange_h / 2), (0, 0, -height / 2 + flange_h / 2), white, mass=0.012),
        SimPart("cylinder", (flange / 2, flange_h / 2), (0, 0, height / 2 - flange_h / 2), white, mass=0.012),
        SimPart("cylinder", (coil / 2, (height - 2 * flange_h) / 2), (0, 0, 0), silver, mass=0.075),
        SimPart("cylinder", (core / 2, (height - 2 * flange_h) / 2 + 0.0005), (0, 0, 0), white, mass=0.008),
    )
    return SimObject("solder_spool", "compound", (flange / 2, flange / 2, height / 2), white, xy, mass=0.107, parts=parts)


def _tweezers(xy, yaw: float) -> SimObject:
    from .dimensions import tool_m

    length, width, thick = (tool_m("tweezers", k) for k in ("length", "max_width", "thickness"))
    steel = (0.58, 0.61, 0.63, 1.0)
    parts = (
        SimPart("box", (length / 2, 0.0015, thick / 2), (0, width * 0.23, 0), steel, yaw=-0.025, mass=0.009),
        SimPart("box", (length / 2, 0.0015, thick / 2), (0, -width * 0.23, 0), steel, yaw=0.025, mass=0.009),
        SimPart("box", (0.006, width / 2, thick / 2), (-length / 2 + 0.006, 0, 0), steel, mass=0.002),
    )
    return SimObject("tweezers", "compound", (length / 2, width / 2, thick / 2), steel, xy, yaw=yaw, mass=0.02, parts=parts)


def _perfboard(xy, yaw: float) -> SimObject:
    from .dimensions import tool_m

    length, width, thick, edge = (tool_m("perfboard", k) for k in ("length", "width", "thickness", "green_edge_width"))
    board, green, hole = (0.73, 0.69, 0.53, 1.0), (0.06, 0.55, 0.18, 1.0), (0.16, 0.16, 0.14, 1.0)
    parts = [
        SimPart("box", ((length - 2 * edge) / 2, (width - 2 * edge) / 2, thick / 2), (0, 0, 0), board, mass=0.032),
        SimPart("box", (length / 2, edge / 2, thick / 2), (0, width / 2 - edge / 2, 0), green, mass=0.003),
        SimPart("box", (length / 2, edge / 2, thick / 2), (0, -width / 2 + edge / 2, 0), green, mass=0.003),
        SimPart("box", (edge / 2, width / 2 - edge, thick / 2), (length / 2 - edge / 2, 0, 0), green, mass=0.002),
        SimPart("box", (edge / 2, width / 2 - edge, thick / 2), (-length / 2 + edge / 2, 0, 0), green, mass=0.002),
    ]
    for x in np.linspace(-length * 0.36, length * 0.36, 7):
        for y in np.linspace(-width * 0.33, width * 0.33, 5):
            parts.append(SimPart("cylinder", (0.0012, 0.0002), (float(x), float(y), thick / 2 + 0.0002), hole, mass=1e-6, collision=False))
    return SimObject("perfboard", "compound", (length / 2, width / 2, thick / 2), board, xy, yaw=yaw, mass=0.042, parts=tuple(parts))


def _mesh_assets(spec: mujoco.MjSpec, name: str, part: SimPart) -> dict:
    mesh = spec.add_mesh(name=name, file=str(REAL_ASSETS / part.mesh))
    if not part.collision:  # visual shells are not watertight: do not derive volume inertia from them
        mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    out = {"meshname": name}
    if part.texture:
        tex = spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(REAL_ASSETS / part.texture))
        mat = spec.add_material(name=name, specular=0.3, shininess=0.3)
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex.name
        out["material"] = name
    return out


def tool_objects() -> list[SimObject]:
    """Detailed opt-in scene matching the 2026-11-27 tool-bench video."""
    return [
        _pliers("needle_nose_pliers", (0.95, 0.72, 0.08, 1.0), (0.27, 0.14), -0.35),
        _pliers("diagonal_cutters", (0.08, 0.24, 0.80, 1.0), (0.28, -0.14), 0.25, cutters=True),
        _tape("red_tape", (0.80, 0.06, 0.05, 1.0), (0.19, 0.01)),
        _tape("black_tape", (0.06, 0.06, 0.06, 1.0), (0.36, 0.02)),
        _solder_spool((0.39, 0.15)),
        _tweezers((0.19, -0.20), 0.10),
        _perfboard((0.39, -0.18), -0.12),
    ]


def _obj_half_extents(files: list[str]) -> tuple[float, float, float]:
    v = np.array([ln.split()[1:4] for f in files for ln in (REAL_ASSETS / f).read_text().splitlines() if ln.startswith("v ")], float)
    return tuple(float(x) for x in np.abs(v).max(0))  # build.py centres every object at the origin


def _real(name: str, xy, yaw: float, visuals, *, mass: float = 0.0, proxy: SimObject | None = None) -> SimObject:
    """Scanned / modelled mesh under assets/sim/real/<name> for the cameras; collision from the
    object's convex decomposition (collision_*.obj) or, for the self-built ones, the primitive proxy."""
    vis = tuple(
        SimPart("mesh", (), (0, 0, 0), rgba, mass=0.0, collision=False, mesh=f"{name}/{m}", texture=f"{name}/{tex}" if tex else "")
        for m, rgba, tex in visuals
    )
    if proxy is None:
        hulls = sorted((REAL_ASSETS / name).glob("collision_*.obj"))
        hidden = tuple(SimPart("mesh", (), (0, 0, 0), (0.5, 0.5, 0.5, 1), mass=mass / len(hulls), mesh=f"{name}/{h.name}", visible=False) for h in hulls)
        size = _obj_half_extents([f"{name}/{m}" for m, _, _ in visuals])
    else:
        hidden = tuple(replace(p, visible=False) for p in proxy.parts if p.collision)
        size, mass = proxy.size, proxy.mass
    return SimObject(name, "compound", size, visuals[0][1], xy, yaw=yaw, mass=mass, parts=hidden + vis)


def real_objects() -> list[SimObject]:
    """Opt-in scene with realistic meshes: downloaded scans/models where a licensed one exists,
    self-built meshes otherwise. Sources and licences: assets/sim/real/<name>/SOURCE.md."""
    from .dimensions import tool_m

    white, steel = (1.0, 1.0, 1.0, 1.0), (0.45, 0.47, 0.50, 1.0)
    L, W, H = (tool_m("rdk_x5_box", k) for k in ("length", "width", "height"))
    box = SimObject("rdk_x5_box", "compound", (L / 2, W / 2, H / 2), white, (0, 0), mass=0.15,
                    parts=(SimPart("box", (L / 2, W / 2, H / 2), (0, 0, 0), white, mass=0.15),))
    return [
        _real("needle_nose_pliers", (0.27, 0.20), -0.2, [("handle.obj", (0.95, 0.72, 0.08, 1), ""), ("metal.obj", steel, "")], mass=0.16),
        _real("diagonal_cutters", (0.27, -0.20), 0.2, [("handle.obj", (0.10, 0.32, 0.80, 1), ""), ("metal.obj", steel, "")], mass=0.16),
        _real("scissors", (0.37, 0.04), math.pi / 2, [("visual.obj", white, "texture.png")], mass=0.082),
        _real("phillips_screwdriver", (0.25, 0.0), math.pi / 2, [("visual.obj", white, "texture.png")], mass=0.098),
        _real("red_tape", (0.17, 0.10), 0.0, [("roll.obj", (0.80, 0.06, 0.05, 1), ""), ("core.obj", (0.86, 0.85, 0.80, 1), "")],
              proxy=_tape("red_tape", (0.80, 0.06, 0.05, 1), (0, 0))),
        _real("black_tape", (0.17, -0.10), 0.0, [("roll.obj", (0.05, 0.05, 0.05, 1), ""), ("core.obj", (0.86, 0.85, 0.80, 1), "")],
              proxy=_tape("black_tape", (0.05, 0.05, 0.05, 1), (0, 0))),
        _real("solder_spool", (0.17, 0.0), 0.0, [("coil.obj", white, "texture.png"), ("flanges.obj", (0.93, 0.93, 0.90, 0.45), ""),
                                                 ("hub.obj", (0.90, 0.90, 0.88, 1), ""), ("label.obj", white, "label.png")], proxy=_solder_spool((0, 0))),
        _real("tweezers", (0.36, -0.13), 0.4, [("visual.obj", steel, "")], proxy=_tweezers((0, 0), 0.0)),
        _real("rdk_x5_box", (0.14, -0.28), 0.0, [("visual.obj", white, "texture.png")], proxy=box),
    ]


TABLE_COLOURS = {"wood": (0.72, 0.62, 0.50, 1.0), "black": (0.06, 0.06, 0.065, 1.0)}  # black: venue desk
CLUTTER_SEED = 7
CLUTTER_CACHE = REAL_ASSETS / "clutter"  # settled layouts, one JSON per seed
_CLUTTER_REGION = ((0.13, 0.56), (-0.38, 0.38))  # x, y inside the overhead view; also >= 0.2 m from the base (park pose)
_GRIPPER_ZONE = ((0.16, 0.34), (-0.07, 0.07))  # under the ready-pose gripper: nothing spawns here
# name -> (mass kg, can lie on its side, "base" others get piled on, long thing that may lean)
_CLUTTER = {
    "notebook": (0.20, False, True, False),
    "sugar_box": (0.51, True, True, False),
    "pencil_case": (0.08, False, True, False),
    "gelatin_box": (0.10, True, True, False),
    "mug": (0.12, True, False, False),
    "marker": (0.016, False, False, True),
    "flat_screwdriver": (0.098, False, False, True),
    "adjustable_wrench": (0.25, False, False, True),
    "potted_meat_can": (0.37, True, False, False),
    "banana": (0.066, False, False, True),
    "apple": (0.068, False, False, False),
    "rubiks_cube": (0.09, True, False, False),
    "medium_clamp": (0.059, False, False, False),
    "usb_stick": (0.010, False, False, False),
    "mouse": (0.09, False, False, False),
    "green_tape": (0.10, True, False, False),
    "usb_cable": (0.03, False, False, False),
}


def _clutter_catalogue() -> list[SimObject]:
    """Every clutter object at the origin: the 9 ``real`` tools plus everyday scans / self-built items."""
    white, black = (1.0, 1.0, 1.0, 1.0), (0.04, 0.04, 0.045, 1.0)
    new = []
    for name, (mass, *_) in _CLUTTER.items():
        vis = [("visual.obj", black, "")] if name == "usb_cable" else [("visual.obj", white, "texture.png")]
        new.append(_real(name, (0, 0), 0.0, vis, mass=mass))
    return real_objects() + new


def _quat_mul(a, b) -> np.ndarray:
    out = np.empty(4)
    mujoco.mju_mulQuat(out, np.asarray(a, float), np.asarray(b, float))
    return out


def _spawn(objs: list[SimObject], seed: int) -> list[SimObject]:
    """Seeded messy drop poses: bases first, then a little over half of the rest dropped onto something
    already placed (stacks), long things tilted so they lean, tippable things sometimes on their side.
    Each object starts just above everything under its footprint, so nothing starts interpenetrating."""
    rng = np.random.default_rng(seed)
    (x0, x1), (y0, y1) = _CLUTTER_REGION
    info = {n: v for n, v in _CLUTTER.items()}
    bases = [o for o in objs if info.get(o.name, (0, False, False, False))[2] or o.name == "rdk_x5_box"]
    rest = [o for o in objs if o not in bases]
    order = bases + [rest[i] for i in rng.permutation(len(rest))]
    placed: list[tuple[np.ndarray, np.ndarray]] = []  # world AABB (lo, hi) of everything dropped so far
    out = []
    for o in order:
        _, side, _, long_ = info.get(o.name, (0, False, False, o.name in ("tweezers", "phillips_screwdriver")))
        q = np.array([1.0, 0, 0, 0])
        if side and rng.random() < 0.35:
            q = _quat_mul([math.cos(math.pi / 4), math.sin(math.pi / 4), 0, 0], q)  # on its side
        if long_ and rng.random() < 0.5:
            tilt = rng.uniform(0.25, 0.6)
            q = _quat_mul([math.cos(tilt / 2), 0, math.sin(tilt / 2), 0], q)  # nose up: leans on what it hits
        q = _quat_mul([math.cos(y := rng.uniform(-math.pi, math.pi) / 2), 0, 0, math.sin(y)], q)
        R = np.empty(9)
        mujoco.mju_quat2Mat(R, q)
        half = np.abs(R.reshape(3, 3)) @ np.asarray(o.size[:3])
        if placed and o not in bases and rng.random() < 0.55:  # onto (or against) something already there
            lo, hi = placed[rng.integers(len(placed))]
            xy = (lo[:2] + hi[:2]) / 2 + rng.uniform(-0.03, 0.03, 2)
        elif o in bases and placed and rng.random() < 0.4:  # bases overlap each other too
            lo, hi = placed[rng.integers(len(placed))]
            xy = (lo[:2] + hi[:2]) / 2 + rng.uniform(-0.06, 0.06, 2)
        else:
            xy = _free_xy(rng)
        xy = np.clip(xy, [x0 + half[0] * 0.5, y0 + half[1] * 0.5], [x1 - half[0] * 0.5, y1 - half[1] * 0.5])
        lo, hi = xy - half[:2], xy + half[:2]
        floor = max([h[2] for l, h in placed if np.all(l[:2] < hi) and np.all(lo < h[:2])], default=0.0)
        z = floor + 0.004 + half[2]
        placed.append((np.r_[lo, z - half[2]], np.r_[hi, z + half[2]]))
        out.append(replace(o, pose=(float(xy[0]), float(xy[1]), float(z), *map(float, q))))
    return out


def _free_xy(rng) -> np.ndarray:
    """70 % inside the arm's top-down reach ring (``Skills.Workspace``: 0.15-0.42 m), the rest anywhere
    on the visible desk, so most of the mess is pickable and some of it is out of reach."""
    (x0, x1), (y0, y1) = _CLUTTER_REGION
    (gx0, gx1), (gy0, gy1) = _GRIPPER_ZONE
    reach = rng.random() < 0.7
    while True:
        if reach:
            r, a = rng.uniform(0.20, 0.40), rng.uniform(-1.2, 1.2)
            x, y = r * math.cos(a), r * math.sin(a)
        else:
            x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
        if x0 <= x <= x1 and y0 <= y <= y1 and math.hypot(x, y) >= 0.2 and not (gx0 < x < gx1 and gy0 < y < gy1):
            return np.array([x, y])


def clutter_objects(seed: int = CLUTTER_SEED, cache: bool = True) -> list[SimObject]:
    """A messy desk (``--scene clutter``): 26 real-object meshes dropped from seeded poses with
    deliberate stacking and leaning, then left to settle under physics. The settled poses are cached
    in ``CLUTTER_CACHE/seed_<seed>.json`` (keyed by the spawn poses and objects) so startup does not
    re-simulate; a stale or missing cache is rebuilt and rewritten."""
    import hashlib
    import json

    spawned = _spawn(_clutter_catalogue(), seed)
    key = hashlib.sha1(repr(spawned).encode()).hexdigest()
    path = CLUTTER_CACHE / f"seed_{seed}.json"
    try:
        saved = json.loads(path.read_text())
    except (OSError, ValueError):
        saved = {}
    if cache and saved.get("key") == key:
        return [replace(o, pose=tuple(saved["poses"][o.name])) for o in spawned]
    poses = _settle(spawned, seed)
    if cache:
        try:
            CLUTTER_CACHE.mkdir(exist_ok=True)
            path.write_text(json.dumps({"seed": seed, "key": key, "poses": poses}, indent=1) + "\n")
        except OSError:
            pass  # read-only checkout: use the freshly settled poses without caching
    return [replace(o, pose=tuple(poses[o.name])) for o in spawned]


def _settle(objs: list[SimObject], seed: int) -> dict[str, list[float]]:
    """Run physics with the arm holding its ready pose until everything is still; anything that fell
    off the table or came to rest on the arm is put back flat on a free spot (at most 5 times). The fall runs through heavy
    damping so thin parts land slowly instead of punching into each other (an impact at free-fall
    speed left a pliers handle wedged 7 mm inside a tape roll); a last undamped second lets the pile
    find its real equilibrium."""
    from .world import SimWorld  # local: world imports this module

    w = SimWorld(SceneConfig(objects=objs, pile_contacts=True))
    m, d = w.model, w.data
    dofs = {o.name: m.joint(f"{o.name}_free").dofadr[0] for o in objs}

    def still(seconds: float, limit: float) -> None:
        t = 0.0
        while t < limit:
            w.settle(0.25)
            t += 0.25
            if t >= seconds and max(np.linalg.norm(d.body(o.name).cvel[3:]) for o in objs) < 0.002:
                return

    rng = np.random.default_rng(seed + 1000)
    for o in objs:
        b = m.body(o.name)
        m.dof_damping[dofs[o.name]:dofs[o.name] + 6] = 30 * np.r_[[b.mass[0]] * 3, b.inertia]  # ~0.3 m/s terminal speed
    for k in range(6):
        still(2.0, 10.0)
        names = {o.name for o in objs}
        on_arm = set()  # resting on the arm (dropped onto the ready-pose gripper): the next arm move would throw it
        for c in d.contact[: d.ncon]:
            a, b = (m.body(m.geom_bodyid[g]).name for g in (c.geom1, c.geom2))
            if 0 not in (m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]) and (a in names) != (b in names):
                on_arm |= {a, b} & names
        fallen = [o for o in objs if d.body(o.name).xpos[2] < 0 or o.name in on_arm]
        if not fallen or k == 5:
            break
        for o in fallen:
            adr = m.joint(f"{o.name}_free").qposadr[0]
            d.qpos[adr:adr + 7] = [*_free_xy(rng), 0.25, 1, 0, 0, 0]
            d.qvel[dofs[o.name]:dofs[o.name] + 6] = 0
    for a in dofs.values():
        m.dof_damping[a:a + 6] = 0
    # Undamped until a whole second moves nothing by more than 1 mm / 1 degree, each second started
    # cold (zero velocity, no solver warm start) exactly as a world loaded from the cache starts: a pile
    # held by warm-started friction can otherwise slump on reload (seed 1 did, 13 cm/s).
    for _ in range(15):
        before = {o.name: (d.body(o.name).xpos.copy(), d.body(o.name).xquat.copy()) for o in objs}
        d.qvel[:] = 0
        d.qacc_warmstart[:] = 0
        w.settle(1.0)
        if all(np.linalg.norm(d.body(n).xpos - p) < 0.001 and abs(np.dot(d.body(n).xquat, q)) > math.cos(math.radians(0.5))
               for n, (p, q) in before.items()):
            break
    w.close()
    return {o.name: [round(float(v), 6) for v in (*d.body(o.name).xpos, *d.body(o.name).xquat)] for o in objs}


@dataclass
class SceneConfig:
    objects: list[SimObject] = field(default_factory=default_objects)
    # Overhead camera: the venue mount by default (``venue_overhead``; DDC_SIM_OVERHEAD="x,height,tilt" in open_rig).
    # Until 2026-12-06 it hung at (0.55, 0, 0.75) looking down at (0.30, 0, 0).
    overhead_pos: tuple[float, float, float] = venue_overhead()[0]
    overhead_target: tuple[float, float, float] = venue_overhead()[1]
    depth_noise: bool = True  # cameras add the real sensors' noise and holes (CameraMount); False = perfect depth
    # Wrist camera on the gripper housing, offset along flange +y (perpendicular to finger travel)
    # and tilted so its optical axis crosses the tool axis this far beyond the fingertips.
    wrist_offset: tuple[float, float, float] = (0.0, 0.06, 0.07)
    wrist_look_ahead: float = 0.12
    # ChArUco calibration board: None, "gripper" (held by the fingers, for the overhead camera) or
    # "table" (lying at board_xy, for the wrist camera).
    board: str | None = None
    board_xy: tuple[float, float] = (0.30, 0.0)
    table_size: tuple[float, float] = (0.9, 1.0)  # x, y extent
    table_rgba: tuple[float, float, float, float] = (0.72, 0.62, 0.50, 1)  # TABLE_COLOURS["wood"]
    # Piled objects (clutter): rolling friction (condim 6, 1 mm) so a roll on its side stops, and stiffer
    # contacts (solref 5 ms) so piles stop creeping; default soft contacts let a leaning box slide ~7 mm / 2 s.
    pile_contacts: bool = False
    table_x_min: float = -0.2
    drawer_box: DrawerBox | None = None  # the 18-drawer parts box (ddc.drawers), None = not on the table
    # Collision proxy for the wrist camera and its bracket (Gemini 305 body ~ 6 x 2.5 x 3 cm, 待实测).
    wrist_camera_geom: bool = False
    r1c1_handle_box: DrawerBox | None = None  # substitute only r1c1's pull plate for sensitivity runs
    tab_offsets: dict[str, tuple[float, float]] = field(default_factory=dict)  # drawer -> (lateral, vertical) metres


def _look_at_xyaxes(pos, target, up=(0.0, 0.0, 1.0)) -> list[float]:
    """MuJoCo camera xyaxes so the camera looks from ``pos`` toward ``target``."""
    fwd = np.asarray(target, float) - np.asarray(pos, float)
    fwd /= np.linalg.norm(fwd)
    up = np.asarray(up, float)
    if abs(np.dot(fwd, up)) > 0.999:  # looking straight down: pick +x as the image "up"
        up = np.array([1.0, 0.0, 0.0])
    x = np.cross(fwd, up)
    x /= np.linalg.norm(x)
    y = np.cross(x, fwd)
    return [*x, *y]


def build_spec(cfg: SceneConfig) -> mujoco.MjSpec:
    # Start from the arm model so its worldbody (arm base at the origin) is the scene's world.
    spec = mujoco.MjSpec.from_file(str(PIPER_XML))
    spec.modelname = "workbench"
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.5, 0.5, 0.5]
    spec.visual.map.znear = 0.005  # wrist camera sees things a few cm away
    spec.visual.global_.offwidth = 1920  # allow rendering at real sensor resolutions
    spec.visual.global_.offheight = 1200

    world = spec.worldbody
    world.add_light(pos=[0.3, 0.0, 1.5], dir=[0, 0, -1], diffuse=[0.6, 0.6, 0.6], castshadow=True)
    world.add_light(pos=[1.0, -0.8, 1.2], dir=[-0.6, 0.5, -0.6], diffuse=[0.3, 0.3, 0.3], castshadow=False)

    tx, ty = cfg.table_size
    world.add_geom(
        name="table",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[tx / 2, ty / 2, 0.02],
        pos=[cfg.table_x_min + tx / 2, 0.0, -0.02],
        rgba=list(cfg.table_rgba),
        friction=[1.0, 0.005, 0.0001],
    )
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1], pos=[0, 0, -0.75], rgba=[0.3, 0.3, 0.32, 1])

    world.add_camera(
        name=GEMINI_335.name,
        pos=list(cfg.overhead_pos),
        xyaxes=_look_at_xyaxes(cfg.overhead_pos, cfg.overhead_target),
        fovy=GEMINI_335.fovy_deg,
    )

    for obj in cfg.objects:
        body = world.add_body(name=obj.name, pos=[obj.xy[0], obj.xy[1], obj.z + obj.half_height + 1e-4])
        body.quat = [math.cos(obj.yaw / 2), 0, 0, math.sin(obj.yaw / 2)]
        if obj.pose:
            body.pos, body.quat = list(obj.pose[:3]), list(obj.pose[3:])
        body.add_freejoint(name=f"{obj.name}_free")
        if obj.parts:
            for i, part in enumerate(obj.parts):
                gtype = {"box": mujoco.mjtGeom.mjGEOM_BOX, "mesh": mujoco.mjtGeom.mjGEOM_MESH}.get(part.shape, mujoco.mjtGeom.mjGEOM_CYLINDER)
                size = list(part.size) + [0.0] * (3 - len(part.size))
                quat = [math.cos(part.yaw / 2), 0, 0, math.sin(part.yaw / 2)]
                extra = {} if part.visible else {"group": 3}
                if part.shape == "mesh":
                    extra.update(_mesh_assets(spec, f"{obj.name}_part{i}", part))
                body.add_geom(
                    name=obj.name if i == 0 else f"{obj.name}_part{i}",
                    type=gtype,
                    size=size,
                    **extra,
                    pos=list(part.pos),
                    quat=quat,
                    rgba=list(part.rgba),
                    mass=part.mass,
                    friction=[1.2, 0.01, 0.001],
                    condim=6 if cfg.pile_contacts else 4,
                    **({"solref": [0.005, 1.0]} if cfg.pile_contacts else {}),
                    contype=1 if part.collision else 0,
                    conaffinity=1 if part.collision else 0,
                )
        else:
            gtype = mujoco.mjtGeom.mjGEOM_BOX if obj.shape == "box" else mujoco.mjtGeom.mjGEOM_CYLINDER
            size = list(obj.size) + [0.0] * (3 - len(obj.size))
            body.add_geom(name=obj.name, type=gtype, size=size, rgba=list(obj.rgba), mass=obj.mass, friction=[1.2, 0.01, 0.001], condim=4)

    if robot.FINGER_EXT_M > 0:
        _add_finger_ext(spec, robot.FINGER_EXT_M)
    if cfg.board is not None:
        _add_board(spec, cfg)
    if cfg.drawer_box is not None:
        _add_drawer_box(spec, cfg.drawer_box, cfg.r1c1_handle_box, cfg.tab_offsets)
        # Keep the drawer-mode grip servo unchanged.
        # The real gripper closes with a set effort; this gives about 10 N (the actuator force limit).
        grip = spec.actuator("gripper")
        grip.gainprm[0], grip.biasprm[1] = 2000, -2000
        # At 10 N the default soft contacts (solref 0.02 s) let the fingers sink ~1 cm into a 50 g item;
        # stiffer ones (0.004 s = 2 timesteps) keep it to millimetres.
        names = {"gripper_link1", "gripper_link2"} | {o.name for o in cfg.objects}
        for g in spec.geoms:
            if g.name in names or ((g.name == "" or g.name.endswith("_ext")) and g.parent.name in names):
                g.solref = [0.004, 1.0]

    # Wrist camera rides on link6 (flange frame). MuJoCo cameras look along their -z.
    link6 = spec.body("link6")
    off = np.asarray(cfg.wrist_offset)
    target = np.array([0.0, 0.0, robot.FINGERTIP_Z_STOCK + cfg.wrist_look_ahead])
    link6.add_camera(
        name=GEMINI_305.name,
        pos=list(off),
        xyaxes=_look_at_xyaxes(off, target, up=(0.0, 1.0, 0.0)),
        fovy=GEMINI_305.fovy_deg,
    )
    if cfg.wrist_camera_geom:
        link6.add_geom(name="wrist_camera_body", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.03, 0.0125, 0.015], pos=list(off), rgba=[0.2, 0.2, 0.2, 1], mass=0.0)
    return spec


# Box and drawers collide with the arm and loose objects but not with each other (drawers slide on a
# joint, not on contacts): contype 2 / conaffinity 1 against the default 1 / 1.
_BOX = dict(type=mujoco.mjtGeom.mjGEOM_BOX, contype=2, conaffinity=1, friction=[0.6, 0.005, 0.0001])


def _add_drawer_box(spec: mujoco.MjSpec, b: DrawerBox, r1c1_handle_box: DrawerBox | None,
                    tab_offsets: dict[str, tuple[float, float]]) -> None:
    frame_rgba, clear_rgba = [0.92, 0.91, 0.86, 1], [0.78, 0.84, 0.88, 0.30]
    x0, y0 = b.x_front, b.y_center
    box = spec.worldbody.add_body(name="drawer_box", pos=[x0, y0, 0])
    hw, hd = b.width / 2, b.depth / 2
    t_back = b.depth - b.drawer_d
    box.add_geom(name="box_back", size=[t_back / 2, hw, b.height / 2], pos=[b.depth - t_back / 2, 0, b.height / 2], rgba=frame_rgba, **_BOX)
    for i in range(b.rows + 1):
        z = i * (b.drawer_h + b.shelf) + b.shelf / 2
        box.add_geom(name=f"box_shelf{i}", size=[hd, hw, b.shelf / 2], pos=[hd, 0, z], rgba=frame_rgba, **_BOX)
    for j in range(b.cols + 1):
        y = hw - b.divider / 2 - j * (b.drawer_w + b.divider)
        box.add_geom(name=f"box_div{j}", size=[hd, b.divider / 2, b.height / 2], pos=[hd, y, b.height / 2], rgba=frame_rgba, **_BOX)
    w, d, h, t = b.drawer_w, b.drawer_d, b.drawer_h, b.wall
    for did in b.ids():
        pull = r1c1_handle_box if did == "r1c1" and r1c1_handle_box is not None else b
        direction = np.array(pull.handle_direction)
        normal = np.array([-math.cos(pull.handle_angle), 0.0, math.sin(pull.handle_angle)])
        angle = (pull.handle_angle - math.pi / 2) / 2
        quat = [math.cos(angle), 0, math.sin(angle), 0]
        root = np.array([0.0, 0.0, h - pull.handle_root_below_top])
        handle_center = root + pull.handle_length / 2 * direction
        surface = (pull.handle_thickness / 2 + 0.0002) * normal
        mark = root + cabinet_m("handle_mark_from_root") * direction + surface
        label = handle_center + surface + [0, -(pull.handle_w - pull.label_w) / 2 + 0.010, 0]
        r, c = b.parse(did)
        body = spec.worldbody.add_body(name=f"drawer_{did}", pos=[x0, b.center_y(c), b.bottom_z(r)])
        j = body.add_joint(name=f"drawer_{did}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[-1, 0, 0], range=[0, b.max_pull + 0.01])
        j.damping = [5.0, 0, 0]
        j.frictionloss = 1.0
        j.limited = 1
        g = dict(rgba=clear_rgba, mass=0.03, **_BOX)
        body.add_geom(name=f"{did}_floor", size=[d / 2, w / 2, t / 2], pos=[d / 2, 0, t / 2], **g)
        body.add_geom(name=f"{did}_back", size=[t / 2, w / 2, h / 2], pos=[d - t / 2, 0, h / 2], **g)
        for s in (-1, 1):
            body.add_geom(name=f"{did}_side{'LR'[s > 0]}", size=[d / 2, t / 2, h / 2], pos=[d / 2, s * (w / 2 - t / 2), h / 2], **g)

        body.add_geom(name=f"{did}_front", size=[t / 2, w / 2, h / 2], pos=[t / 2, 0, h / 2], **g)
        # Rounded visual marker only: there is no evidence for a graspable hole.
        body.add_geom(
            name=f"{did}_face_mark",
            type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
            size=[cabinet_m("handle_mark_length") / 2, cabinet_m("handle_mark_width") / 2, 0.00025],
            pos=mark,
            quat=quat,
            rgba=[0.16, 0.19, 0.21, 0.65],
            contype=0,
            conaffinity=0,
            mass=1e-5,
        )
        handle = dict(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            contype=2,
            conaffinity=1,
            friction=[1.2, 0.01, 0.001],
            condim=4,
            rgba=[0.55, 0.62, 0.65, 0.45],
            mass=0.003,
        )
        body.add_geom(
            name=f"{did}_handle",
            size=[pull.handle_length / 2, pull.handle_w / 2, pull.handle_thickness / 2],
            pos=handle_center,
            quat=quat,
            **handle,
        )
        body.add_geom(
            name=f"{did}_label",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[pull.label_length / 2, pull.label_w / 2, 0.0002],
            pos=label,
            quat=quat,
            rgba=[0.96, 0.96, 0.93, 0.92],
            contype=0,
            conaffinity=0,
            mass=1e-5,
        )
        if did in tab_offsets:
            y, z = tab_offsets[did]
            # Rigid proxy of the printed tab (cad/parts.py su117_tab): glued foot on the panel, a shelf
            # filled down to the foot's bottom edge, and a vertical fin ahead of the existing handle.
            # Only the fin is a grasp surface.
            tab = {**handle, "rgba": [0.76, 0.36, 0.79, 1.0], "mass": 0.001}
            body.add_geom(name=f"{did}_tab_base", size=[.001, .014, .008], pos=[-.001, y, .009 + z], **tab)
            body.add_geom(name=f"{did}_tab_shelf", size=[.024, .012, .005], pos=[-.026, y, .006 + z], **tab)
            body.add_geom(name=f"{did}_tab_fin", size=[.007, .0015, .010], pos=[-.043, y, .021 + z], **tab)


def _add_finger_ext(spec: mujoco.MjSpec, ext: float, width: float = 0.018, thick: float = 0.006) -> None:
    """The printed finger sleeve: a box on each finger link carrying its tip ``ext`` further along flange +z, inner
    face coplanar with the pad (flange x = the finger's travel, the link origin on the pad plane at the stock tip)."""
    # Both finger links (vendor model): link x = across the finger, y = flange +z (towards the tip), z = the slide
    # axis pointing away from the other finger; origin on the pad plane at the stock tip. (MjSpec keeps their
    # orientation in ``alt``, so it is not read here; tests check the box in the flange frame.)
    for name in ("gripper_link1", "gripper_link2"):
        spec.body(name).add_geom(name=f"{name}_ext", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.0, ext / 2, thick / 2],
                                 size=[width / 2, ext / 2, thick / 2], rgba=[0.9, 0.9, 0.9, 1], friction=[1.2, 0.01, 0.001], mass=0.005)


def _add_board(spec: mujoco.MjSpec, cfg: SceneConfig) -> None:
    from ..calib import BOARD  # local import: calib pulls in cv2.aruco only when a board is used

    img = BOARD.image(px_per_m=4000)
    tex = spec.add_texture(name="charuco", type=mujoco.mjtTexture.mjTEXTURE_2D, width=img.shape[1], height=img.shape[0], nchannel=3)
    tex.data = np.repeat(img[..., None], 3, axis=2).tobytes()
    mat = spec.add_material(name="charuco", specular=0.0, shininess=0.0)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "charuco"
    w, h = BOARD.size
    thick = 0.002
    # Visual only (contype 0): a light plate must not disturb the arm dynamics or collide.
    kw = dict(type=mujoco.mjtGeom.mjGEOM_BOX, size=[w / 2, h / 2, thick / 2], material="charuco", contype=0, conaffinity=0, mass=1e-4)
    if cfg.board == "gripper":
        # Gripped across its long edge 1 cm deep: board plane spanned by flange y (long side) and
        # flange z (sticking out past the fingertips); its face normal is flange +x.
        rot = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)  # columns: board x,y,z in flange frame
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, rot.flatten())
        spec.body("link6").add_geom(name="board", pos=[0, 0, robot.FINGERTIP_Z - 0.01 + h / 2], quat=quat, **kw)
    elif cfg.board == "table":
        spec.worldbody.add_geom(name="board", pos=[cfg.board_xy[0], cfg.board_xy[1], thick / 2], **kw)
    else:
        raise ValueError(f"unknown board placement {cfg.board!r}")


def build_model(cfg: SceneConfig | None = None) -> mujoco.MjModel:
    return build_spec(cfg or SceneConfig()).compile()
