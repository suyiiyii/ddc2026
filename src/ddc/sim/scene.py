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


# Datasheet values (Orbbec Gemini 330 series V1.6, Gemini 305 V1.1) at the colour modes we will use.
# Full resolution matters: hand-eye calibration at 640x360 was ~10x less accurate (sim-measured).
GEMINI_335 = CameraMount("overhead", 1280, 720, fovy_deg=55.0, min_depth=0.10, max_depth=3.0)
GEMINI_305 = CameraMount("wrist", 1280, 800, fovy_deg=68.0, min_depth=0.04, max_depth=0.6)


def default_objects() -> list[SimObject]:
    return [
        SimObject("red_block", "box", (0.02, 0.02, 0.02), (0.85, 0.15, 0.15, 1), (0.30, 0.10)),
        SimObject("blue_cylinder", "cylinder", (0.018, 0.035), (0.15, 0.30, 0.85, 1), (0.25, -0.12)),
        SimObject("green_block", "box", (0.03, 0.015, 0.015), (0.15, 0.70, 0.25, 1), (0.40, -0.02), yaw=0.6),
        SimObject("yellow_block", "box", (0.015, 0.015, 0.025), (0.95, 0.80, 0.10, 1), (0.20, 0.20)),
    ]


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


@dataclass
class SceneConfig:
    objects: list[SimObject] = field(default_factory=default_objects)
    # Overhead camera: above and slightly in front of the workspace, looking down at the target.
    overhead_pos: tuple[float, float, float] = (0.55, 0.0, 0.75)
    overhead_target: tuple[float, float, float] = (0.30, 0.0, 0.0)
    # Wrist camera on the gripper housing, offset along flange +y (perpendicular to finger travel)
    # and tilted so its optical axis crosses the tool axis this far beyond the fingertips.
    wrist_offset: tuple[float, float, float] = (0.0, 0.06, 0.07)
    wrist_look_ahead: float = 0.12
    # ChArUco calibration board: None, "gripper" (held by the fingers, for the overhead camera) or
    # "table" (lying at board_xy, for the wrist camera).
    board: str | None = None
    board_xy: tuple[float, float] = (0.30, 0.0)
    table_size: tuple[float, float] = (0.9, 1.0)  # x, y extent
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
        rgba=[0.72, 0.62, 0.50, 1],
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
                    condim=4,
                    contype=1 if part.collision else 0,
                    conaffinity=1 if part.collision else 0,
                )
        else:
            gtype = mujoco.mjtGeom.mjGEOM_BOX if obj.shape == "box" else mujoco.mjtGeom.mjGEOM_CYLINDER
            size = list(obj.size) + [0.0] * (3 - len(obj.size))
            body.add_geom(name=obj.name, type=gtype, size=size, rgba=list(obj.rgba), mass=obj.mass, friction=[1.2, 0.01, 0.001], condim=4)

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
            if g.name in names or (g.name == "" and g.parent.name in names):
                g.solref = [0.004, 1.0]

    # Wrist camera rides on link6 (flange frame). MuJoCo cameras look along their -z.
    link6 = spec.body("link6")
    off = np.asarray(cfg.wrist_offset)
    target = np.array([0.0, 0.0, 0.1425 + cfg.wrist_look_ahead])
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
            # Rigid, folded-card proxy: glued foot on the panel, low horizontal shelf and a
            # vertical fin ahead of the existing handle. Only the fin is a grasp surface.
            tab = {**handle, "rgba": [0.76, 0.36, 0.79, 1.0], "mass": 0.001}
            body.add_geom(name=f"{did}_tab_base", size=[.001, .014, .008], pos=[-.001, y, .009 + z], **tab)
            body.add_geom(name=f"{did}_tab_shelf", size=[.024, .012, .001], pos=[-.026, y, .010 + z], **tab)
            body.add_geom(name=f"{did}_tab_fin", size=[.007, .0015, .010], pos=[-.043, y, .021 + z], **tab)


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
        spec.body("link6").add_geom(name="board", pos=[0, 0, 0.1425 - 0.01 + h / 2], quat=quat, **kw)
    elif cfg.board == "table":
        spec.worldbody.add_geom(name="board", pos=[cfg.board_xy[0], cfg.board_xy[1], thick / 2], **kw)
    else:
        raise ValueError(f"unknown board placement {cfg.board!r}")


def build_model(cfg: SceneConfig | None = None) -> mujoco.MjModel:
    return build_spec(cfg or SceneConfig()).compile()
