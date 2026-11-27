"""Workbench scene: table, PiPER-X at the origin, loose objects, an overhead Gemini 335 and a wrist
Gemini 305.

World frame == arm base frame: origin at the centre of the arm's mounting face, +x forward, +z up,
table top at z = 0. Keeping these identical means "base frame" coordinates from perception can be
sent to the arm without another transform.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from ..drawers import DrawerBox

REPO_ROOT = Path(__file__).resolve().parents[3]
PIPER_XML = REPO_ROOT / "assets" / "sim" / "piper_x" / "piper_x.xml"


@dataclass(frozen=True)
class SimObject:
    name: str
    shape: str  # "box" | "cylinder"
    size: tuple[float, ...]  # MuJoCo half-sizes: box (hx, hy, hz); cylinder (radius, half_height)
    rgba: tuple[float, float, float, float]
    xy: tuple[float, float]
    yaw: float = 0.0
    mass: float = 0.05
    z: float = 0.0  # height of the surface it rests on (a drawer floor); 0 = table

    @property
    def half_height(self) -> float:
        return self.size[2] if self.shape == "box" else self.size[1]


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
        gtype = mujoco.mjtGeom.mjGEOM_BOX if obj.shape == "box" else mujoco.mjtGeom.mjGEOM_CYLINDER
        size = list(obj.size) + [0.0] * (3 - len(obj.size))
        body.add_geom(name=obj.name, type=gtype, size=size, rgba=list(obj.rgba), mass=obj.mass, friction=[1.2, 0.01, 0.001], condim=4)

    if cfg.board is not None:
        _add_board(spec, cfg)
    if cfg.drawer_box is not None:
        _add_drawer_box(spec, cfg.drawer_box)
        # The position servo squeezes with kp x error: 200 N/m on a 6 mm tab is ~1 N and the tab slips
        # out when pulled. The real gripper closes with a set effort; this gives ~10 N (the force limit).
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


def _add_drawer_box(spec: mujoco.MjSpec, b: DrawerBox) -> None:
    frame_rgba, clear_rgba = [0.45, 0.80, 0.20, 1], [0.85, 0.90, 0.95, 0.35]
    x0, y0 = b.x_front, b.y_center
    box = spec.worldbody.add_body(name="drawer_box", pos=[x0, y0, 0])
    hw, hd = b.width / 2, b.depth / 2
    t_back = b.depth - b.drawer_d
    box.add_geom(name="box_back", size=[t_back / 2, hw, b.height / 2], pos=[b.depth - t_back / 2, 0, b.height / 2], rgba=[0.1, 0.1, 0.1, 1], **_BOX)
    for i in range(b.rows + 1):  # shelves
        z = i * (b.drawer_h + b.shelf) + b.shelf / 2
        box.add_geom(name=f"box_shelf{i}", size=[hd, hw, b.shelf / 2], pos=[hd, 0, z], rgba=frame_rgba, **_BOX)
    for j in range(b.cols + 1):  # side walls and dividers
        y = hw - b.divider / 2 - j * (b.drawer_w + b.divider)
        box.add_geom(name=f"box_div{j}", size=[hd, b.divider / 2, b.height / 2], pos=[hd, y, b.height / 2], rgba=frame_rgba, **_BOX)
    w, d, h, t = b.drawer_w, b.drawer_d, b.drawer_h, b.wall
    for did in b.ids():
        r, c = b.parse(did)
        body = spec.worldbody.add_body(name=f"drawer_{did}", pos=[x0, b.center_y(c), b.bottom_z(r)])
        j = body.add_joint(name=f"drawer_{did}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[-1, 0, 0], range=[0, b.max_pull + 0.01])
        j.damping = [5.0, 0, 0]
        j.frictionloss = 1.0  # ~1 N to start it sliding (待实测)
        j.limited = 1
        g = dict(rgba=clear_rgba, mass=0.03, **_BOX)
        body.add_geom(name=f"{did}_floor", size=[d / 2, w / 2, t / 2], pos=[d / 2, 0, t / 2], **g)
        body.add_geom(name=f"{did}_front", size=[t / 2, w / 2, h / 2], pos=[t / 2, 0, h / 2], **g)
        body.add_geom(name=f"{did}_back", size=[t / 2, w / 2, h / 2], pos=[d - t / 2, 0, h / 2], **g)
        for s in (-1, 1):
            body.add_geom(name=f"{did}_side{'LR'[s > 0]}", size=[d / 2, t / 2, h / 2], pos=[d / 2, s * (w / 2 - t / 2), h / 2], **g)
        body.add_geom(name=f"{did}_lip", size=[b.lip_out / 2, 0.035, 0.001], pos=[-b.lip_out / 2, 0, b.lip_z], **g)
        if r not in b.tab_rows:
            continue
        tab = dict(type=mujoco.mjtGeom.mjGEOM_BOX, contype=2, conaffinity=1, friction=[1.2, 0.01, 0.001], condim=4, rgba=[0.95, 0.5, 0.1, 1], mass=0.005)
        body.add_geom(name=f"{did}_tab", size=[b.tab_len / 2, b.tab_t / 2, b.tab_h / 2], pos=[-b.tab_len / 2, 0, b.lip_z + b.tab_h / 2], **tab)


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
