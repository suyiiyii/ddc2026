"""One switch between the MuJoCo sim and the hardware: ``open_rig("sim" | "real" | "ros-readonly" | "ros")``.

``ros-readonly`` reads the wrist camera and arm state from the teammate's ROS 2 topics on the S100P
and never moves the arm (``ros_backend.ReadOnlyArm``); the wrist camera stands in for the overhead
one, with extrinsics recomputed from the live flange pose on every look. ``ros`` is the same rig with
an arm that moves (``ros_backend.RosArm``, through the agx_arm_ros driver); it needs
``confirm_motion=True`` (``--i-am-at-estop``: someone stands at the e-stop), see docs/real-arm.md.

Real-backend settings come from the environment so the same command lines work on every machine::

    DDC_CAN_CHANNEL=can0  DDC_CAN_INTERFACE=socketcan  DDC_FIRMWARE=auto
    DDC_OVERHEAD_SERIAL=...  DDC_WRIST_SERIAL=...      (python -m ddc.selfcheck lists serials)
    DDC_OVERHEAD_MODE=1280x720@30  DDC_WRIST_MODE=1280x800@30
    DDC_SPEED_PERCENT=30
    DDC_ROS_SPEED_SCALE=0.15 (ros: joint speed x 3 rad/s, at most 0.3)  DDC_ROS_GRIP_FORCE_MAX=1.5 (N)
    DDC_ROS_ZONE=calib/zone.json   (ros: the owner's palm-follow zone, used if the file exists)
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import calib
from .interfaces import Arm, Camera


@dataclass
class Rig:
    backend: str
    arm: Arm
    cameras: dict[str, Camera]
    world: object | None = None  # SimWorld for the sim backend (ground truth, stepping)
    _closers: list[Callable[[], None]] = field(default_factory=list)
    live_extrinsics: Callable[[], np.ndarray] | None = None  # "overhead" camera rides on the arm
    _sim_T: np.ndarray | None = None  # sim: overhead extrinsics from the sim calibration run

    def T_base_overhead(self, path: Path | None = None) -> np.ndarray | Callable[[], np.ndarray]:
        """Calibrated overhead extrinsics from ``path`` (default: calib/handeye.json on hardware). The sim,
        without a path, calibrates like the real rig (board in the gripper, once per rig), never reading the
        camera's true pose. A camera on the arm gets a callable instead, evaluated per frame by ``Skills``."""
        if self.live_extrinsics is not None:
            return self.live_extrinsics
        if path is None and self.world is not None:
            if self._sim_T is None:
                from .sim.world import calibrated_overhead

                self._sim_T = calibrated_overhead(self.world.cfg)
            return self._sim_T
        path = calib.DEFAULT_PATH if path is None else path
        if Path(path).exists() and "T_base_overhead" in (c := calib.load(path)):
            return c["T_base_overhead"]
        raise FileNotFoundError(f"{path}: run `python -m ddc.calibrate overhead --backend real` first")

    def T_base_wrist(self, path: Path | None = None) -> Callable[[], np.ndarray]:
        """The wrist camera's extrinsics, evaluated per frame: the flange pose times the calibrated
        ``T_flange_wrist`` (sim: calibrated like the real rig, never the true mount; hardware: ``path``,
        default calib/handeye.json from ``python -m ddc.calibrate wrist``)."""
        if path is None and self.world is not None:
            from .sim.world import calibrated_wrist

            T = calibrated_wrist(self.world.cfg)
        else:
            T = calib.load(calib.DEFAULT_PATH if path is None else path)["T_flange_wrist"]
        return lambda: self.arm.flange_pose() @ T

    def close(self) -> None:
        for fn in reversed(self._closers):
            fn()


def _drawer_sim_objects(box, inventory):
    from .sim.scene import SimObject

    colours = (
        (("红", "red"), (0.85, 0.15, 0.15, 1.0)),
        (("蓝", "blue"), (0.15, 0.30, 0.85, 1.0)),
        (("黄", "yellow"), (0.95, 0.80, 0.10, 1.0)),
        (("绿", "green"), (0.15, 0.70, 0.25, 1.0)),
    )
    objects = []
    for drawer_id, items in sorted(inventory.items.items()):
        if not items:
            continue
        if len(items) != 1:
            raise ValueError(f"sim drawer {drawer_id} must contain exactly one item, got {len(items)}")
        row, col = box.parse(drawer_id)
        label = items[0].lower()
        rgba = next(
            (colour for words, colour in colours if any(word in label for word in words)),
            (0.55, 0.55, 0.55, 1.0),
        )
        # The planned grasp is 70 mm in front of the box after a 120 mm pull, so the closed-drawer
        # position is 50 mm behind the front. One 30 mm block per drawer is the documented demo setup.
        xy = (box.x_front + box.max_pull - 0.07, box.center_y(col))
        objects.append(
            SimObject(
                f"drawer_item_{drawer_id}",
                "box",
                (0.015, 0.015, 0.015),
                rgba,
                xy,
                z=box.floor_z(row),
            )
        )
    return objects


def _mode(s: str) -> tuple[int, int, int]:
    wh, fps = s.split("@")
    w, h = wh.split("x")
    return int(w), int(h), int(fps)


def open_rig(backend: str, board: str | None = None, drawers: bool = False, scene: str = "default",
             seed: int | None = None, table: str | None = None, confirm_motion: bool = False) -> Rig:
    """``board`` (sim only): place the calibration board on the "gripper" or the "table".
    ``drawers``: enable drawer skills; sim also populates the box from ``calib/inventory.json``.
    ``scene``: keep the legacy tabletop by default, or opt into the detailed ``tools`` scene, the
    ``real`` scene (scanned / modelled meshes of the bench tools) or the ``clutter`` messy desk.
    ``seed``: clutter layout (default ``CLUTTER_SEED``). ``table``: "wood" or "black" (the venue desk);
    default black for clutter, wood otherwise."""
    if scene not in ("default", "tools", "real", "clutter"):
        raise ValueError(f"unknown scene {scene!r}; use 'default', 'tools', 'real' or 'clutter'")
    if scene != "default" and (backend != "sim" or board is not None or drawers):
        raise ValueError("the detailed tools scene is available only in plain sim tabletop mode")
    if backend == "sim":
        from .sim.scene import (CLUTTER_SEED, DRAWER_OVERHEAD, TABLE_COLOURS, SceneConfig, clutter_objects, real_objects,
                                tool_objects, venue_overhead)
        from .sim.world import SimWorld

        rgba = {"table_rgba": TABLE_COLOURS[table or ("black" if scene == "clutter" else "wood")]}
        if mount := os.environ.get("DDC_SIM_OVERHEAD"):  # "x,height,tilt_deg" of the overhead camera (venue_overhead)
            rgba["overhead_pos"], rgba["overhead_target"] = venue_overhead(*map(float, mount.split(",")))

        if drawers:
            from .drawers import DrawerBox, Inventory

            box = DrawerBox()
            world = SimWorld(
                SceneConfig(
                    objects=_drawer_sim_objects(box, Inventory()),
                    drawer_box=box,
                    wrist_camera_geom=True,
                    **({k: v for k, v in rgba.items() if k != "table_rgba"}
                       or dict(zip(("overhead_pos", "overhead_target"), DRAWER_OVERHEAD))),
                )
            )
        elif scene == "tools":
            world = SimWorld(SceneConfig(objects=tool_objects(), **rgba))
        elif scene == "real":
            world = SimWorld(SceneConfig(objects=real_objects(), **rgba))
        elif scene == "clutter":
            objs = clutter_objects(CLUTTER_SEED if seed is None else seed)
            world = SimWorld(SceneConfig(objects=objs, pile_contacts=True, **rgba))
        else:
            world = SimWorld(SceneConfig(board=board, objects=[], **rgba) if board else SceneConfig(**rgba))
        return Rig("sim", world.arm, world.cameras, world, [world.close])

    if backend == "real":
        from .real.arm import PiperArm
        from .real.camera import OrbbecCamera

        env = os.environ.get
        arm = PiperArm(
            channel=env("DDC_CAN_CHANNEL", "can0"),
            interface=env("DDC_CAN_INTERFACE", "socketcan"),
            firmware=env("DDC_FIRMWARE", "auto"),
            speed_percent=int(env("DDC_SPEED_PERCENT", "30")),
        )
        rig = Rig("real", arm, {}, None, [arm.close])
        try:
            for name, mode, depth in [("overhead", "1280x720@30", (0.1, 3.0)), ("wrist", "1280x800@30", (0.04, 0.6))]:
                w, h, fps = _mode(env(f"DDC_{name.upper()}_MODE", mode))
                cam = OrbbecCamera(name, env(f"DDC_{name.upper()}_SERIAL"), w, h, fps, *depth)
                rig.cameras[name] = cam
                rig._closers.append(cam.close)
        except Exception:
            rig.close()
            raise
        return rig

    if backend in ("ros-readonly", "ros"):
        from .ros_backend import ZONE_PATH, ReadOnlyArm, RosArm, RosArmState, RosCamera

        if backend == "ros" and not confirm_motion:
            raise ValueError("backend 'ros' moves the real arm: confirm someone is at the e-stop (--i-am-at-estop)")
        T_flange_wrist = calib.load()["T_flange_wrist"]  # copy of the teammate's calib/handeye.json
        env = os.environ.get
        scale = float(env("DDC_ROS_SPEED_SCALE", "0.15"))
        if backend == "ros" and not 0 < scale <= RosArm.MAX_SPEED_SCALE:  # before any ROS node exists
            raise ValueError(f"DDC_ROS_SPEED_SCALE must be in (0, {RosArm.MAX_SPEED_SCALE}], got {scale}")
        arm = (RosArm(RosArmState(), zone=env("DDC_ROS_ZONE", str(ZONE_PATH)), camera=T_flange_wrist[:3, 3], speed_scale=scale,
                      grip_force=(0.5, float(env("DDC_ROS_GRIP_FORCE_MAX", "1.5"))))
               if backend == "ros" else ReadOnlyArm(RosArmState()))
        try:
            cam = RosCamera("wrist", "/wrist")
        except Exception:
            arm.close()
            raise
        return Rig(backend, arm, {"overhead": cam}, None, [arm.close, cam.close],
                   live_extrinsics=lambda: arm.flange_pose() @ T_flange_wrist)

    raise ValueError(f"backend must be 'sim', 'real', 'ros-readonly' or 'ros', got {backend!r}")
