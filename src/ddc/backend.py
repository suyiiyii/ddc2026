"""One switch between the MuJoCo sim and the hardware: ``open_rig("sim" | "real")``.

Real-backend settings come from the environment so the same command lines work on every machine::

    DDC_CAN_CHANNEL=can0  DDC_CAN_INTERFACE=socketcan  DDC_FIRMWARE=auto
    DDC_OVERHEAD_SERIAL=...  DDC_WRIST_SERIAL=...      (python -m ddc.selfcheck lists serials)
    DDC_OVERHEAD_MODE=1280x720@30  DDC_WRIST_MODE=1280x800@30
    DDC_SPEED_PERCENT=30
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

    def T_base_overhead(self, path: Path = calib.DEFAULT_PATH) -> np.ndarray:
        """Calibrated overhead extrinsics; the sim falls back to ground truth when uncalibrated."""
        if Path(path).exists() and "T_base_overhead" in (c := calib.load(path)):
            return c["T_base_overhead"]
        if self.world is not None:
            return self.cameras["overhead"].true_pose()
        raise FileNotFoundError(f"{path}: run `python -m ddc.calibrate overhead --backend real` first")

    def close(self) -> None:
        for fn in reversed(self._closers):
            fn()


def _mode(s: str) -> tuple[int, int, int]:
    wh, fps = s.split("@")
    w, h = wh.split("x")
    return int(w), int(h), int(fps)


def open_rig(backend: str, board: str | None = None, drawers: bool = False) -> Rig:
    """``board`` (sim only): place the calibration board on the "gripper" or the "table".
    ``drawers`` (sim only): put the drawer parts box (``ddc.drawers.DrawerBox``) on an empty table."""
    if backend == "sim":
        from .sim.scene import SceneConfig
        from .sim.world import SimWorld

        if drawers:
            from .drawers import DrawerBox

            world = SimWorld(SceneConfig(objects=[], drawer_box=DrawerBox(), wrist_camera_geom=True))
        else:
            world = SimWorld(SceneConfig(board=board, objects=[]) if board else None)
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

    raise ValueError(f"backend must be 'sim' or 'real', got {backend!r}")
