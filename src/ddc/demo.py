"""Run the find -> point pipeline in sim and save what happened.

    uv run python -m ddc.demo "红色方块" --out recordings/demo
    uv run python -m ddc.demo "the thing next to the yellow block" --detector vlm   # needs DDC_VLM_* env

Writes overhead.png (detection overlay), wrist.png (wrist camera after pointing) and run.mp4
(third-person view of the whole motion).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import mujoco
import numpy as np

from .perception import ColorDetector
from .sim.world import SimWorld, calibrated_overhead
from .skills import Skills


class Recorder:
    """Renders a third-person view every ``every`` physics steps into an MP4."""

    def __init__(self, world: SimWorld, path: Path, fps: int = 30, size=(640, 480), azimuth: float = 215):
        self.world = world
        self.renderer = mujoco.Renderer(world.model, size[1], size[0])
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = [0.25, 0.0, 0.1]
        self.cam.distance = 1.1
        self.cam.azimuth = azimuth
        self.cam.elevation = -30
        self.every = max(1, round(1 / (fps * world.model.opt.timestep)))
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        self._n = 0
        world.add_step_hook(self._on_step)

    def _on_step(self) -> None:
        self._n += 1
        if self._n % self.every == 0:
            self.renderer.update_scene(self.world.data, camera=self.cam)
            self.writer.write(cv2.cvtColor(self.renderer.render(), cv2.COLOR_RGB2BGR))

    def close(self) -> None:
        self.writer.release()
        self.renderer.close()


def annotate(rgb: np.ndarray, bbox, text: str) -> np.ndarray:
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    x0, y0, x1, y1 = bbox
    cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), (0, 255, 0), 2)
    cv2.putText(img, text, (x0, max(12, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description="find -> point demo in sim")
    ap.add_argument("query")
    ap.add_argument("--out", type=Path, default=Path("recordings/demo"))
    ap.add_argument("--detector", choices=["color", "vlm"], default="color")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    world = SimWorld()
    rec = Recorder(world, args.out / "run.mp4")
    try:
        world.settle(0.3)
        cam = world.cameras["overhead"]
        if args.detector == "vlm":
            from .vlm import VLMDetector

            detector = VLMDetector.from_env()
        else:
            detector = ColorDetector()
        skills = Skills(world.arm, cam, calibrated_overhead(world.cfg), detector)
        res = skills.find(args.query)
        if res is None:
            print(f"not found: {args.query!r}")
            return
        p = res.located.position
        label = f"{res.detection.label} ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})"
        cv2.imwrite(str(args.out / "overhead.png"), annotate(res.frame.rgb, res.detection.bbox, label))
        print(f"found {label}")
        ok = skills.move_to(res.located.position + (0, 0, skills.ws.hover_clearance))
        print("pointed" if ok else "move_to refused/unreachable")
        world.settle(0.5)
        wrist = world.cameras["wrist"].read()
        cv2.imwrite(str(args.out / "wrist.png"), cv2.cvtColor(wrist.rgb, cv2.COLOR_RGB2BGR))
        skills.move_to("ready")
        world.settle(0.3)
    finally:
        rec.close()
        world.close()
    print(f"saved to {args.out}/")


if __name__ == "__main__":
    main()
