"""Exercise the unchanged top-down picker against every object in the detailed tools scene.

This bypasses perception so the report isolates geometry, gripper-width and MuJoCo contact limits.
Use the recorded VLM assistant demo separately for end-to-end perception evidence.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ddc import poses
from ddc.perception import ColorDetector, Located
from ddc.sim.scene import SceneConfig, tool_objects
from ddc.sim.world import SimWorld
from ddc.skills import Skills


@dataclass
class Result:
    object: str
    short_side_mm: float
    top_mm: float
    pick_returned: bool
    held: bool
    gripper_width_mm: float
    lift_mm: float
    evidence: str


def check(obj) -> Result:
    world = SimWorld(SceneConfig(objects=[obj]))
    try:
        world.settle(0.3)
        before = world.object_pose(obj.name)[:3, 3].copy()
        top_z = obj.z + 2 * obj.half_height
        short_side = min(2 * obj.size[0], 2 * obj.size[1])
        target = Located(
            position=np.array([before[0], before[1], top_z]),
            top_z=top_z,
            n_points=1,
            length=max(2 * obj.size[0], 2 * obj.size[1]),
            width=short_side,
            grasp_yaw=obj.yaw + np.pi / 2,
        )
        cam = world.cameras["overhead"]
        skills = Skills(world.arm, cam, cam.true_pose(), ColorDetector(), poses=poses.load(Path("/nonexistent")))
        picked = skills.grasp(target.position, target.width, target.grasp_yaw)
        after = world.object_pose(obj.name)[:3, 3]
        width = world.arm.gripper_width()
        lift = float(after[2] - before[2])
        if short_side > 0.08:
            evidence = "refused: detected short side exceeds unchanged 80 mm limit"
        elif picked and lift > 0.02:
            evidence = "passed: gripper remained blocked on the object and lifted it"
        elif width <= 0.0035:
            evidence = "failed: jaws closed through/around the target without holding it"
        else:
            evidence = "failed: contact did not survive the top-down lift"
        return Result(obj.name, short_side * 1000, top_z * 1000, picked, skills.holding, width * 1000, lift * 1000, evidence)
    finally:
        world.close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    results = [check(obj) for obj in tool_objects()]
    rows = [asdict(result) for result in results]
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    if args.json:
        args.json.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
