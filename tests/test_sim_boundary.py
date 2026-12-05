"""仿真只模拟硬件 (owner 2026-12-05): application code gets only what the real rig gives — camera frames
(colour + aligned depth + intrinsics), arm state, gripper feedback. Segmentation rendering, true object
poses, true camera poses and the MuJoCo world itself are for tests and evaluation only.

Scans ``src/ddc`` (``ddc/sim`` itself excluded) for sim-privileged access. ``ALLOWED`` lists each file
that may touch some of it and why; anything new fails here.
"""

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "ddc"
PRIVILEGED_ATTRS = {"read_segmented", "true_pose", "object_pose"}

ALLOWED = {
    # Assembles the sim rig: builds the SimWorld and runs the sim calibration (sim.world.calibrated_overhead).
    "backend.py": {"ddc.sim"},
    # Prints the sim calibration's error against the true camera pose (evaluation output, not used).
    "calibrate.py": {"true_pose", "rig.world"},
    # Harness around the agent: settle physics before the first look, third-person recording.
    "assistant.py": {"rig.world"},
    # Sim preview pane and wall-clock pacing of the sim clock (UI, not perception).
    "console.py": {"mujoco", "arm.world"},
    # Cabinet dimensions (data), and the drawer CLI's sim check of how far a drawer moved (evaluation).
    "drawers.py": {"ddc.sim", "rig.world"},
    # Regression benchmark: judges each run on sim ground truth (evaluation, like scripts/eval_perception.py).
    "bench.py": {"object_pose", "rig.world"},
    # Sim-only find -> point demo: builds its own SimWorld and records video.
    "demo.py": {"ddc.sim", "mujoco"},
}


def _uses(tree: ast.AST) -> set[str]:
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if node.attr in PRIVILEGED_ATTRS:
                out.add(node.attr)
            elif node.attr == "world" and isinstance(node.value, ast.Name) and node.value.id in ("rig", "arm"):
                out.add(f"{node.value.id}.world")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr":
            if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and node.args[1].value == "world":
                out.add("arm.world")
        elif isinstance(node, ast.Import):
            out |= {"mujoco" for a in node.names if a.name.split(".")[0] == "mujoco"}
            out |= {"ddc.sim" for a in node.names if a.name.startswith("ddc.sim")}
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if (node.level and (mod == "sim" or mod.startswith("sim."))) or mod.startswith("ddc.sim"):
                out.add("ddc.sim")
            if mod.split(".")[0] == "mujoco":
                out.add("mujoco")
    return out


def test_app_code_never_reads_sim_privileges():
    bad = {}
    for path in sorted(SRC.rglob("*.py")):
        rel = path.relative_to(SRC)
        if rel.parts[0] == "sim":
            continue
        extra = _uses(ast.parse(path.read_text())) - ALLOWED.get(str(rel), set())
        if extra:
            bad[str(rel)] = sorted(extra)
    assert not bad, f"sim-privileged access outside the allow-list (仿真只模拟硬件): {bad}"


def test_guard_catches_the_old_cheats():
    old = """
from .world import FastPerception
fast = FastPerception(w, rig.cameras["overhead"].read_segmented, rig.cameras["overhead"].true_pose())
x = rig.world.data.qpos
y = getattr(skills.arm, "world", None).object_pose("mug")
"""
    assert _uses(ast.parse(old)) == {"read_segmented", "true_pose", "rig.world", "arm.world", "object_pose"}
