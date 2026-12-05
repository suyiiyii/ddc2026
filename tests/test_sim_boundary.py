"""仿真只模拟硬件 (owner 2026-12-05): application code gets only what the real rig gives — camera frames
(colour + aligned depth + intrinsics), arm state, gripper feedback. Segmentation rendering, true object
poses, true camera poses and the MuJoCo world itself are for tests and evaluation only.

Scans ``src/ddc`` (``ddc/sim`` itself excluded) and ``scripts/`` for sim-privileged access:

- ``read_segmented`` / ``true_pose`` / ``object_pose`` anywhere;
- the MuJoCo world (``SimWorld``): ``<x>.world`` where ``x`` is a rig, arm or camera (``rig.world``,
  ``self.skills.arm.world``, ``self.camera.world``), ``<anything>.world.<SimWorld member>`` (``r.world.data``),
  ``getattr(x, "world")``;
- importing ``ddc.sim`` (``from .sim...``, ``from . import sim``, ``from ddc import sim``, ``import ddc.sim``,
  ``importlib.import_module("ddc.sim...")`` / ``__import__``) or ``mujoco``.

``ALLOWED`` / ``SCRIPTS_ALLOWED`` list each file that may touch some of it and why; anything new fails here.
(``WorldModel`` is also reached as ``.world``; its members do not overlap ``SIMWORLD_MEMBERS``.)
"""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "ddc"
PRIVILEGED_ATTRS = {"read_segmented", "true_pose", "object_pose"}
SIMWORLD_MEMBERS = {"data", "model", "cfg", "settle", "step", "arm", "cameras", "close", "time", "add_step_hook", "remove_step_hook"}
SIM = "SimWorld"

ALLOWED = {
    # Assembles the sim rig: builds the SimWorld and runs the sim calibrations (sim.world.calibrated_overhead /
    # calibrated_wrist) on its scene config (self.world.cfg: the camera mounts, not a measurement).
    "backend.py": {"ddc.sim", SIM},
    # Prints the sim calibration's error against the true camera pose (evaluation output, not used), and in sim
    # aims the arm at the board using the scene's board_xy (rig.world.cfg) - the operator's job on hardware.
    "calibrate.py": {"true_pose", SIM},
    # Harness around the agent: settle physics before the first look, third-person recording.
    "assistant.py": {SIM},
    # Sim preview pane and wall-clock pacing of the sim clock (UI, not perception).
    "console.py": {"mujoco", SIM},
    # Cabinet dimensions (data), and the drawer CLI's sim check of how far a drawer moved (evaluation).
    "drawers.py": {"ddc.sim", SIM},
    # Regression benchmark: judges each run on sim ground truth (evaluation, like scripts/eval_perception.py), and
    # opens clutter scenes with the committed layout (sim.scene's cache, so every machine benches the same desk).
    "bench.py": {"ddc.sim", "object_pose", SIM},
    # Sim-only find -> point demo: builds its own SimWorld and records video.
    "demo.py": {"ddc.sim", "mujoco", SIM},
}

SCRIPTS_ALLOWED = {
    # Evaluation of the fast layer against segmentation-rendering ground truth.
    "eval_perception.py": {SIM, "read_segmented", "true_pose"},
    # Gripper physics check: grasps each tool at its true pose on purpose (tests the fingers, not perception);
    # Skills needs some extrinsics and never uses them here.
    "tool_physics_check.py": {"ddc.sim", "object_pose", "true_pose"},
    # Sim experiments that build scenes, drive MuJoCo directly and judge on ground truth (drawer physics, tool-grasp
    # trials and their web views, clutter scene generation / motion / reports, drawer renders); none runs in the app.
    "drawer_physics_check.py": {SIM, "ddc.sim", "mujoco", "object_pose", "true_pose"},
    "tool_grasp_trials.py": {SIM, "ddc.sim", "mujoco", "true_pose"},
    "export_drawer_web.py": {SIM, "ddc.sim", "mujoco"},
    "render_drawer_sim.py": {SIM, "ddc.sim", "mujoco"},
    "clutter_motion.py": {"ddc.sim", "mujoco"},
    "clutter_scene.py": {"ddc.sim", "mujoco"},
    "clutter_report.py": {"ddc.sim"},
    "clutter_execute.py": {"mujoco"},
    "clutter_trials.py": {"mujoco"},
    "tool_grasp_trace.py": {"mujoco"},
    # Grasp-network comparison: ground-truth masks so every variant sees the same objects, turns objects for the
    # scene variants, restores the physics state between trials, judges the lift on true poses; the wrist view's
    # extrinsics are the camera's true pose (a perfect hand-eye result). The planning code it calls sees none of it.
    "grasp_net_eval.py": {SIM, "mujoco", "object_pose", "read_segmented", "true_pose"},
    "tool_grasp_web.py": {"mujoco"},
    # Tidy-desk QUBO demo: clutter layout from the scene generator, overlay drawn with the true camera pose.
    "arrange_demo.py": {"ddc.sim", "true_pose"},
}


def _name(node: ast.AST) -> str:
    """Last name of an expression: ``self.skills.arm`` -> "arm", ``rig`` -> "rig"."""
    return node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else ""


def _sim_module(mod: str, level: int) -> bool:
    return mod == "ddc.sim" or mod.startswith("ddc.sim.") or (level > 0 and (mod == "sim" or mod.startswith("sim.")))


def _uses(tree: ast.AST) -> set[str]:
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if node.attr in PRIVILEGED_ATTRS:
                out.add(node.attr)
            if node.attr == "world" and any(k in _name(node.value).lower() for k in ("rig", "arm", "cam")):
                out.add(SIM)
            if node.attr in SIMWORLD_MEMBERS and isinstance(node.value, ast.Attribute) and node.value.attr == "world":
                out.add(SIM)
        elif isinstance(node, ast.Call):
            f, args = node.func, node.args
            if _name(f) == "getattr" and len(args) >= 2 and isinstance(args[1], ast.Constant) and args[1].value == "world":
                out.add(SIM)
            if _name(f) in ("import_module", "__import__") and args and isinstance(args[0], ast.Constant) and isinstance(args[0].value, str):
                v = args[0].value
                if "ddc.sim" in v or v.startswith(".sim"):
                    out.add("ddc.sim")
                if v.split(".")[0] == "mujoco":
                    out.add("mujoco")
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] == "mujoco":
                    out.add("mujoco")
                if _sim_module(a.name, 0):
                    out.add("ddc.sim")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if _sim_module(mod, node.level) or (mod in ("", "ddc") and any(a.name == "sim" for a in node.names)):
                out.add("ddc.sim")
            if mod.split(".")[0] == "mujoco":
                out.add("mujoco")
    return out


def _scan(paths, base: Path, allowed: dict) -> dict:
    bad = {}
    for path in sorted(paths):
        rel = str(path.relative_to(base))
        extra = _uses(ast.parse(path.read_text())) - allowed.get(rel, set())
        if extra:
            bad[rel] = sorted(extra)
    return bad


def test_app_code_never_reads_sim_privileges():
    bad = _scan((p for p in SRC.rglob("*.py") if p.relative_to(SRC).parts[0] != "sim"), SRC, ALLOWED)
    assert not bad, f"sim-privileged access outside the allow-list (仿真只模拟硬件): {bad}"


def test_scripts_touch_sim_privileges_only_where_allowed():
    bad = _scan((ROOT / "scripts").rglob("*.py"), ROOT / "scripts", SCRIPTS_ALLOWED)
    assert not bad, f"script with sim-privileged access missing from SCRIPTS_ALLOWED: {bad}"


def test_guard_catches_the_old_cheats():
    old = """
from .world import FastPerception
fast = FastPerception(w, rig.cameras["overhead"].read_segmented, rig.cameras["overhead"].true_pose())
x = rig.world.data.qpos
y = getattr(skills.arm, "world", None).object_pose("mug")
"""
    assert _uses(ast.parse(old)) == {"read_segmented", "true_pose", SIM, "object_pose"}


def test_guard_catches_indirect_access():
    holes = [
        ("q = self.skills.arm.world.data.qpos", SIM),
        ("w = self.camera.world", SIM),
        ("from . import sim", "ddc.sim"),
        ("from ddc import sim", "ddc.sim"),
        ("import importlib\nm = importlib.import_module('ddc.sim.world')", "ddc.sim"),
        ("r = rig\nr.world.settle(0.3)", SIM),
    ]
    for src, token in holes:
        assert token in _uses(ast.parse(src)), src
    # The world model is fine: agent.world / self.world reads of WorldModel members do not trip it.
    assert not _uses(ast.parse("agent.world.objects()\nself.world.hold('A')\nrl.world(ev)\nfrom .world import WorldModel"))
