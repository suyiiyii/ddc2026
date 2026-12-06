"""The L1 boundary, v2: what the software (L2) asks the arm side to do.

Agreed 2026-12-05 (ddc-ops records/2026-12-05-1725-team-layering-consensus.md): L2 recognises and
chooses, L1 grasps "anything" at a base-frame position and places it "anywhere"; how it plans the
grasp is L1's business. v2 narrows L1 to five verbs over points and named poses only (no objects,
no language): pointing, "hand it to me" and "put it at my upper right" are composed in L2 (agent).
2026-12-05 主人定：先做一版看看，之后和 xushenglin 对。

Points are base-frame metres. ``Skills`` implements this on any ``Arm`` (the MuJoCo sim, option A
in records/2026-12-05-1750-sim-option-a.md); M2 adds one over the teammates' ROS 2 skills.
"""

from __future__ import annotations

from typing import Protocol


class Manipulator(Protocol):
    """Aligned with the PiPER-X SDK (pyAgxArm / agx_arm_ros; ddc-ops records/2026-12-05-2045-l1-interface-vs-piper-sdk.md):
    like the SDK, a failed action returns False instead of raising, and the reason is
    ``state()["arm_status"]`` (e.g. ``NO_SOLUTION`` for an unreachable target)."""

    def grasp(self, point, width: float, yaw: float = 0.0, force: float = 1.0, open_w: float | None = None) -> bool:
        """Open (to ``open_w`` m if given: the planner sizes it to the gap around the object), align over ``point`` (top-centre of the object), close across ``width`` m along
        base-frame ``yaw`` (the footprint's short axis, from perception) with ``force`` N (SDK
        ``move_gripper_m`` force), lift. True if held. ``yaw`` and ``yaw + pi`` grip the same (symmetric
        fingers): L1 takes whichever has a feasible vertical approach / descent / lift line
        (``ddc.feasibility``; ``Skills`` drives to the checked joints with ``move_j``)."""
        ...

    def release_at(self, point, yaw: float | None = None) -> bool:
        """Carry the held object over ``point``, lower it until its top-centre is there, let go, opening to the
        fingers' width on it + 1 cm (``skills.RELEASE_MARGIN_M``, the sweep the planner checks); turned to gripper
        ``yaw`` if given (the planner's heading for a narrow gap), else kept as carried.
        A taught pose name (e.g. ``"slot_1"``) releases at that pose instead."""
        ...

    def move_to(self, target) -> bool:
        """A named pose ("ready", "hand_over", "slot_1"...; SDK ``move_j``) or a point (``move_p``):
        hover the fingertips there, pointing down."""
        ...

    def stop(self) -> None:
        """E-stop holding position (SDK ``electronic_emergency_stop``); motions fail until ``resume()``."""
        ...

    def resume(self) -> bool:
        """Leave e-stop (SDK ``reset`` + ``enable``); True once the arm can move again."""
        ...

    def state(self) -> dict:
        """``arm_status``, ``motion_status`` (pyAgxArm enum names, ``robot.ARM_STATUS`` / ``MOTION_STATUS``),
        ``joints`` (6, rad), ``tcp_pose`` ([x, y, z, roll, pitch, yaw], m / rad, ZYX like the SDK's
        pose6), ``gripper_width`` (m) and ``gripper_force`` (N) (None without gripper feedback),
        ``holding`` (bool, inferred by L1: fingers stopped on something)."""
        ...
