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
    def grasp(self, point, width: float, yaw: float = 0.0) -> bool:
        """Open, align over ``point`` (top-centre of the object), close across ``width`` m along
        base-frame ``yaw`` (the footprint's short axis, from perception), lift. True if held."""
        ...

    def release_at(self, point) -> bool:
        """Carry the held object over ``point``, lower it until its top-centre is there, let go.
        A taught pose name (e.g. ``"slot_1"``) releases at that pose instead."""
        ...

    def move_to(self, target) -> bool:
        """A named pose ("ready", "hand_over", "slot_1"...) or a point: hover the fingertips there,
        pointing down."""
        ...

    def stop(self) -> None: ...

    def state(self) -> dict:
        """At least ``moving``, ``holding``, ``error`` (None or a reason) and ``tcp_pose`` (4x4 as lists)."""
        ...
