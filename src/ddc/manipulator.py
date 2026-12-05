"""The L1 boundary: what the software (L2) asks the arm side to do.

Agreed 2026-12-05 (ddc-ops records/2026-12-05-1725-team-layering-consensus.md): L2 recognises and
chooses, L1 grasps "anything" at a base-frame position and places it "anywhere"; how it plans the
grasp is L1's business. ``Skills`` already implements this on any ``Arm`` (the MuJoCo sim, option
A in records/2026-12-05-1750-sim-option-a.md). M2 adds an implementation that calls the teammates'
ROS 2 skills on the S100P.
"""

from __future__ import annotations

from typing import Protocol

from .perception import Located


class Manipulator(Protocol):
    holding: bool  # something is in the gripper

    def pick(self, target: Located) -> bool:
        """Grasp the object whose top-centre is ``target.position`` (base frame, m)."""
        ...

    def place(self, xy, height: float = 0.0) -> bool:
        """Put the held object down at base-frame ``xy`` and let go."""
        ...

    def point_at(self, target: Located) -> bool: ...

    def hand_over(self) -> bool:
        """Bring the held object to the person and let go."""
        ...

    def go_ready(self) -> bool: ...

