"""Printed / cut parts for the drawer box demo. Regenerate: see cad/README.md.

Units mm. Every dimension of the box, its drawers and the arm base that was not measured is a
parameter at the top, marked 待实测 in cad/README.md. Axes per part are given in its docstring.
"""

from __future__ import annotations

import sys
from pathlib import Path

from build123d import (
    Align, Box, BuildPart, BuildSketch, Cylinder, Locations, Mode, Plane, Polygon, Pos, export_step, export_stl, extrude,
)

# -- measured on nothing yet: catalogue values / guesses (待实测) ---------------------------------
LIP_T = 2.0  # handle lip thickness
LIP_OUT = 10.0  # how far the lip sticks out of the drawer front
LIP_W = 70.0  # reference only; confirm CLIP_W fits the usable straight span
GAP_ABOVE_DRAWER = 2.0  # clearance between a drawer's top edge and the shelf above
DRAWER_D = 152.0
DRAWER_WALL = 2.0
MAX_PULL = 120.0
ARM_HOLE_PITCH = 70.0  # PiPER-X manual: 4 x M5 threaded through holes, "孔位间距均为70mm" (square assumed)
ARM_FOOT = 100.0  # base footprint side, for the outline only
BOX_W, BOX_D = 380.0, 160.0
X_FRONT = 400.0  # box front from the arm base centre: the sim-recommended placement (docs/drawers.md)

# -- design values -------------------------------------------------------------------------------
CLR = 0.3  # print clearance
TAB_LEN, TAB_H, TAB_T = 35.0, 30.0, 6.0  # fin: what the gripper pinches (matches DrawerBox.tab_*)
CLIP_W = 20.0
BARB = 0.5  # pressure ridge; the lip has no modeled mating undercut
PLATE_T = 12.0
PLATE_X_MIN, PLATE_X_MAX = -120.0, X_FRONT + BOX_D + 30.0
PLATE_HALF_W = BOX_W / 2 + 40.0


def drawer_tab():
    """Clips onto the handle lip from the front; fin stands up for a sideways pinch.

    x: out of the drawer front (toward the arm), y: along the lip, z: up. Drawer front face at x=0,
    lip mid-plane at z=0.
    """
    slot_h = LIP_T + CLR
    wall = 2.5
    with BuildPart() as p:
        # clip body around the lip, kept 1 mm off the drawer face (lip root fillet)
        with Locations(Pos(1, 0, 0)):
            Box(LIP_OUT + 2, CLIP_W, slot_h + 2 * wall, align=(Align.MIN, Align.CENTER, Align.CENTER))
        # slot open toward the drawer
        with Locations(Pos(1, 0, 0)):
            Box(LIP_OUT - 0.5, CLIP_W + 2, slot_h, align=(Align.MIN, Align.CENTER, Align.CENTER), mode=Mode.SUBTRACT)
        # fin: 0.5 mm off the drawer face; TAB_H is measured from the lip mid-plane
        with Locations(Pos(0.5, 0, slot_h / 2)):
            Box(TAB_LEN - 0.5, TAB_T, TAB_H - slot_h / 2, align=(Align.MIN, Align.CENTER, Align.MIN))
    part = p.part
    # barb: triangular ridge on the slot roof near the entrance, vertical face toward the clip back
    with BuildPart() as b:
        with BuildSketch(Plane.XZ.offset(-CLIP_W / 2)):
            Polygon((1.0, slot_h / 2), (3.0, slot_h / 2), (3.0, slot_h / 2 - BARB), align=None)
        extrude(amount=CLIP_W)
    return part + b.part


def drawer_stop():
    """Stop taped under the shelf above a drawer; the rear wall hits its vertical face on pull-out.
    The ramp is for initial insertion if the wall/shelf can deflect enough to pass it.

    Local x points out of the box (toward the arm), y runs along the shelf, z is up.
    Local x=0 is the vertical stop face; place it STOP_AT mm behind the box front.
    Local z=0 is the mounting face; account for tape thickness under the shelf.
    """
    h = GAP_ABOVE_DRAWER + 2.0  # reaches 2 mm below the drawer's top edge
    length, depth = 40.0, 10.0
    with BuildPart() as p:
        with BuildSketch(Plane.XZ):
            # vertical face at x=0 (toward the box back), ramp rising toward the box front (+x)
            Polygon((0, 0), (depth, 0), (depth, -0.6), (0, -h), align=None)
        extrude(amount=length / 2, both=True)
    return p.part


# Locating blocks (20 x 40 x 12, long side along y): two touch the box's front corners, one the middle
# of its back. 12 mm tall stays under the bottom drawers (their floor is ~16 mm up). They stop the box
# sliding toward the arm when a drawer is pulled, and away from it when one is pushed back.
BLOCKS = ((X_FRONT - 10, BOX_W / 2), (X_FRONT - 10, -BOX_W / 2), (X_FRONT + BOX_D + 10, 0))

# Assumes the front-facing surface of the closed drawer's rear wall lies DRAWER_D - DRAWER_WALL
# behind the box front. Measure that distance directly when setting the installed stop position.
STOP_AT = DRAWER_D - DRAWER_WALL - MAX_PULL


def base_plate():
    """Common 12 mm plywood plate for the arm base and the drawer box; CNC counterbores from below.

    x: from the arm toward the box, y: left, z: up; arm base centre at the origin.
    """
    t = PLATE_T
    x0, x1, hw = PLATE_X_MIN, PLATE_X_MAX, PLATE_HALF_W
    with BuildPart() as p:
        Box(x1 - x0, 2 * hw, t, align=(Align.MIN, Align.CENTER, Align.MAX), mode=Mode.ADD)
        p.part = p.part.moved(Pos(x0, 0, 0))
    plate = p.part
    with BuildPart() as h:
        # arm: 4 x M5 clearance with a counterbore from below (screws go up into the base threads)
        for sx in (-1, 1):
            for sy in (-1, 1):
                with Locations(Pos(sx * ARM_HOLE_PITCH / 2, sy * ARM_HOLE_PITCH / 2, -t)):
                    Cylinder(2.75, t, align=(Align.CENTER, Align.CENTER, Align.MIN))
                    Cylinder(5.0, 6.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        # box locating blocks: 2 x M4 per block, at the two front corners and the middle of the back
        for bx, by in BLOCKS:
            for d in (-10, 10):
                with Locations(Pos(bx, by + d, -t)):
                    Cylinder(2.2, t, align=(Align.CENTER, Align.CENTER, Align.MIN))
        # clamp zones are the plate's free edges; cable slot behind the arm base for the aviation plug
        with Locations(Pos(-ARM_FOOT / 2 - 25, 0, -t)):
            Box(20, 40, t, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return plate - h.part


def corner_block():
    """One of three printed blocks (2 x M4 each); locates the box in x, not y."""
    with BuildPart() as p:
        Box(20, 40, 12, align=(Align.CENTER, Align.CENTER, Align.MIN))
        for d in (-10, 10):
            with Locations(Pos(0, d, 0)):
                Cylinder(2.2, 12, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
                with Locations(Pos(0, 0, 8)):
                    Cylinder(4.0, 4, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
    return p.part


PARTS = {"drawer_tab": drawer_tab, "drawer_stop": drawer_stop, "base_plate": base_plate, "corner_block": corner_block}

if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "out")
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in PARTS.items():
        part = fn()
        export_step(part, str(out / f"{name}.step"))
        export_stl(part, str(out / f"{name}.stl"))
        bb = part.bounding_box()
        print(f"{name}: {bb.size.X:.1f} x {bb.size.Y:.1f} x {bb.size.Z:.1f} mm, volume {part.volume / 1000:.1f} cm3")
