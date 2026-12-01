"""Loose, full-size grasp payloads: estimates, not measurements of event stock."""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco

from .dimensions import TOOLS as BENCH_DIMENSIONS
from .scene import SimObject, _pliers, _solder_spool, _tweezers


@dataclass(frozen=True)
class Tool:
    name: str
    mass: float  # kg, including the housings for wires
    dimensions_mm: tuple[float, float, float]  # nominal L × W × H; wires measured straight
    basis: str
    construction: str


@dataclass(frozen=True)
class Grasp:
    """A pinch location relative to a collider, in the order it should be tried.

    The closing yaw is the world XY heading of geom-local +X plus yaw_offset.
    offset is a vector in the full geom-local frame, in metres.
    """

    geom: str
    width: float
    yaw_offset: float
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)


_PLUG_LENGTH = 0.014
_PLUG_WIDTH = 0.0025
_WIRE_RADIUS = 0.00075
_WIRE_LENGTH = 0.200  # end-to-end, including the two housings
_WIRE_MASS = 0.0009
_PLUG_MASS = 0.00015
_BUNDLE_PITCH = 0.00265  # adjacent shell centers; 0.15 mm clearance
_BUNDLE_COUNT = 10
_AXIAL = math.pi / 2
_CLEARANCE = 1e-4  # same tiny spawn clearance as the existing loose bench objects

_BENCH = {
    "solder_spool": _solder_spool((0.0, 0.0)),
    "needle_nose_pliers": _pliers("needle_nose_pliers", (0.95, 0.72, 0.08, 1.0), (0.0, 0.0), 0.0),
    "tweezers": _tweezers((0.0, 0.0), 0.0),
}


def _bench_tool(key: str, name: str, dims: tuple[str, str, str], construction: str) -> Tool:
    measurements = BENCH_DIMENSIONS[key]
    length, width, height = (measurements[d].value for d in dims)
    return Tool(
        name, _BENCH[key].mass if key in _BENCH else 0.055, (length, width, height),
        f"Existing bench model; size estimated from {measurements[dims[0]].source}; mass estimated.",
        construction,
    )


TOOLS: dict[str, Tool] = {
    "pen": Tool(
        "签字笔", 0.010, (140, 10, 10), "Typical capped signing pen; size and mass estimated.",
        "One horizontal 140 × Ø10 mm collision cylinder, free to roll.",
    ),
    "dupont_wire": Tool(
        "单根杜邦线", _WIRE_MASS, (200, 2.5, 2.5),
        "Nominal 200 mm jumper including two 2.5 × 2.5 × 14 mm shells; mass estimated.",
        "Free MuJoCo cable composite with Ø1.5 mm capsule links and a box at each end. "
        "Laid flat in a U; curvature is the uncalibrated rest shape, not a rigid bend.",
    ),
    "dupont_bundle": Tool(
        "十根杜邦线束", _BUNDLE_COUNT * _WIRE_MASS,
        (200, 1000 * ((_BUNDLE_COUNT - 1) * _BUNDLE_PITCH + _PLUG_WIDTH), 2.5),
        "Ten 200 mm jumpers including 2.5 × 2.5 × 14 mm shells; dimensions are for "
        "the straight aligned bank, mass estimated.",
        "Ten independent Ø1.5 mm MuJoCo cable chains in nested flat U paths. Assumes the "
        "shells at one end are ganged side by side on one free body; the opposite shells "
        "end at staggered positions to preserve wire length without crossings. No drawer attachment.",
    ),
    "solder_spool": _bench_tool(
        "solder_spool", "焊锡丝卷", ("flange_diameter", "flange_diameter", "height"),
        "Upright existing bench spool: two flange cylinders around a cylindrical winding and core.",
    ),
    "needle_nose_pliers": _bench_tool(
        "needle_nose_pliers", "尖嘴钳", ("length", "max_width", "thickness"),
        "Existing bench compound: two handle boxes, steel arm and jaw boxes, and a pivot cylinder; fixed opening.",
    ),
    "tweezers": _bench_tool(
        "tweezers", "镊子", ("length", "max_width", "thickness"),
        "Existing bench compound: a joined heel and two slender angled legs, each with box collision.",
    ),
    "red_tape": _bench_tool(
        "red_tape", "红色胶带", ("outer_diameter", "outer_diameter", "thickness"),
        "Sixteen overlapping collision boxes form an annulus with an unobstructed Ø38 mm bore.",
    ),
}


def _yaw_quat(yaw: float) -> tuple[float, float, float, float]:
    return math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)


def _free_body(spec: mujoco.MjSpec, name: str, xy, z: float, yaw: float) -> mujoco.MjsBody:
    body = spec.worldbody.add_body(name=name, pos=(*xy, z + _CLEARANCE), quat=_yaw_quat(yaw))
    body.add_freejoint(name=f"{name}_free")
    return body


def _contact(drawer: bool) -> dict:
    contact = dict(contype=1, conaffinity=1, friction=(1.2, 0.01, 0.001), condim=4)
    if drawer:
        contact["solref"] = (0.004, 1.0)
    return contact


def _add_bench(spec: mujoco.MjSpec, key: str, xy, floor_z: float, yaw: float, drawer: bool) -> tuple[Grasp, ...]:
    obj: SimObject = _BENCH[key]
    name = f"payload_{key}"
    body = _free_body(spec, name, xy, floor_z + obj.half_height, yaw)
    contact = _contact(drawer)
    mass_scale = obj.mass / sum(part.mass for part in obj.parts)
    for i, part in enumerate(obj.parts):
        shape = mujoco.mjtGeom.mjGEOM_BOX if part.shape == "box" else mujoco.mjtGeom.mjGEOM_CYLINDER
        body.add_geom(
            name=f"{name}_part{i}", type=shape, size=part.size + (0.0,) * (3 - len(part.size)),
            pos=part.pos, quat=_yaw_quat(part.yaw), rgba=part.rgba, mass=part.mass * mass_scale, **contact,
        )

    if key == "solder_spool":
        # The top flange is reachable from above; the flange would obstruct a pinch at the waist.
        return tuple(Grasp(f"{name}_part1", 2 * obj.parts[1].size[0], a) for a in (0.0, _AXIAL))
    if key == "needle_nose_pliers":
        return (
            Grasp(f"{name}_part4", 2 * obj.parts[4].size[0], _AXIAL),
            *(Grasp(f"{name}_part{i}", 2 * obj.parts[i].size[1], _AXIAL) for i in (0, 1)),
        )

    # Pinch across both tweezer legs (as opposed to centering the jaws over just one leg).
    leg = obj.parts[0]
    c, s = math.cos(leg.yaw), math.sin(leg.yaw)
    return tuple(
        Grasp(
            f"{name}_part0", 2 * (leg.pos[1] + x * math.tan(leg.yaw) + leg.size[1] / c),
            _AXIAL - leg.yaw, (c * x - s * leg.pos[1], -s * x - c * leg.pos[1], 0.0),
        )
        for x in (0.0, -0.035)
    )


def _add_pen(spec: mujoco.MjSpec, xy, floor_z: float, yaw: float, drawer: bool) -> tuple[Grasp, ...]:
    name = "payload_pen"
    tool = TOOLS["pen"]
    length, diameter, _ = (d / 1000 for d in tool.dimensions_mm)
    body = _free_body(spec, name, xy, floor_z + diameter / 2, yaw)
    body.add_geom(
        name=name, type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=(diameter / 2, length / 2, 0),
        quat=(0.5, 0.5, 0.5, 0.5),  # geom X/Y/Z -> body Y/Z/X, so geom X gives closing yaw
        rgba=(0.11, 0.19, 0.37, 1.0), mass=tool.mass, **_contact(drawer),
    )
    return (Grasp(name, diameter, 0.0), Grasp(name, diameter, 0.0, (0.0, 0.0, -0.035)))


def _add_tape(spec: mujoco.MjSpec, xy, floor_z: float, yaw: float, drawer: bool) -> tuple[Grasp, ...]:
    name = "payload_red_tape"
    tool, dims = TOOLS["red_tape"], BENCH_DIMENSIONS["red_tape"]
    outer, inner, height = (dims[k].metres for k in ("outer_diameter", "inner_diameter", "thickness"))
    body = _free_body(spec, name, xy, floor_z + height / 2, yaw)
    count = 16  # as in the bench model, but overlapping instead of leaving gaps between sectors
    apothem, bore = outer / 2 * math.cos(math.pi / count), inner / 2
    band, radius = apothem - bore, (apothem + bore) / 2
    half_tangent = outer / 2 * math.sin(math.pi / count)
    contact = _contact(drawer)
    for i in range(count):
        angle = math.tau * i / count
        body.add_geom(
            name=f"{name}_{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(band / 2, half_tangent, height / 2), pos=(radius * math.cos(angle), radius * math.sin(angle), 0),
            quat=_yaw_quat(angle), rgba=(0.80, 0.06, 0.05, 1.0), mass=tool.mass / count, **contact,
        )
    return (
        Grasp(f"{name}_8", band, 0.0),  # straddle the front rim using the open bore
        Grasp(f"{name}_0", band, 0.0),
        *(Grasp(f"{name}_0", 2 * apothem, a, (-radius, 0.0, 0.0)) for a in (0.0, _AXIAL)),
    )


# A polygonal semicircle and two straight runs per strand. Concentric bends keep nested links
# clear of each other. Stagger the untied ends so that every wire has the same full length.
_ARM_SEGMENTS = 4
_BEND_SEGMENTS = 8
_WIRE_SEGMENTS = 2 * _ARM_SEGMENTS + _BEND_SEGMENTS
_FRAME_BEND = 0.00025


def _wire_bend_length(radius: float) -> float:
    return _BEND_SEGMENTS * 2 * radius * math.sin(math.pi / (2 * _BEND_SEGMENTS))


def _wire_path(bend_x: float, radius: float, near_leg: float, far_leg: float) -> str:
    points = [
        (bend_x - near_leg * (1 - i / _ARM_SEGMENTS), -radius + (_FRAME_BEND if i == 2 else 0.0))
        for i in range(_ARM_SEGMENTS)
    ]
    points += [
        (bend_x + radius * math.sin(a), -radius * math.cos(a))
        for a in (math.pi * i / _BEND_SEGMENTS for i in range(_BEND_SEGMENTS + 1))
    ]
    points += [(bend_x - far_leg * i / _ARM_SEGMENTS, radius) for i in range(1, _ARM_SEGMENTS + 1)]
    return " ".join(f"{x:.9f} {y:.9f} 0" for x, y in points)


def _add_wires(spec: mujoco.MjSpec, key: str, xy, floor_z: float, yaw: float, drawer: bool) -> tuple[Grasp, ...]:
    name = key
    bundle = key == "dupont_bundle"
    radii = tuple(0.012 + i * _BUNDLE_PITCH for i in range(_BUNDLE_COUNT if bundle else 1))
    legs = tuple(_WIRE_LENGTH - 2 * _PLUG_LENGTH - _wire_bend_length(r) for r in radii)
    near_leg = 0.049 if bundle else legs[0] / 2
    # The composite seeds its moving frame from the cross product of the first two edges;
    # they must not be collinear. Subtract the tiny initial dogleg's extra length from the return.
    step = near_leg / _ARM_SEGMENTS
    dogleg = 2 * (math.hypot(step, _FRAME_BEND) - step)
    far_legs = tuple(length - near_leg - dogleg for length in legs)
    # Center the footprint at xy. The widest U has the furthest nose, the innermost one the
    # longest return leg. The shells support the wire 0.5 mm above the ground at spawn.
    back = radii[-1] + _WIRE_RADIUS
    front = max(near_leg, far_legs[0]) + _PLUG_LENGTH
    bend_x = (front - back) / 2
    shell_x = bend_x - near_leg - _PLUG_LENGTH / 2
    friction = 'friction="1.2 0.01 0.001" condim="4" contype="1" conaffinity="1"'
    if drawer:
        friction += ' solref="0.004 1.0"'
    volume = (math.pi * _WIRE_RADIUS**2 * (_WIRE_LENGTH - 2 * _PLUG_LENGTH)
              + _WIRE_SEGMENTS * 4 / 3 * math.pi * _WIRE_RADIUS**3)
    density = (_WIRE_MASS - 2 * _PLUG_MASS) / volume
    colors = ("0.79 0.11 0.12", "0.88 0.42 0.09", "0.85 0.74 0.13", "0.15 0.52 0.23", "0.12 0.35 0.72")
    xml = ['<mujoco><extension><plugin plugin="mujoco.elasticity.cable"/></extension><worldbody>']
    if bundle:
        xml.append(f'<body name="{name}_bank"><freejoint name="{name}_free"/>')
    for i, radius in enumerate(radii):
        prefix = f"{name}_{i}_"
        initial = "ball" if bundle else "free"
        xml.append(f"""
            <composite type="cable" initial="{initial}" prefix="{prefix}" vertex="{_wire_path(bend_x, radius, near_leg, far_legs[i])}">
              <plugin plugin="mujoco.elasticity.cable">
                <config key="bend" value="1000000"/><config key="twist" value="50000"/>
              </plugin>
              <joint kind="main" damping="0.0000005"/>
              <geom type="capsule" size="{_WIRE_RADIUS}" density="{density}"
                    rgba="{colors[i % len(colors)]} 1" {friction}/>
              <site rgba="0 0 0 0"/>
            </composite>""")
    if bundle:
        xml.append("</body>")
    xml.append("</worldbody></mujoco>")

    cable = mujoco.MjSpec.from_string("".join(xml))
    plug = dict(
        type=mujoco.mjtGeom.mjGEOM_BOX, size=(_PLUG_LENGTH / 2, _PLUG_WIDTH / 2, _PLUG_WIDTH / 2),
        mass=_PLUG_MASS, rgba=(0.14, 0.14, 0.15, 1), **_contact(drawer),
    )
    bank = cable.body(f"{name}_bank") if bundle else None
    # Composite local body +X runs along each link. Initial and final runs are horizontal and
    # straight; continue the shell along those axes from the link endpoint, not its midpoint.
    for i, far_leg in enumerate(far_legs):
        prefix = f"{name}_{i}_"
        if bank is not None:
            bank.add_geom(name=f"{prefix}near", pos=(shell_x, -radii[i], 0), **plug)
        else:
            cable.body(f"{prefix}B_first").add_geom(name=f"{prefix}near", pos=(-_PLUG_LENGTH / 2, 0, 0), **plug)
        cable.body(f"{prefix}B_last").add_geom(
            name=f"{prefix}far", pos=(far_leg / _ARM_SEGMENTS + _PLUG_LENGTH / 2, 0, 0), **plug,
        )
    # A worldbody frame sets only the placement transform. The entire cable or shell bank
    # still has a free joint, and the composite expands into movable bodies, not a world anchor.
    frame = spec.worldbody.add_frame(pos=(*xy, floor_z + _PLUG_WIDTH / 2 + _CLEARANCE), quat=_yaw_quat(yaw))
    spec.attach(cable, prefix="payload_", frame=frame)
    name = f"payload_{key}"

    if not bundle:
        return (Grasp(f"{name}_0_near", _PLUG_WIDTH, _AXIAL), Grasp(f"{name}_0_far", _PLUG_WIDTH, _AXIAL))
    # Center the grasp in the middle of the connector bank, not on the selected shell's center.
    mid = (_BUNDLE_COUNT - 1) // 2
    offset = (0.0, -_BUNDLE_PITCH / 2, 0.0)
    return (
        Grasp(f"{name}_{mid}_near", TOOLS[key].dimensions_mm[1] / 1000, _AXIAL, offset),
        Grasp(f"{name}_{mid}_near", _PLUG_LENGTH, 0.0, offset),
    )


def add_tool(spec: mujoco.MjSpec, key: str, xy: tuple[float, float], floor_z: float, yaw: float,
             *, drawer: bool = False) -> tuple[Grasp, ...]:
    """Add one free payload at the given world XY center and support height (metres)."""
    if key == "pen":
        return _add_pen(spec, xy, floor_z, yaw, drawer)
    if key == "red_tape":
        return _add_tape(spec, xy, floor_z, yaw, drawer)
    if key in ("dupont_wire", "dupont_bundle"):
        return _add_wires(spec, key, xy, floor_z, yaw, drawer)
    return _add_bench(spec, key, xy, floor_z, yaw, drawer)
