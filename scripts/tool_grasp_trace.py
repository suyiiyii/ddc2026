"""Read-only, phase-resolved contact evidence for three rigid grasp controls."""
from __future__ import annotations

import math

import mujoco as mj
import numpy as np


TRACED_TOOLS = {"pen", "solder_spool", "cube_control"}
_CARRY = {"lift", "extract", "hold", "handover"}
_GRIP = {"pregrasp", "descend", "pinch", *_CARRY, "deliver"}


def _mm(xyz):
    return (1000 * xyz).round(3).tolist()


class GraspTrace:
    """Observe the solved contacts once per physics step; never forward or step the model."""

    def __init__(self, world, key, payload, slide):
        self.model, self.data = m, d = world.model, world.data
        self.dt = float(m.opt.timestep)
        self.actuator = world.arm._grip_act
        self.flange = world.arm._flange
        self.tool_body = int(payload.bodies[0])  # all selected controls are single rigid bodies
        self.tool_geoms = set(payload.geoms)
        self.pen = int(payload.geoms[0]) if key == "pen" else None
        self.fingers = [m.body(f"gripper_link{i}").id for i in (1, 2)]
        self.finger = {g: self.fingers.index(b) for g, b in enumerate(m.geom_bodyid) if b in self.fingers}
        self.slide = slide
        self.drawer_geoms = (set(np.flatnonzero(m.geom_bodyid == m.body("drawer_r1c1").id))
                             if slide is not None else set())
        self.names = [m.geom(g).name or (m.mesh(mesh).name if kind == mj.mjtGeom.mjGEOM_MESH else f"geom{g}")
                      for g, (mesh, kind) in enumerate(zip(m.geom_dataid, m.geom_type))]
        self.phases = []
        self.phase = None
        self.force = np.empty(6)
        self.center = d.xipos[self.tool_body].copy()
        self.tips = np.empty((2, 3))
        self.tip_axis = np.empty(3)
        self.pull = float(d.qpos[slide]) * 1000 if slide is not None else None
        self.normals = [0., 0.]
        self.vertical = [0., 0.]
        self.act = 0.

    def _end_phase(self):
        if self.phase is None:
            return
        row = self.phases[-1]
        row["end_s"] = round(row["start_s"] + row["steps"] * self.dt, 6)
        if self.slide is not None:
            row["pull_end_mm"] = round(self.pull, 4)
            row["drawer_contact_jx_ns"] = {p: round(j, 6) for p, j in self.impulses.items()}
        if self.pen is not None:
            row.update(roll_deg=round(self.roll, 3), abs_roll_travel_deg=round(self.roll_travel, 3),
                       center_shift_xyz_mm=_mm(self.center - self.start_center),
                       max_center_xy_excursion_mm=round(1000 * math.sqrt(self.max_xy2), 3))
        if self.phase in _GRIP:
            row.update(tips_end_xyz_mm=_mm(self.tips), tip_axis_end=self.tip_axis.round(5).tolist(),
                       center_end_xyz_mm=_mm(self.center), finger_steps=self.finger_steps,
                       bilateral_steps=self.bilateral_steps, normal_end_n=np.round(self.normals, 4).tolist(),
                       first_touch_s=self.first_touch, finger_z_end_n=np.round(self.vertical, 4).tolist(),
                       actuator_end_n=round(self.act, 4), peak_contacts=self.peaks)

    def observe(self, phase):
        d = self.data
        if phase != self.phase:
            self._end_phase()
            self.phase = phase
            row = {"phase": phase, "start_s": round(d.time - self.dt, 6), "steps": 0}
            self.phases.append(row)
            self.impulses = {}
            if self.slide is not None:
                row["pull_start_mm"] = row["pull_max_mm"] = round(self.pull, 4)
            self.start_center = self.center.copy()
            self.roll = self.roll_travel = self.max_xy2 = 0.
            self.finger_steps, self.bilateral_steps, self.peaks = [0, 0], 0, {}
            self.first_touch = [None, None]
        row = self.phases[-1]
        row["steps"] += 1
        self.center[:] = d.xipos[self.tool_body]
        if self.pen is not None:
            # cvel's angular part is world-aligned. Integrating about the cylinder's own
            # +Z avoids treating yaw/pitch as roll or wrapping a complete turn to zero.
            delta = math.degrees(float(d.cvel[self.tool_body, :3] @ d.geom_xmat[self.pen, 2::3]) * self.dt)
            self.roll += delta
            self.roll_travel += abs(delta)
            xy = self.center[:2] - self.start_center[:2]
            self.max_xy2 = max(self.max_xy2, float(xy @ xy))
        if self.slide is not None:
            self.pull = 1000 * float(d.qpos[self.slide])
            row["pull_max_mm"] = max(row["pull_max_mm"], round(self.pull, 4))

        grip = phase in _GRIP
        normals = [0., 0.]
        vertical = [0., 0.]
        act = float(d.actuator_force[self.actuator])
        for i, c in enumerate(d.contact[:d.ncon]):
            if c.efc_address < 0:
                continue
            a, b = int(c.geom1), int(c.geom2)
            on_a, on_b = a in self.drawer_geoms, b in self.drawer_geoms
            if on_a != on_b:
                mj.mj_contactForce(self.model, d, i, self.force)
                # Contact-frame force is on geom2; frame rows are world-space basis vectors.
                # Negative world X opens this drawer. Rail friction/limits are not contacts.
                jx = float(self.force[:3] @ c.frame[::3]) * self.dt * (-1 if on_a else 1)
                other, drawer = (b, a) if on_a else (a, b)
                pair = f"{self.names[other]} -> {self.names[drawer]}"
                self.impulses[pair] = self.impulses.get(pair, 0.) + jx
            if not grip:
                continue
            if a in self.finger and b in self.tool_geoms:
                finger, tool = a, b
            elif b in self.finger and a in self.tool_geoms:
                finger, tool = b, a
            else:
                continue
            mj.mj_contactForce(self.model, d, i, self.force)
            normal = float(self.force[0])
            if normal <= 0:
                continue
            normals[self.finger[finger]] += normal
            vertical[self.finger[finger]] += float(self.force[:3] @ c.frame[2::3]) * (1 if tool == b else -1)
            pair = f"{self.names[finger]} -> {self.names[tool]}"
            if pair not in self.peaks or normal > self.peaks[pair]["normal_n"]:
                local = d.xmat[self.tool_body].reshape(3, 3).T @ (c.pos - d.xpos[self.tool_body])
                self.peaks[pair] = dict(normal_n=normal, actuator_n=round(act, 4), time_s=round(d.time, 6),
                                        world_xyz_mm=_mm(c.pos), tool_xyz_mm=_mm(local))
        if grip:
            # The URDF slide-body origins are the two fingertip references. Read actual
            # kinematics (including both jaws), not commanded FK or pregrasp width.
            self.tips[:] = d.xpos[self.fingers]
            self.tip_axis[:] = d.site_xmat[self.flange, 2::3]
            for i in (0, 1):
                if normals[i] > 0 and self.first_touch[i] is None:
                    self.first_touch[i] = round(d.time, 6)
                self.finger_steps[i] += int(normals[i] > 0)
            self.bilateral_steps += int(min(normals) > 0)
            if phase in _CARRY and min(self.normals) > 0 >= min(normals) and "first_bilateral_loss" not in row:
                row["first_bilateral_loss"] = dict(time_s=round(d.time, 6), center_xyz_mm=_mm(self.center),
                    tips_xyz_mm=_mm(self.tips), normal_before_n=np.round(self.normals, 4).tolist(),
                    normal_n=np.round(normals, 4).tolist(), actuator_before_n=round(self.act, 4),
                    actuator_n=round(act, 4), finger_z_before_n=np.round(self.vertical, 4).tolist(),
                    finger_z_n=np.round(vertical, 4).tolist())
        self.normals, self.vertical, self.act = normals, vertical, act

    def finish(self):
        self._end_phase()
        return self.phases
