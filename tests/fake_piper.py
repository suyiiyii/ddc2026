"""A stand-in for the PiPER-X controller on a python-can ``virtual`` bus.

Speaks the real CAN protocol (frame IDs and scaling from pyAgxArm's piper parser) and behaves like
the arm at the level our driver depends on: enable state, joints that move toward the commanded
targets at a finite speed with a motion flag, FK flange pose feedback, and a gripper that follows
width commands. Not a dynamics model.
"""

from __future__ import annotations

import math
import struct
import threading
import time

import can
from pyAgxArm.utiles.mdh_kinematics import fk_from_mdh, get_mdh

MDEG = 1e-3 * math.pi / 180  # 0.001 deg in rad


def _i32(v: float) -> bytes:
    return struct.pack(">i", int(round(v)))


class FakePiperX:
    def __init__(
        self,
        channel: str,
        joint_speed: float = 2.0,
        gripper_speed: float = 0.2,
        rate_hz: float = 200.0,
        software_version: str | None = "S-V1.8-8",
        interface: str = "virtual",
    ):
        self._bus = can.Bus(interface=interface, channel=channel, receive_own_messages=False)
        self.joint_speed = joint_speed  # rad/s at 100 %
        self.gripper_speed = gripper_speed  # m/s
        self.dt = 1.0 / rate_hz
        self.q = [0.0] * 6
        self.q_target = [0.0] * 6
        self.enabled = False
        self.speed_rate = 100
        self.grip = 0.0
        self.grip_target = 0.0
        self.move_p_frames = 0  # firmware IK must not be used by our driver
        self.estop = False
        self.software_version = software_version  # None: ignore firmware queries like old controllers
        self._mdh = list(get_mdh("piper_x"))
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)

    def __enter__(self):
        self._th.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._th.join(timeout=1.0)
        self._bus.shutdown()

    # -- host -> arm ---------------------------------------------------------------------------
    def _handle(self, m: can.Message) -> None:
        d = bytes(m.data).ljust(8, b"\x00")
        aid = m.arbitration_id
        if aid == 0x471:
            if d[0] in (7, 0xFF):
                self.enabled = d[1] == 0x02
        elif aid == 0x151:
            if d[2]:
                self.speed_rate = d[2]
        elif aid in (0x155, 0x156, 0x157):
            i = 2 * (aid - 0x155)
            a, b = struct.unpack(">ii", d)
            self.q_target[i], self.q_target[i + 1] = a * MDEG, b * MDEG
        elif aid in (0x152, 0x153, 0x154):
            self.move_p_frames += 1
        elif aid == 0x150:
            if d[0] == 0x01:
                self.estop = True
                self.enabled = False
            elif d[0] == 0x02:  # reset after e-stop; enabling is a separate 0x471
                self.estop = False
        elif aid == 0x4AF and self.software_version:
            for f in self._firmware_frames():
                self._bus.send(f)
        elif aid == 0x159:
            self.grip_target = struct.unpack(">i", d[:4])[0] * 1e-6

    # -- arm -> host ---------------------------------------------------------------------------
    def _feedback(self) -> list[can.Message]:
        moving = any(abs(t - q) > 1e-4 for t, q in zip(self.q_target, self.q)) if self.enabled else False
        x, y, z, rx, ry, rz = fk_from_mdh(self._mdh, list(self.q))
        foc = 0x40 if self.enabled else 0x00
        frames = [
            (0x2A1, bytes([0x01, 0x01 if self.estop else 0x00, 0x01, 0x00, 0x01 if moving else 0x00, 0, 0, 0])),
            (0x2A2, _i32(x * 1e6) + _i32(y * 1e6)),
            (0x2A3, _i32(z * 1e6) + _i32(math.degrees(rx) * 1e3)),
            (0x2A4, _i32(math.degrees(ry) * 1e3) + _i32(math.degrees(rz) * 1e3)),
        ]
        for k, aid in enumerate((0x2A5, 0x2A6, 0x2A7)):
            frames.append((aid, _i32(math.degrees(self.q[2 * k]) * 1e3) + _i32(math.degrees(self.q[2 * k + 1]) * 1e3)))
        for i in range(6):
            frames.append((0x261 + i, bytes([0x01, 0xE0, 0x00, 0x19, 0x19, foc, 0x00, 0x00])))
        frames.append((0x2A8, _i32(self.grip * 1e6) + struct.pack(">h", 1000) + bytes([0x00, 0x00])))
        return [can.Message(arbitration_id=a, data=p, is_extended_id=False) for a, p in frames]

    def _firmware_frames(self) -> list[can.Message]:
        """88-byte info block in 11 frames; field offsets as decoded by pyAgxArm get_firmware()."""
        blob = bytearray(b" " * 88)
        for off, text in [(0, "H-V1.2-1"), (16, "10"), (32, "PIPERX"), (60, self.software_version), (68, "251001"), (76, "01")]:
            blob[off : off + len(text)] = text.encode()
        return [can.Message(arbitration_id=0x4AF, data=bytes(blob[i : i + 8]), is_extended_id=False) for i in range(0, 88, 8)]

    def _run(self) -> None:
        next_t = time.monotonic()
        while not self._stop.is_set():
            while (m := self._bus.recv(timeout=0)) is not None:
                self._handle(m)
            if self.enabled:
                step = self.joint_speed * self.speed_rate / 100 * self.dt
                self.q = [q + max(-step, min(step, t - q)) for q, t in zip(self.q, self.q_target)]
            gstep = self.gripper_speed * self.dt
            self.grip += max(-gstep, min(gstep, self.grip_target - self.grip))
            for f in self._feedback():
                self._bus.send(f)
            next_t += self.dt
            time.sleep(max(0.0, next_t - time.monotonic()))
