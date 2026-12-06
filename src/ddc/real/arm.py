"""PiPER-X over CAN via pyAgxArm, implementing ``ddc.interfaces.Arm``.

Bring-up on the RDK board (S100P or X5): ``can_activate.sh`` (socketcan ``can0`` at 1 Mbit/s), arm powered (24 V).
The pyAgxArm driver profile must match the controller firmware; ``firmware="auto"`` (default) reads
the version over CAN (see vendor/pyAgxArm/docs/piper/piper_api.md, "Firmware Version").
"""

from __future__ import annotations

import time

import numpy as np

from .. import kinematics, robot
from ..geometry import pose6_to_matrix


class ArmError(RuntimeError):
    def __init__(self, msg: str = "", cn: str = ""):
        super().__init__(msg)
        self.cn = cn  # the same reason in Chinese, for the console page (optional)


def can_config(channel: str, interface: str) -> dict:
    """pyAgxArm CAN kwargs. A Linux vcan has no wire: with pyAgxArm's default local_loopback=False
    our frames would never reach another socket on it (e.g. the fake controller)."""
    cfg = dict(channel=channel, interface=interface)
    if interface == "socketcan" and channel.startswith("vcan"):
        cfg["local_loopback"] = True
    return cfg


def detect_firmware(channel: str, interface: str, timeout: float = 2.0) -> str:
    """Ask the controller for its software version and map it to a pyAgxArm driver profile.

    Falls back to "default" (the oldest protocol, which every firmware still accepts for move_j /
    gripper) when the controller does not answer.
    """
    from pyAgxArm import AgxArmFactory, ArmModel, create_agx_arm_config, resolve_firmware_profile

    r = AgxArmFactory.create_arm(create_agx_arm_config(robot=ArmModel.PIPER_X, **can_config(channel, interface)))
    r.connect()
    try:
        # get_firmware() discards replies until feedback frames are flowing (get_fps() > 0).
        t0 = time.monotonic()
        while r.get_fps() <= 0 and time.monotonic() - t0 < timeout:
            time.sleep(0.02)
        info = r.get_firmware(timeout=timeout)
        version = (info or {}).get("software_version")
        return resolve_firmware_profile(ArmModel.PIPER_X, version) if version else "default"
    finally:
        r.disconnect()


class PiperArm:
    joint_tolerance = 0.01  # rad (firmware reports in 0.001 deg; settles within a few mdeg)
    gripper_tolerance = 0.003  # m

    def __init__(
        self,
        channel: str = "can0",
        interface: str = "socketcan",
        firmware: str = "auto",
        speed_percent: int = 30,
        connect_timeout: float = 3.0,
    ):
        self._conn = can_config(channel, interface)
        self.firmware = detect_firmware(channel, interface) if firmware == "auto" else firmware
        self._r = self._create(self.firmware)
        self._grip = self._r.init_effector(self._r.OPTIONS.EFFECTOR.AGX_GRIPPER)
        self._r.connect()
        self._wait(lambda: self._r.get_joint_angles() is not None, connect_timeout, "no joint feedback on CAN (power, can0 up, bitrate?)")
        self._wait(self._r.enable, connect_timeout, "arm did not enable")
        self._r.set_speed_percent(speed_percent)
        self.halted = False  # set by stop() (any thread); motion is refused until resume()
        self._refused: str | None = None  # our IK / limit check refused the last target (firmware never saw it)

    def _create(self, firmware: str):
        from pyAgxArm import AgxArmFactory, ArmModel, create_agx_arm_config

        return AgxArmFactory.create_arm(create_agx_arm_config(robot=ArmModel.PIPER_X, firmeware_version=firmware, **self._conn))

    @staticmethod
    def _wait(pred, timeout: float, msg: str, poll: float = 0.01) -> None:
        t0 = time.monotonic()
        while not pred():
            if time.monotonic() - t0 > timeout:
                raise ArmError(msg)
            time.sleep(poll)

    # -- state -----------------------------------------------------------------------------------
    def joint_angles(self) -> np.ndarray:
        ja = self._r.get_joint_angles()
        if ja is None:
            raise ArmError("no joint feedback")
        return np.array(ja.msg, float)

    def flange_pose(self) -> np.ndarray:
        # FK of measured joints rather than the 0x2A2-4 pose frames: one source of truth, and the
        # same MDH model the sim was verified against.
        return self.fk(self.joint_angles())

    def fk(self, joints) -> np.ndarray:
        return pose6_to_matrix(self._r.fk([float(v) for v in joints]))

    def gripper_width(self) -> float:
        gs = self._grip.get_gripper_status()
        if gs is None:
            raise ArmError("no gripper feedback")
        return float(gs.msg.value)

    def status_error(self) -> int | None:
        """Non-normal ``arm_status`` code (e.g. 0x02 no solution, 0x07 collision), else None."""
        st = self._r.get_arm_status()
        if st is not None and st.msg.arm_status != 0x00:
            return int(st.msg.arm_status)
        return None

    def status(self) -> dict:
        st, gs = self._r.get_arm_status(), self._grip.get_gripper_status()
        arm = robot.ARM_STATUS.get(int(st.msg.arm_status), "UNKNOWN") if st else "UNKNOWN"
        if self.halted:  # until the e-stop frame's feedback arrives, and after reset() clears it
            arm = "EMERGENCY_STOP"
        return {
            "arm_status": self._refused if arm == "NORMAL" and self._refused else arm,
            "motion_status": robot.MOTION_STATUS.get(int(st.msg.motion_status), "UNKNOWN") if st else "UNKNOWN",
            "gripper_width": float(gs.msg.value) if gs else None,
            "gripper_force": float(gs.msg.force) if gs else None,
        }

    # -- motion ----------------------------------------------------------------------------------
    def move_j(self, joints, timeout: float = 10.0) -> bool:
        target = np.asarray(joints, float)
        lim = robot.JOINT_LIMITS
        if self.halted:
            return False
        if target.shape != (6,) or np.any(target < lim[:, 0] - 1e-6) or np.any(target > lim[:, 1] + 1e-6):
            self._refused = "TARGET_POS_EXCEEDS_LIMIT"
            return False
        self._refused = None
        self._r.move_j([float(v) for v in target])
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            time.sleep(0.02)
            if self.halted or self.status_error() is not None:
                return False
            st = self._r.get_arm_status()
            # Require both: motion_status alone can still read 0 right after the command is sent.
            if st is not None and st.msg.motion_status == 0 and np.max(np.abs(self.joint_angles() - target)) < self.joint_tolerance:
                return True
        return False

    def move_p(self, T_base_flange: np.ndarray, timeout: float = 10.0) -> bool:
        if self.halted:
            return False
        q = kinematics.solve_ik(self.fk, T_base_flange, self.joint_angles())
        if q is None:
            self._refused = "NO_SOLUTION"
            return False
        return self.move_j(q, timeout=timeout)

    def move_l(self, T_base_flange: np.ndarray, timeout: float = 10.0) -> bool:
        # shortcut: joint-interpolated like move_p (sim: <= 4.5 mm off the line over a 10 cm vertical
        # segment); switch to the SDK's move_l once its arrival feedback is checked on the real arm.
        return self.move_p(T_base_flange, timeout)

    def set_gripper(self, width_m: float, force: float = 1.0, timeout: float = 3.0) -> bool:
        """True once the fingers stop: at the target, or blocked by a grasped object."""
        if self.halted:
            return False
        target = float(np.clip(width_m, 0.0, robot.GRIPPER_MAX_WIDTH))
        self._grip.move_gripper_m(value=target, force=force)
        t0 = time.monotonic()
        last, still_since = self.gripper_width(), None
        while time.monotonic() - t0 < timeout:
            time.sleep(0.05)
            w = self.gripper_width()
            if abs(w - target) < self.gripper_tolerance:
                return True
            if abs(w - last) < 2e-4:  # not moving: blocked by an object
                still_since = still_since or time.monotonic()
                if time.monotonic() - still_since > 0.3:
                    return True
            else:
                still_since = None
            last = w
        return False

    def stop(self) -> None:
        """Electronic e-stop (safe from another thread): joints brake with damping; motion is refused
        until ``resume()``."""
        self.halted = True
        self._r.electronic_emergency_stop()

    def resume(self, timeout: float = 3.0) -> None:
        """Leave e-stop: reset the motion controller and re-enable.
        shortcut: not tried on the real arm yet; the arm may sag when reset, so hold it the first time."""
        self._r.reset()
        time.sleep(0.2)
        self._wait(self._r.enable, timeout, "arm did not re-enable after e-stop")
        self.halted, self._refused = False, None

    def close(self) -> None:
        self._r.disconnect()

