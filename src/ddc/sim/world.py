"""MuJoCo implementations of the ``ddc.interfaces`` Arm and Camera.

The simulation is single-threaded and deterministic: blocking calls such as ``SimArm.move_j`` advance
physics themselves, and cameras render the current state on demand. ``timeout`` arguments are in
simulated seconds.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import mujoco
import numpy as np

from .. import robot
from ..geometry import T_MJCAM_CVCAM, make_transform
from ..interfaces import CameraIntrinsics, RGBDFrame
from .scene import GEMINI_305, GEMINI_335, CameraMount, SceneConfig, build_model

ARM_JOINTS = [f"joint{i}" for i in range(1, 7)]


class SimWorld:
    def __init__(self, cfg: SceneConfig | None = None):
        self.cfg = cfg or SceneConfig()
        self.model = build_model(self.cfg)
        self.data = mujoco.MjData(self.model)
        self._step_hooks: list[Callable[[], None]] = []
        self.arm = SimArm(self)
        self.cameras = {
            GEMINI_335.name: SimCamera(self, GEMINI_335),
            GEMINI_305.name: SimCamera(self, GEMINI_305),
        }
        self.arm.reset(robot.READY_JOINTS)

    @property
    def time(self) -> float:
        return float(self.data.time)

    def add_step_hook(self, fn: Callable[[], None]) -> None:
        """Called after every physics step (e.g. to sync an interactive viewer)."""
        self._step_hooks.append(fn)

    def step(self, n: int = 1) -> None:
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)
            for fn in self._step_hooks:
                fn()

    def settle(self, seconds: float) -> None:
        self.step(max(1, round(seconds / self.model.opt.timestep)))

    def object_pose(self, name: str) -> np.ndarray:
        """Ground-truth ``T_base_object`` (sim only; perception must not use this)."""
        b = self.data.body(name)
        return make_transform(b.xmat.reshape(3, 3).copy(), b.xpos.copy())

    def close(self) -> None:
        for cam in self.cameras.values():
            cam.close()


class SimArm:
    """PiPER-X in MuJoCo. Joint angles share pyAgxArm's zero and sign convention (verified by test)."""

    max_joint_speed = 1.0  # rad/s, comparable to the real arm at a moderate speed_percent
    joint_tolerance = 0.005  # rad
    gripper_tolerance = 0.002  # m

    def __init__(self, world: SimWorld):
        self.world = world
        m = world.model
        self._qadr = np.array([m.joint(j).qposadr[0] for j in ARM_JOINTS])
        self._dadr = np.array([m.joint(j).dofadr[0] for j in ARM_JOINTS])
        self._act = np.array([m.actuator(j).id for j in ARM_JOINTS])
        self._grip_act = m.actuator("gripper").id
        self._finger_q = m.joint("gripper_joint1").qposadr[0]
        self._finger_mirror_q = m.joint("gripper_joint2").qposadr[0]
        self._finger_v = m.joint("gripper_joint1").dofadr[0]
        self._flange = m.site("flange").id
        self._limits = robot.JOINT_LIMITS
        # Scratch data for IK so planning never disturbs the running simulation.
        self._ik_data = mujoco.MjData(m)

    # -- state -----------------------------------------------------------------------------------
    def reset(self, joints, gripper_width: float = robot.GRIPPER_MAX_WIDTH) -> None:
        """Teleport (sim only): set joints and gripper, zero velocities."""
        d, m = self.world.data, self.world.model
        q = np.asarray(joints, float)
        d.qpos[self._qadr] = q
        d.ctrl[self._act] = q
        half = np.clip(gripper_width / 2, 0, robot.GRIPPER_MAX_WIDTH / 2)
        d.qpos[self._finger_q] = half
        d.qpos[self._finger_mirror_q] = -half
        d.ctrl[self._grip_act] = half
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)

    def joint_angles(self) -> np.ndarray:
        return self.world.data.qpos[self._qadr].copy()

    def flange_pose(self) -> np.ndarray:
        d = self.world.data
        return make_transform(d.site_xmat[self._flange].reshape(3, 3).copy(), d.site_xpos[self._flange].copy())

    def gripper_width(self) -> float:
        return float(2 * self.world.data.qpos[self._finger_q])

    # -- motion ----------------------------------------------------------------------------------
    def move_j(self, joints, timeout: float = 10.0) -> bool:
        target = np.asarray(joints, float)
        if target.shape != (6,) or np.any(target < self._limits[:, 0] - 1e-6) or np.any(target > self._limits[:, 1] + 1e-6):
            return False
        d = self.world.data
        start = d.ctrl[self._act].copy()
        duration = max(0.3, float(np.max(np.abs(target - start))) / self.max_joint_speed)
        dt = self.world.model.opt.timestep
        t0 = self.world.time
        n = max(1, math.ceil(duration / dt))
        for i in range(1, n + 1):
            s = _quintic(i / n)
            d.ctrl[self._act] = start + s * (target - start)
            self.world.step()
            if self.world.time - t0 > timeout:
                return False
        while self.world.time - t0 < timeout:
            err = np.max(np.abs(self.joint_angles() - target))
            vel = np.max(np.abs(d.qvel[self._dadr]))
            if err < self.joint_tolerance and vel < 0.01:
                return True
            self.world.step()
        return False

    def move_p(self, T_base_flange: np.ndarray, timeout: float = 10.0) -> bool:
        q = self.solve_ik(T_base_flange)
        if q is None:
            return False
        return self.move_j(q, timeout=timeout)

    def set_gripper(self, width_m: float, timeout: float = 3.0) -> bool:
        """Returns True once the fingers stop: at the target, or blocked by a grasped object."""
        d = self.world.data
        target = float(np.clip(width_m, 0.0, robot.GRIPPER_MAX_WIDTH))
        d.ctrl[self._grip_act] = target / 2
        t0 = self.world.time
        self.world.settle(0.05)
        while self.world.time - t0 < timeout:
            if abs(d.qvel[self._finger_v]) < 1e-3:
                return True
            self.world.step()
        return False

    # -- kinematics ------------------------------------------------------------------------------
    def fk(self, joints) -> np.ndarray:
        m, d = self.world.model, self._ik_data
        d.qpos[self._qadr] = joints
        mujoco.mj_kinematics(m, d)
        return make_transform(d.site_xmat[self._flange].reshape(3, 3).copy(), d.site_xpos[self._flange].copy())

    def solve_ik(
        self,
        T_target: np.ndarray,
        seeds: list[np.ndarray] | None = None,
        pos_tol: float = 5e-4,
        rot_tol: float = 2e-3,
    ) -> np.ndarray | None:
        """Damped-least-squares IK for the flange pose, within joint limits.

        Sim-only stand-in for the arm firmware's IK. Tries the current joints first so consecutive
        targets stay on the same branch, then the ready pose, then deterministic pseudo-random seeds.
        Returns the solution closest to the current joints, or None if none converges.
        """
        current = self.joint_angles()
        if seeds is None:
            rng = np.random.default_rng(0)
            seeds = [current, robot.READY_JOINTS] + [rng.uniform(self._limits[:, 0], self._limits[:, 1]) for _ in range(12)]
        best = None
        for seed in seeds:
            q = self._dls(T_target, np.asarray(seed, float), pos_tol, rot_tol)
            if q is not None and (best is None or np.linalg.norm(q - current) < np.linalg.norm(best - current)):
                best = q
                if np.linalg.norm(q - current) < 0.5:
                    break  # good enough and on the current branch
        return best

    def _dls(self, T_target, q, pos_tol, rot_tol, iters: int = 200, damping: float = 1e-2):
        m, d = self.world.model, self._ik_data
        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        lo, hi = self._limits[:, 0], self._limits[:, 1]
        q = np.clip(q, lo, hi)
        target_quat = np.empty(4)
        mujoco.mju_mat2Quat(target_quat, T_target[:3, :3].flatten())
        cur_quat = np.empty(4)
        for _ in range(iters):
            d.qpos[self._qadr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            pos_err = T_target[:3, 3] - d.site_xpos[self._flange]
            mujoco.mju_mat2Quat(cur_quat, d.site_xmat[self._flange])
            rot_err = np.empty(3)
            neg = np.empty(4)
            mujoco.mju_negQuat(neg, cur_quat)
            dq_quat = np.empty(4)
            mujoco.mju_mulQuat(dq_quat, target_quat, neg)
            mujoco.mju_quat2Vel(rot_err, dq_quat, 1.0)
            if np.linalg.norm(pos_err) < pos_tol and np.linalg.norm(rot_err) < rot_tol:
                return q
            mujoco.mj_jacSite(m, d, jacp, jacr, self._flange)
            J = np.vstack([jacp[:, self._dadr], jacr[:, self._dadr]])
            err = np.concatenate([pos_err, rot_err])
            step = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), err)
            q = np.clip(q + step, lo, hi)
        return None


class SimCamera:
    """Renders depth-aligned RGB-D like an Orbbec camera with D2C alignment enabled."""

    def __init__(self, world: SimWorld, mount: CameraMount):
        self.world = world
        self.name = mount.name
        self.mount = mount
        m = world.model
        self._cam_id = m.camera(mount.name).id
        # Keep both renderers alive for the camera's lifetime: dropping a mujoco.Renderer while
        # another is in use corrupts the shared GL context on macOS (garbled frames).
        self._rgb = mujoco.Renderer(m, mount.height, mount.width)
        self._depth = mujoco.Renderer(m, mount.height, mount.width)
        self._depth.enable_depth_rendering()
        fy = (mount.height / 2) / math.tan(math.radians(m.cam_fovy[self._cam_id]) / 2)
        self._intr = CameraIntrinsics(
            width=mount.width,
            height=mount.height,
            fx=fy,
            fy=fy,
            cx=(mount.width - 1) / 2,
            cy=(mount.height - 1) / 2,
        )

    def intrinsics(self) -> CameraIntrinsics:
        return self._intr

    def read(self) -> RGBDFrame:
        d = self.world.data
        self._rgb.update_scene(d, camera=self._cam_id)
        rgb = self._rgb.render().copy()
        self._depth.update_scene(d, camera=self._cam_id)
        depth = self._depth.render().astype(np.float32)
        depth[(depth < self.mount.min_depth) | (depth > self.mount.max_depth)] = 0.0
        return RGBDFrame(rgb=rgb, depth_m=depth, intrinsics=self._intr, timestamp=self.world.time)

    def true_pose(self) -> np.ndarray:
        """Ground-truth ``T_base_cam`` in the OpenCV camera convention (sim only)."""
        d = self.world.data
        T_base_mjcam = make_transform(d.cam_xmat[self._cam_id].reshape(3, 3).copy(), d.cam_xpos[self._cam_id].copy())
        return T_base_mjcam @ T_MJCAM_CVCAM

    def close(self) -> None:
        self._rgb.close()
        self._depth.close()


def _quintic(s: float) -> float:
    """Minimum-jerk time scaling: 0 -> 1 with zero velocity and acceleration at both ends."""
    return s * s * s * (10 - 15 * s + 6 * s * s)
