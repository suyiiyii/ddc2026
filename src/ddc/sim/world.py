"""MuJoCo implementations of the ``ddc.interfaces`` Arm and Camera.

The simulation is single-threaded and deterministic: blocking calls such as ``SimArm.move_j`` advance
physics themselves, and cameras render the current state on demand. ``timeout`` arguments are in
simulated seconds.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .. import kinematics, robot
from ..geometry import T_MJCAM_CVCAM, make_transform
from ..interfaces import CameraIntrinsics, RGBDFrame
from .scene import GEMINI_305, GEMINI_335, CameraMount, SceneConfig, build_model

ARM_JOINTS = [f"joint{i}" for i in range(1, 7)]


class SimWorld:
    def __init__(self, cfg: SceneConfig | None = None, *, spec: mujoco.MjSpec | None = None,
                 gripper_width: float = robot.GRIPPER_MAX_WIDTH):
        self.cfg = cfg or SceneConfig()
        self.model = build_model(self.cfg) if spec is None else spec.compile()
        self.data = mujoco.MjData(self.model)
        self._step_hooks: list[Callable[[], None]] = []
        self.arm = SimArm(self)
        noise = self.cfg.depth_noise
        self.cameras = {
            GEMINI_335.name: SimCamera(self, GEMINI_335, noise),
            GEMINI_305.name: SimCamera(self, GEMINI_305, noise),
        }
        self.arm.reset(robot.READY_JOINTS, gripper_width)

    @property
    def time(self) -> float:
        return float(self.data.time)

    def add_step_hook(self, fn: Callable[[], None]) -> None:
        """Called after every physics step (e.g. to sync an interactive viewer)."""
        self._step_hooks.append(fn)

    def remove_step_hook(self, fn: Callable[[], None]) -> None:
        self._step_hooks.remove(fn)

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


def calibrated_overhead(cfg: SceneConfig, n: int = 20) -> np.ndarray:
    """``T_base_overhead`` found the way the real one is: hand-eye calibration with the ChArUco board in the
    gripper (``ddc.calibrate``), in a separate world with the same overhead mount. Never the true pose.
    Sim residual is ~0.3 mm / 0.05 deg (no image noise); on site expect ~2 mm / 0.5 deg."""
    from .. import calib
    from ..calibrate import SIM_OVERHEAD_NOMINAL

    w = SimWorld(SceneConfig(board="gripper", objects=[], overhead_pos=cfg.overhead_pos, overhead_target=cfg.overhead_target))
    try:
        samples = calib.collect(w.arm, w.cameras["overhead"], SIM_OVERHEAD_NOMINAL, n=n)
        if len(samples) < 12:  # same acceptance as python -m ddc.calibrate
            raise RuntimeError(f"sim overhead calibration saw the board in only {len(samples)}/{n} poses; move SIM_OVERHEAD_NOMINAL")
        return calib.solve(samples, eye_in_hand=False).T
    finally:
        w.close()


def calibrated_wrist(cfg: SceneConfig, n: int = 20) -> np.ndarray:
    """``T_flange_wrist`` found the way the real one is: eye-in-hand calibration with the ChArUco board on the
    table (``python -m ddc.calibrate wrist``), in a separate world with the same wrist mount. Never the true mount."""
    return _calibrated_wrist(tuple(cfg.wrist_offset), cfg.wrist_look_ahead, n).copy()


@functools.lru_cache(maxsize=4)
def _calibrated_wrist(offset: tuple, look_ahead: float, n: int) -> np.ndarray:
    from .. import calib
    from ..geometry import invert, top_down_rotation

    w = SimWorld(SceneConfig(board="table", objects=[], wrist_offset=offset, wrist_look_ahead=look_ahead))
    try:
        # Flange (so the wrist camera) where it was over the board with stock fingers: a finger sleeve only lowers the
        # TCP; asking TCP 0.15 with a 5 cm sleeve is out of top-down reach (no IK -> NaN controls, 0/20 views).
        nominal = w.arm.solve_ik(make_transform(top_down_rotation(0.0), (*w.cfg.board_xy, 0.15 - robot.FINGER_EXT_M)) @ invert(robot.T_FLANGE_TCP))
        if nominal is None:
            raise RuntimeError("sim wrist calibration: no top-down pose over the board")
        samples = calib.collect(w.arm, w.cameras["wrist"], nominal, n=n)
        if len(samples) < 12:  # same acceptance as python -m ddc.calibrate
            raise RuntimeError(f"sim wrist calibration saw the board in only {len(samples)}/{n} poses")
        return calib.solve(samples, eye_in_hand=True).T
    finally:
        w.close()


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
        self.halted = False  # set by stop() (any thread); motion is refused until resume()
        # Firmware-style feedback (pyAgxArm get_arm_status names): a refused target sets the code, it
        # is cleared by the next accepted command.
        self.arm_status, self.motion_status = "NORMAL", robot.ARRIVED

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

    def status(self) -> dict:
        # The finger actuator's force stands in for the gripper's measured force.
        force = abs(float(self.world.data.actuator_force[self._grip_act]))
        # halted wins: a stop() racing a move that is just starting must not read NORMAL.
        return {"arm_status": "EMERGENCY_STOP" if self.halted else self.arm_status, "motion_status": self.motion_status,
                "gripper_width": round(self.gripper_width(), 4), "gripper_force": round(force, 3)}

    # -- motion ----------------------------------------------------------------------------------
    def move_j(self, joints, timeout: float = 10.0) -> bool:
        target = np.asarray(joints, float)
        if self.halted:
            return False
        if target.shape != (6,) or np.any(target < self._limits[:, 0] - 1e-6) or np.any(target > self._limits[:, 1] + 1e-6):
            self.arm_status = "TARGET_POS_EXCEEDS_LIMIT"
            return False
        return self._follow([self.world.data.ctrl[self._act].copy(), target], timeout)

    def _follow(self, path: list[np.ndarray], timeout: float) -> bool:
        """Drive the joint targets along ``path`` (piecewise linear, one quintic time profile), then
        wait until the arm settles on the last point (motion_status ARRIVED)."""
        self.arm_status, self.motion_status = "NORMAL", robot.NOT_ARRIVED
        d = self.world.data
        seg = np.array([np.max(np.abs(b - a)) for a, b in zip(path, path[1:])])
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        duration = max(0.3, float(cum[-1]) / self.max_joint_speed)
        dt = self.world.model.opt.timestep
        t0 = self.world.time
        n = max(1, math.ceil(duration / dt))
        for i in range(1, n + 1):
            if self.halted:  # e-stop mid-move: hold where the arm is now
                d.ctrl[self._act] = self.joint_angles()
                self.world.settle(0.1)
                return False
            dist = _quintic(i / n) * cum[-1]
            k = min(int(np.searchsorted(cum, dist, side="right")) - 1, len(seg) - 1)
            f = (dist - cum[k]) / seg[k] if seg[k] > 0 else 0.0
            d.ctrl[self._act] = path[k] + f * (path[k + 1] - path[k])
            self.world.step()
            if self.world.time - t0 > timeout:
                return False
        target = path[-1]
        while self.world.time - t0 < timeout:
            err = np.max(np.abs(self.joint_angles() - target))
            vel = np.max(np.abs(d.qvel[self._dadr]))
            if err < self.joint_tolerance and vel < 0.01:
                self.motion_status = robot.ARRIVED
                return True
            self.world.step()
        return False

    def move_p(self, T_base_flange: np.ndarray, timeout: float = 10.0) -> bool:
        if self.halted:
            return False
        q = self.solve_ik(T_base_flange)
        if q is None:
            self.arm_status = "NO_SOLUTION"
            return False
        return self.move_j(q, timeout=timeout)

    def move_l(self, T_base_flange: np.ndarray, timeout: float = 10.0, step: float = 0.01) -> bool:
        """Straight-line flange move (pyAgxArm ``move_l``): IK at ``step`` m waypoints along the line,
        each seeded from the one before so the arm stays on its branch, driven as one trajectory."""
        if self.halted:
            return False
        T0, T1 = self.flange_pose(), np.asarray(T_base_flange, float)
        turn = Rotation.from_matrix(T0[:3, :3].T @ T1[:3, :3]).as_rotvec()
        n = max(1, math.ceil(np.linalg.norm(T1[:3, 3] - T0[:3, 3]) / step))
        q, path = self.joint_angles(), [self.world.data.ctrl[self._act].copy()]
        for s in np.arange(1, n + 1) / n:
            T = make_transform(T0[:3, :3] @ Rotation.from_rotvec(s * turn).as_matrix(), T0[:3, 3] + s * (T1[:3, 3] - T0[:3, 3]))
            q = self.solve_ik(T, seeds=[q])
            if q is None:
                self.arm_status = "NO_SOLUTION"
                return False
            path.append(q)
        return self._follow(path, timeout)

    def set_gripper(self, width_m: float, force: float = 1.0, timeout: float = 3.0) -> bool:
        """Returns True once the fingers stop: at the target, or blocked by a grasped object.
        shortcut: ``force`` is not mapped onto the finger actuator (fixed +-10 N, which the sim grasps
        are tuned for); status() reports the actuator's actual force. Map it if force tuning matters."""
        if self.halted:
            return False
        d = self.world.data
        target = float(np.clip(width_m, 0.0, robot.GRIPPER_MAX_WIDTH))
        d.ctrl[self._grip_act] = target / 2
        t0 = self.world.time
        self.world.settle(0.05)
        last_w, last_t = self.gripper_width(), self.world.time
        while self.world.time - t0 < timeout:
            w = self.gripper_width()
            if abs(w - target) < 0.001:
                return True
            # Stalled short of the target = blocked by a grasped object. Judged on the opening itself over
            # 0.1 s windows: one finger's velocity dipped below threshold mid-open and returned too early.
            if self.world.time - last_t >= 0.1:
                if abs(w - last_w) < 0.0005:
                    return True
                last_w, last_t = w, self.world.time
            self.world.step()
        return False

    def stop(self) -> None:
        """E-stop (safe from another thread): the current move halts in place, later ones are refused."""
        self.halted = True
        self.arm_status = "EMERGENCY_STOP"

    def resume(self) -> None:
        self.halted = False
        self.arm_status = "NORMAL"

    # -- kinematics ------------------------------------------------------------------------------
    def fk(self, joints) -> np.ndarray:
        m, d = self.world.model, self._ik_data
        d.qpos[self._qadr] = joints
        mujoco.mj_kinematics(m, d)
        return make_transform(d.site_xmat[self._flange].reshape(3, 3).copy(), d.site_xpos[self._flange].copy())

    def solve_ik(self, T_target: np.ndarray, seeds=None, **kw) -> np.ndarray | None:
        return kinematics.solve_ik(self.fk, T_target, self.joint_angles(), seeds, **kw)


class SimCamera:
    """Renders depth-aligned RGB-D like an Orbbec camera with D2C alignment enabled."""

    def __init__(self, world: SimWorld, mount: CameraMount, noise: bool = True):
        self.world = world
        self.name = mount.name
        self.mount = mount
        self.noise = noise
        self._rng = np.random.default_rng(0)  # same frames for the same run
        m = world.model
        self._cam_id = m.camera(mount.name).id
        # Keep both renderers alive for the camera's lifetime: dropping a mujoco.Renderer while
        # another is in use corrupts the shared GL context on macOS (garbled frames).
        self._rgb = mujoco.Renderer(m, mount.height, mount.width)
        self._depth = mujoco.Renderer(m, mount.height, mount.width)
        self._depth.enable_depth_rendering()
        self._seg: mujoco.Renderer | None = None  # made on first read_segmented(), kept like the others
        # Loose objects are the bodies on a free joint: segments are told apart by that, never by name.
        self._loose = np.zeros(m.nbody, bool)
        for b in range(m.nbody):
            self._loose[b] = m.body_jntnum[b] > 0 and m.jnt_type[m.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE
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
        if self.noise:
            depth = self._degrade(depth)
        depth[(depth < self.mount.min_depth) | (depth > self.mount.max_depth)] = 0.0
        return RGBDFrame(rgb=rgb, depth_m=depth, intrinsics=self._intr, timestamp=self.world.time)

    def _degrade(self, depth: np.ndarray) -> np.ndarray:
        """Real-sensor depth: distance-dependent noise, holes beside depth jumps (edges, thin things) and
        random hole blobs, with the parameters of ``self.mount``."""
        m, rng = self.mount, self._rng
        valid = depth > 0
        out = depth + (rng.standard_normal(depth.shape, np.float32) * (m.depth_sigma * depth * depth)).astype(np.float32)
        k = np.ones((3, 3), np.uint8)
        jump = (cv2.dilate(depth, k) - cv2.erode(depth, k)) > 0.01
        holes = jump & (rng.random(depth.shape) < m.edge_holes)
        if m.blob_holes:
            H, W = depth.shape
            blocks = rng.random((-(-H // 16), -(-W // 16))) < m.blob_holes
            holes |= np.kron(blocks, np.ones((16, 16), bool))[:H, :W]
        out[holes | ~valid] = 0.0
        return out

    def read_segmented(self, names: bool = False):
        """A frame plus one boolean mask per visible loose object (MuJoCo segmentation rendering), without
        names unless ``names`` (then a third item: the body names). Ground truth for tests and evaluation only
        (仿真只模拟硬件); the app's fast layer runs YOLOE on ``read()``."""
        frame = self.read()
        if self._seg is None:
            self._seg = mujoco.Renderer(self.world.model, self.mount.height, self.mount.width)
            self._seg.enable_segmentation_rendering()
        self._seg.update_scene(self.world.data, camera=self._cam_id)
        ids = self._seg.render()
        m = self.world.model
        geom = np.where(ids[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, ids[..., 0], -1)
        body = np.where(geom >= 0, m.body_rootid[m.geom_bodyid[np.clip(geom, 0, None)]], -1)  # parts of one object share the root
        loose = np.where((body >= 0) & self._loose[np.clip(body, 0, None)], body, -1)
        bodies = [b for b in np.unique(loose) if b >= 0]
        masks = [loose == b for b in bodies]
        return (frame, masks, [m.body(b).name for b in bodies]) if names else (frame, masks)

    def true_pose(self) -> np.ndarray:
        """Ground-truth ``T_base_cam`` in the OpenCV camera convention (sim only)."""
        d = self.world.data
        T_base_mjcam = make_transform(d.cam_xmat[self._cam_id].reshape(3, 3).copy(), d.cam_xpos[self._cam_id].copy())
        return T_base_mjcam @ T_MJCAM_CVCAM

    def close(self) -> None:
        for r in (self._rgb, self._depth, self._seg):
            if r is not None:
                r.close()


def _quintic(s: float) -> float:
    """Minimum-jerk time scaling: 0 -> 1 with zero velocity and acceleration at both ends."""
    return s * s * s * (10 - 15 * s + 6 * s * s)
