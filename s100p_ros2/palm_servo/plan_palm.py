"""Plan wrist-camera motion with MoveIt and optionally submit it to the S100P."""
import argparse
from collections import deque
import json
import math
import signal
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Pose
from moveit_msgs.msg import Constraints, MoveItErrorCodes, OrientationConstraint, PositionConstraint
from moveit_msgs.srv import GetCartesianPath, GetMotionPlan, GetPositionFK
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive

from vision import MAX_AGE, RUNTIME, handeye, stamp, write_state

JOINTS = tuple(f"joint{i}" for i in range(1, 7))
DISTANCE = 0.35
BASE = "world"  # MoveIt planning frame; fixed identity world_to_base_link in the URDF, no TF publisher needed
TIP = "tcp_link"  # Zero TCP offset in the installed piper_x launch configuration.


def xyz(msg, values):
    msg.x, msg.y, msg.z = map(float, values)


class PalmPlanner(Node):
    def __init__(self, execute=False):
        super().__init__("palm_motion_planner")
        self.states = deque(maxlen=512)
        self.create_subscription(JointState, "/feedback/joint_states", self.remember, qos_profile_sensor_data)
        self.fk = self.create_client(GetPositionFK, "/compute_fk")
        self.plans = self.create_client(GetMotionPlan, "/plan_kinematic_path")
        self.cartesian = self.create_client(GetCartesianPath, "/compute_cartesian_path")
        self.camera = handeye()
        # Constrain the point 35 cm in front of the camera directly in MoveIt.
        self.offset = self.camera[:3, 3] + self.camera[:3, 2] * DISTANCE
        self.count = 0
        self.attempts = 0
        self.stopping = False
        self.execution = None
        self.step_m = .025
        if execute:
            from palm_execution import Execution
            self.execution = Execution(self)

    def remember(self, state):
        angles = dict(zip(state.name, state.position))
        if all(n in angles and math.isfinite(angles[n]) for n in JOINTS):
            self.states.append(state)

    def call(self, client, request, timeout):
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=timeout)
        if not future.done():
            future.cancel()
            raise TimeoutError(client.srv_name)
        return future.result()

    def flange(self, joints):
        req = GetPositionFK.Request()
        req.header.frame_id = BASE
        req.fk_link_names = [TIP]
        req.robot_state.joint_state = joints
        reply = self.call(self.fk, req, 2)
        if reply.error_code.val != MoveItErrorCodes.SUCCESS or not reply.pose_stamped:
            raise ValueError("FK failed")
        pose = reply.pose_stamped[0].pose
        p, q = pose.position, pose.orientation
        return np.array([p.x, p.y, p.z]), Rotation.from_quat([q.x, q.y, q.z, q.w])

    def plan(self, sample):
        if not self.states:
            return {"state": "waiting_for_joints"}
        exposure = min(self.states, key=lambda s: abs(stamp(s)-sample["stamp"]))
        if abs(stamp(exposure)-sample["stamp"]) > .05:
            return {"state": "waiting_for_synchronized_joints"}
        pos, rot = self.flange(exposure)
        wrist_palm = np.asarray(sample["camera_m"], dtype=float)
        if wrist_palm.shape != (3,) or not np.isfinite(wrist_palm).all() or wrist_palm[2] <= 0:
            return {"state": "invalid_palm"}
        target = pos + rot.apply(self.camera[:3, 3] + self.camera[:3, :3] @ wrist_palm)
        palm_in_model = target.copy()
        if self.execution:
            optical_goal = pos + rot.apply(self.offset)
            delta = target - optical_goal
            error = float(np.linalg.norm(delta))
            if error <= .005:
                return {"state": "centered", "error_mm": error * 1000}
            target = optical_goal + delta * min(1., self.step_m / error)
        # Straight-line Cartesian step with the camera orientation held: the optical goal point
        # moves to `target`, so the tool frame moves by the same vector. OMPL paths could wander.
        tip = target - rot.apply(self.offset)
        pose = Pose()
        xyz(pose.position, tip)
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = map(float, rot.as_quat())
        req = GetCartesianPath.Request()
        req.header.frame_id = BASE
        req.group_name = "arm"
        req.link_name = TIP
        req.waypoints = [pose]
        req.max_step = .005
        req.jump_threshold = 0.
        req.prismatic_jump_threshold = .1
        req.revolute_jump_threshold = .2
        req.avoid_collisions = True
        req.max_velocity_scaling_factor = req.max_acceleration_scaling_factor = .1
        start = self.states[-1]
        if not 0 <= time.time()-stamp(start) < MAX_AGE:
            return {"state": "waiting_for_fresh_joints"}
        if not 0 <= time.time()-sample["stamp"] < MAX_AGE:
            return {"state": "waiting_for_fresh_palm"}
        req.start_state.joint_state = start
        self.attempts += 1
        reply = self.call(self.cartesian, req, 4)
        report = {"sample_stamp": sample["stamp"], "target_base_m": target.tolist(),
                  "palm_base_model_m": palm_in_model.tolist(),
                  "palm_camera_m": wrist_palm.tolist(), "goal_distance_m": DISTANCE}
        trajectory = reply.solution.joint_trajectory
        if reply.error_code.val != MoveItErrorCodes.SUCCESS or reply.fraction < .999 or len(trajectory.points) < 2:
            write_state("last-palm-plan-rejection.json", dict(report, moveit_code=reply.error_code.val,
                                                              fraction=reply.fraction))
            return dict(report, state="plan_rejected", moveit_code=reply.error_code.val, fraction=reply.fraction)
        result = type("Planned", (), {"trajectory": reply.solution})()
        names = list(trajectory.joint_names)
        if len(names) != 6 or set(names) != set(JOINTS):
            return dict(report, state="unexpected_joint_names", joint_names=names)
        end = JointState(name=names, position=list(trajectory.points[-1].positions))
        end_p, end_r = self.flange(end)
        miss = float(np.linalg.norm(end_p + end_r.apply(self.offset) - target))
        if miss > .005:
            return dict(report, state="goal_missed", residual_mm=1000*miss)
        points = [{"time_s": p.time_from_start.sec + p.time_from_start.nanosec*1e-9,
                   "position_rad": list(p.positions)} for p in trajectory.points]
        self.count += 1
        report.update(state="planned", residual_mm=1000*miss, waypoints=len(points),
                      duration_s=points[-1]["time_s"], joint_names=names)
        write_state("last-palm-plan.json", dict(report, planned_at=time.time(), points=points))
        if self.execution:
            # Each observation drives a short, complete, time-parameterized MoveIt plan.
            # A lost client can never leave a full-workspace pursuit queued in the driver.
            if report["duration_s"] > 1.5:
                self.step_m = max(.005, self.step_m * .5)
                return dict(report, state="replan_shorter_step")
            outcome = self.execution.execute(result.trajectory, sample, report)
            if outcome.get("state") == "executed":
                self.step_m = .025  # recover the normal step after a shortened one
            return outcome
        return report

    def run(self):
        latest = None
        next_check = 0.
        if self.execution:
            self.execution.require_controller()
        while rclpy.ok() and not self.stopping:
            rclpy.spin_once(self, timeout_sec=.05)
            if self.execution and not self.execution.drives_ready():
                raise RuntimeError("Drive permission or fresh feedback lost; tracking stopped")
            if time.monotonic() < next_check:
                continue
            next_check = time.monotonic() + .20
            try:
                sample = json.loads((RUNTIME/"observation.json").read_text())
                if not 0 <= time.time()-sample["stamp"] < MAX_AGE:
                    report = {"state": "stale_observation"}
                elif not sample.get("valid"):
                    report = {"state": sample.get("reason", "no_target")}
                elif not (self.fk.service_is_ready() and self.cartesian.service_is_ready()):
                    report = {"state": "waiting_for_moveit"}
                elif sample["stamp"] == latest:
                    continue
                else:
                    latest = sample["stamp"]
                    report = self.plan(sample)
            except (TimeoutError, OSError, ValueError, KeyError) as exc:
                report = {"state": "input_or_service_error", "detail": str(exc)}
            status = dict(report, updated=time.time(), plans=self.count, attempts=self.attempts)
            if self.execution:
                write_state("palm-execution.json", dict(status, executed=self.execution.completed))
            else:
                write_state("palm-plan-status.json", status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="submit fresh plans to MoveIt")
    args = parser.parse_args()
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    planner = PalmPlanner(execute=args.execute)
    def request_stop(signum, frame):
        planner.stopping = True
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    try:
        planner.run()
    except RuntimeError as exc:
        if planner.execution:
            write_state("palm-execution.json", dict(state="execution_fault", detail=str(exc),
                        executed=planner.execution.completed, updated=time.time()))
        raise
    finally:
        try:
            if planner.execution:
                planner.execution.close()
        finally:
            planner.destroy_node()
            rclpy.try_shutdown()
