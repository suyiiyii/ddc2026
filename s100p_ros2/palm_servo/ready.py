"""Move the S100P PiPER-X to the hand-tracking ready pose through MoveIt (slow, joint-space)."""
import argparse
import math
import time

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.msg import Constraints, JointConstraint, MoveItErrorCodes
from moveit_msgs.srv import GetMotionPlan
from rclpy.action import ActionClient

from plan_palm import JOINTS, PalmPlanner
from vision import write_state

# Camera ~0.35 m in front of / 0.44 m above the base, optical axis forward and slightly down.
# Plan-only probe (tools/ready_search.py) reached +-25 mm steps in all six directions from here.
READY_DEG = (0., 60., -50., 0., -10., 0.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", type=float, default=.1, help="MoveIt velocity/acceleration scaling")
    args = parser.parse_args()
    rclpy.init()
    node = PalmPlanner(execute=True)
    ex = node.execution
    try:
        ex.require_controller()
        t0 = time.monotonic()
        while not node.plans.service_is_ready() and time.monotonic() - t0 < 5:
            rclpy.spin_once(node, timeout_sec=.05)
        goal = np.radians(READY_DEG)
        q = ex.measured(list(JOINTS))
        if q is None:
            raise RuntimeError("No fresh joint feedback")
        if np.max(np.abs(q - goal)) < math.radians(1):
            print("Already at ready pose")
            return
        req = GetMotionPlan.Request()
        m = req.motion_plan_request
        m.group_name = "arm"
        m.goal_constraints = [Constraints(joint_constraints=[
            JointConstraint(joint_name=n, position=float(v), tolerance_above=.005, tolerance_below=.005, weight=1.)
            for n, v in zip(JOINTS, goal)])]
        m.allowed_planning_time = 3.
        m.num_planning_attempts = 3
        m.max_velocity_scaling_factor = m.max_acceleration_scaling_factor = args.scale
        m.start_state.joint_state = node.states[-1]
        res = node.call(node.plans, req, 8).motion_plan_response
        if res.error_code.val != MoveItErrorCodes.SUCCESS or not res.trajectory.joint_trajectory.points:
            raise RuntimeError(f"Ready-pose planning failed: {res.error_code.val}")
        pts = res.trajectory.joint_trajectory.points
        duration = pts[-1].time_from_start.sec + pts[-1].time_from_start.nanosec * 1e-9
        print(f"Moving to ready pose {READY_DEG} deg, {len(pts)} waypoints, {duration:.1f} s")
        client = ActionClient(node, ExecuteTrajectory, "/execute_trajectory")
        if not client.wait_for_server(timeout_sec=3):
            raise RuntimeError("MoveIt execution action is unavailable")
        accepted = client.send_goal_async(ExecuteTrajectory.Goal(trajectory=res.trajectory))
        rclpy.spin_until_future_complete(node, accepted, timeout_sec=3)
        handle = accepted.result()
        if handle is None or not handle.accepted:
            raise RuntimeError("MoveIt rejected the ready-pose trajectory")
        result = handle.get_result_async()
        deadline = time.monotonic() + 2 * duration + 3
        while not result.done():
            rclpy.spin_once(node, timeout_sec=.02)
            if not ex.drives_ready() or node.stopping or time.monotonic() > deadline:
                handle.cancel_goal_async()
                rclpy.spin_until_future_complete(node, result, timeout_sec=2)
                raise RuntimeError("Ready move interrupted (drive lost, stop or timeout)")
        reply = result.result()
        if reply.status != GoalStatus.STATUS_SUCCEEDED or reply.result.error_code.val != MoveItErrorCodes.SUCCESS:
            raise RuntimeError(f"Ready move failed: status {reply.status}, code {reply.result.error_code.val}")
        t0 = time.monotonic()
        while time.monotonic() - t0 < 1.:
            rclpy.spin_once(node, timeout_sec=.02)
        q = ex.measured(list(JOINTS))
        err = float(np.degrees(np.max(np.abs(q - goal)))) if q is not None else float("nan")
        if not err <= 2.:
            raise RuntimeError(f"Arm did not reach the ready pose: max joint error {err:.2f} deg "
                               "(controller may have rejected an out-of-limit start; check ctrl_mode)")
        write_state("ready.json", {"state": "ready", "target_deg": READY_DEG, "max_err_deg": err, "updated": time.time()})
        print(f"Ready pose reached, max joint error {err:.2f} deg")
    finally:
        ex.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
