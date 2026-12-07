"""Submit a live MoveIt trajectory and supervise it until the action is terminal."""
import json
import math
import time
import uuid

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from action_msgs.srv import CancelGoal
from controller_manager_msgs.srv import ListControllers, ListHardwareComponents, SwitchController
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.msg import MoveItErrorCodes
from rclpy.action import ActionClient
from rclpy.qos import qos_profile_sensor_data
from unique_identifier_msgs.msg import UUID

from vision import MAX_AGE, RUNTIME, stamp, write_state


def observation():
    try:
        sample = json.loads((RUNTIME / "observation.json").read_text())
        if sample["valid"] is True and 0 <= time.time() - sample["stamp"] <= MAX_AGE:
            point = np.asarray(sample["base_m"], dtype=float)
            if point.shape == (3,) and np.isfinite(point).all():
                return point
    except (OSError, KeyError, ValueError, TypeError):
        pass
    return None


class Execution:
    def __init__(self, node):
        self.node = node
        self.client = ActionClient(node, ExecuteTrajectory, "/execute_trajectory")
        self.cancel = node.create_client(CancelGoal, "/execute_trajectory/_action/cancel_goal")
        self.owns_controller = False
        self.completed = 0
        self.enabled_at = self.normal_at = 0.
        node.create_subscription(DiagnosticArray, "/feedback/motor_status", self.motors, qos_profile_sensor_data)
        node.create_subscription(DiagnosticArray, "/feedback/arm_status", self.arm, qos_profile_sensor_data)

    def motors(self, msg):
        enabled = {s.name for s in msg.status if s.level == DiagnosticStatus.OK and
                   any(k.key == "enabled" and k.value.lower() == "true" for k in s.values)}
        self.enabled_at = stamp(msg) if all(f"joint{i}" in enabled for i in range(1, 7)) else 0.

    def arm(self, msg):
        self.normal_at = stamp(msg) if len(msg.status) == 1 and msg.status[0].level == DiagnosticStatus.OK else 0.

    def drives_ready(self):
        now = time.time()
        return all(0 <= now - t <= MAX_AGE for t in (self.enabled_at, self.normal_at))

    def switch_controller(self, activate):
        client = self.node.create_client(SwitchController, "/controller_manager/switch_controller")
        try:
            if not client.wait_for_service(timeout_sec=2):
                raise RuntimeError("Trajectory controller manager is unavailable")
            req = SwitchController.Request()
            req.activate_controllers = ["arm_controller"] if activate else []
            req.deactivate_controllers = [] if activate else ["arm_controller"]
            req.strictness = SwitchController.Request.STRICT
            req.timeout.sec = 2
            if not self.node.call(client, req, 10).ok:
                raise RuntimeError("Controller switch refused; check actual drive enable state")
        finally:
            self.node.destroy_client(client)

    def require_controller(self):
        listing = self.node.create_client(ListControllers, "/controller_manager/list_controllers")
        try:
            if not listing.wait_for_service(timeout_sec=3):
                raise RuntimeError("S100P trajectory controller manager is unavailable")
            reply = self.node.call(listing, ListControllers.Request(), 10)
            state = next((c.state for c in reply.controller if c.name == "arm_controller"), None)
            if state not in ("active", "inactive"):
                raise RuntimeError(f"arm_controller is unavailable: {state}")
        finally:
            self.node.destroy_client(listing)
        if not self.client.wait_for_server(timeout_sec=3):
            raise RuntimeError("MoveIt execution action is unavailable")
        deadline = time.monotonic() + 2
        while not self.drives_ready() and time.monotonic() < deadline and not self.node.stopping:
            rclpy.spin_once(self.node, timeout_sec=.05)
        if self.node.stopping or not self.drives_ready():
            raise RuntimeError("Real tracking requires current, healthy feedback from six enabled drives")
        hardware = self.node.create_client(ListHardwareComponents, "/controller_manager/list_hardware_components")
        try:
            if not hardware.wait_for_service(timeout_sec=3):
                raise RuntimeError("Cannot query the S100P hardware component")
            reply = self.node.call(hardware, ListHardwareComponents.Request(), 10)
            label = next((c.state.label for c in reply.component if c.name == "S100P"), None)
            if label != "active":
                raise RuntimeError(f"S100P hardware component is {label}; restart ddc-s100p-trajectory")
        finally:
            self.node.destroy_client(hardware)
        if state == "active":
            # An already-active controller may hold a claim the hardware dropped after a drive loss.
            self.switch_controller(False)
        # The hardware interface only grants a claim for six already-enabled drives.
        self.switch_controller(True)
        self.owns_controller = True

    def close(self):
        if self.owns_controller:
            self.switch_controller(False)
            self.owns_controller = False

    def measured(self, names):
        if not self.node.states:
            return None
        state = self.node.states[-1]
        if not 0 <= time.time() - stamp(state) <= MAX_AGE:
            return None
        angles = dict(zip(state.name, state.position))
        return np.array([angles[n] for n in names])

    def invalid_reason(self, reference, names):
        if self.node.stopping:
            return "stop_requested"
        if not self.drives_ready():
            return "drive_not_ready"
        if self.measured(names) is None:
            return "joint_feedback_lost"
        current = observation()
        if current is None:
            return "palm_lost"
        if np.linalg.norm(current - reference) > .02:
            return "palm_moved"
        return None

    def confirm_hold(self, names):
        """Observe the real encoders before allowing another plan after a cancellation.

        Uses position stability only; the reported joint velocity has ~1.6 deg/s spikes at rest.
        """
        deadline = time.monotonic() + 2.
        start_stamp = None
        anchor = None
        while time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=.02)
            q = self.measured(names)
            if q is None:
                continue
            state = self.node.states[-1]
            if start_stamp is None or np.max(np.abs(q-anchor)) > math.radians(.15):
                start_stamp, anchor = stamp(state), q
            elif stamp(state) - start_stamp >= .2:
                return
        raise RuntimeError("Cancellation did not produce a confirmed hold in encoder feedback")

    def execute(self, planned, sample, report):
        traj = planned.joint_trajectory
        names = traj.joint_names
        reference = np.asarray(sample["base_m"], dtype=float)
        if reference.shape != (3,) or not np.isfinite(reference).all():
            return dict(report, state="invalid_palm")
        reason = self.invalid_reason(reference, names)
        if reason:
            return dict(report, state=reason)
        q = self.measured(names)
        if q is None or np.max(np.abs(q - traj.points[0].positions)) > .01:
            return dict(report, state="replan_from_current_joints")
        goal = ExecuteTrajectory.Goal()
        goal.trajectory = planned
        goal_id = UUID(uuid=list(uuid.uuid4().bytes))
        accepted = self.client.send_goal_async(goal, goal_uuid=goal_id)
        deadline = time.monotonic() + 3
        cancellation = None
        while not accepted.done():
            rclpy.spin_once(self.node, timeout_sec=.02)
            cancellation = cancellation or self.invalid_reason(reference, names)
            if time.monotonic() > deadline and not accepted.done():
                req = CancelGoal.Request()
                req.goal_info.goal_id = goal_id
                cancel = self.cancel.call_async(req)
                rclpy.spin_until_future_complete(self.node, cancel, timeout_sec=1)
                raise RuntimeError("No execution acknowledgement; inspect the controller before restarting")
        handle = accepted.result()
        if not handle.accepted:
            raise RuntimeError("MoveIt rejected the execution goal")
        result = handle.get_result_async()
        try:
            duration = report["duration_s"]
            write_state("palm-execution.json", dict(report, state="executing", updated=time.time(),
                                                   goal_id=bytes(handle.goal_id.uuid).hex()))
            deadline = time.monotonic() + 2 * duration + 2
            while not result.done():
                rclpy.spin_once(self.node, timeout_sec=.02)
                cancellation = cancellation or self.invalid_reason(reference, names)
                if time.monotonic() > deadline:
                    cancellation = cancellation or "execution_timeout"
                if cancellation:
                    break
        finally:
            if not result.done():
                handle.cancel_goal_async()
                rclpy.spin_until_future_complete(self.node, result, timeout_sec=2)
                if not result.done():
                    raise RuntimeError("Controller did not confirm a terminal result after cancellation")
        reply = result.result()
        if cancellation:
            if reply.status not in (GoalStatus.STATUS_CANCELED, GoalStatus.STATUS_SUCCEEDED):
                raise RuntimeError(f"Execution ended with status {reply.status} after {cancellation}")
            if cancellation == "execution_timeout":
                raise RuntimeError("Trajectory execution timed out")
            self.confirm_hold(names)
            return dict(report, state=cancellation, action_status=reply.status)
        if reply.status != GoalStatus.STATUS_SUCCEEDED or reply.result.error_code.val != MoveItErrorCodes.SUCCESS:
            raise RuntimeError(f"MoveIt execution failed: {reply.result.error_code.val}")
        q = self.measured(names)
        if q is None or np.max(np.abs(q - traj.points[-1].positions)) > math.radians(.5):
            raise RuntimeError("Execution result does not match the measured joint endpoint")
        self.completed += 1
        return dict(report, state="executed", executed=self.completed)
