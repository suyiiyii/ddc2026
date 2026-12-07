"""Read the six measured axes and the controller status from the PiPER-X ROS driver."""
import json
import math
import time

import rclpy
from diagnostic_msgs.msg import DiagnosticArray
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState


AXES = tuple(f"joint{i}" for i in range(1, 7))


def stamp(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9


def assemble(joints, motors, controller, now):
    ages = [now - stamp(msg) for msg in (joints, motors, controller)]
    if min(ages) < 0 or max(ages) > 0.30:
        raise ValueError("feedback expired")
    indexes = {name: i for i, name in enumerate(joints.name)}
    drives = {s.name: s for s in motors.status}
    if (len(indexes) != len(joints.name) or len(drives) != len(motors.status)
            or not all(axis in indexes and axis in drives for axis in AXES)):
        raise ValueError("incomplete or duplicate joint names")
    if len(joints.position) != len(joints.name) or len(controller.status) != 1:
        raise ValueError("incomplete joint positions or controller status")

    axes = {}
    for axis in AXES:
        position = joints.position[indexes[axis]]
        if not math.isfinite(position):
            raise ValueError(f"invalid position for {axis}")
        drive = drives[axis]
        fields = {kv.key: kv.value for kv in drive.values}
        axes[axis] = {
            "position_deg": round(math.degrees(position), 3),
            "enabled": {"true": True, "false": False}.get(fields.get("enabled")),
            "driver_message": drive.message,
        }
    arm = controller.status[0]
    return {"source": "S100P PiPER-X", "sample_time": stamp(joints),
            "oldest_age_ms": round(max(ages) * 1000, 1),
            "controller": arm.message, "axes": axes}


def main():
    rclpy.init()
    node = rclpy.create_node("palm_servo_hardware_status")
    snapshot = None
    reason = "waiting for synchronized driver feedback"

    def received(joints, motors, controller):
        nonlocal snapshot, reason
        try:
            snapshot = assemble(joints, motors, controller, node.get_clock().now().nanoseconds / 1e9)
        except ValueError as exc:
            reason = str(exc)

    try:
        sources = [Subscriber(node, cls, topic, qos_profile=qos_profile_sensor_data) for cls, topic in (
            (JointState, "/feedback/joint_states"),
            (DiagnosticArray, "/feedback/motor_status"),
            (DiagnosticArray, "/feedback/arm_status"))]
        sync = ApproximateTimeSynchronizer(sources, queue_size=12, slop=0.06)
        sync.registerCallback(received)
        deadline = time.monotonic() + 3
        while snapshot is None and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
        print(json.dumps(snapshot if snapshot is not None else {"unavailable": reason}, ensure_ascii=False))
        return 0 if snapshot is not None else 1
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
