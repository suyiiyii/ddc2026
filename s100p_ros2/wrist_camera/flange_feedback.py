"""Publish passive PiPER-X flange feedback for calibration. No control endpoints."""
import math
import time

from can.interfaces.socketcan import SocketcanBus
from geometry_msgs.msg import PoseStamped
import rclpy
from rclpy.node import Node
from scipy.spatial.transform import Rotation
from pyAgxArm import AgxArmFactory, ArmModel, create_agx_arm_config


def block_transmit(*args, **kwargs):
    raise RuntimeError("CAN transmission is disabled in the calibration feedback process")


def main():
    SocketcanBus.send = block_transmit
    rclpy.init()
    node = Node("wrist_calibration_flange")
    pub = node.create_publisher(PoseStamped, "/wrist_calib/flange_pose", 10)
    arm = AgxArmFactory.create_arm(create_agx_arm_config(
        robot=ArmModel.PIPER_X, interface="socketcan", channel="can0", firmeware_version="v189"))
    last_stamp = None

    def publish():
        nonlocal last_stamp
        pose = arm.get_flange_pose()
        if pose is None or pose.hz <= 0 or pose.timestamp == last_stamp:
            return
        if abs(time.time() - pose.timestamp) > 0.3 or not all(math.isfinite(x) for x in pose.msg):
            return
        msg = PoseStamped()
        msg.header.frame_id = "base_link"
        ns = round(pose.timestamp * 1e9)
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(ns, 1_000_000_000)
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = pose.msg[:3]
        q = Rotation.from_euler("xyz", pose.msg[3:]).as_quat()
        msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w = q
        pub.publish(msg)
        last_stamp = pose.timestamp

    try:
        arm.connect()
        node.create_timer(0.05, publish)
        rclpy.spin(node)
    finally:
        arm.disconnect()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
