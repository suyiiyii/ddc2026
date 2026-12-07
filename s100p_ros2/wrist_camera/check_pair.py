"""Check for a recent pair of board and flange poses. Outputs one sample, not a calibration."""
import json
import time

from geometry_msgs.msg import PoseStamped
from message_filters import ApproximateTimeSynchronizer, Subscriber
import rclpy
from rclpy.node import Node


def describe(msg):
    p = msg.pose.position
    q = msg.pose.orientation
    stamp = msg.header.stamp
    return dict(frame=msg.header.frame_id, stamp_ns=stamp.sec * 1_000_000_000 + stamp.nanosec,
                position_m=[p.x, p.y, p.z], quaternion_xyzw=[q.x, q.y, q.z, q.w])


def main():
    rclpy.init()
    node = Node("wrist_calibration_preflight")
    target = Subscriber(node, PoseStamped, "/wrist/charuco/pose")
    flange = Subscriber(node, PoseStamped, "/wrist_calib/flange_pose")
    sync = ApproximateTimeSynchronizer([target, flange], queue_size=30, slop=0.05)
    pairs = []

    def check(a, b):
        if a.header.frame_id != "wrist_color_optical_frame" or b.header.frame_id != "base_link":
            return
        board, hand = describe(a), describe(b)
        if max(abs(time.time_ns() - pose["stamp_ns"]) for pose in (board, hand)) > 500_000_000:
            return
        pairs.append(dict(camera_to_board=board, base_to_flange=hand,
                          delta_ms=abs(board["stamp_ns"] - hand["stamp_ns"]) / 1e6))

    sync.registerCallback(check)
    try:
        end = time.monotonic() + 12
        while not pairs and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.1)
        if not pairs:
            raise SystemExit("No fresh, matching board/flange pose pair within 12 seconds")
        print(json.dumps(pairs[0], indent=2))
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
