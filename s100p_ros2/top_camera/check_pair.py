"""Check that overhead ChArUco and PiPER-X flange poses arrive closely matched in time."""
import argparse
import json
import time

from geometry_msgs.msg import PoseStamped
import rclpy
from rclpy.node import Node
from rgbd import stamp_ns


def describe(msg):
    p, q = msg.pose.position, msg.pose.orientation
    return {
        "frame_id": msg.header.frame_id,
        "stamp_ns": stamp_ns(msg),
        "position_m": [p.x, p.y, p.z],
        "quaternion_xyzw": [q.x, q.y, q.z, q.w],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", default="/top")
    parser.add_argument("--optical-frame", default="top_color_optical_frame")
    parser.add_argument("--max-skew-ms", type=float, default=50.0)
    parser.add_argument("--timeout", type=float, default=10.0)
    args = parser.parse_args()

    rclpy.init()
    node = Node("top_check_pair")
    targets, flanges = [], []
    node.create_subscription(PoseStamped, f"{args.prefix}/charuco/pose", lambda m: targets.append(describe(m)), 10)
    node.create_subscription(PoseStamped, "/wrist_calib/flange_pose", lambda m: flanges.append(describe(m)), 10)
    deadline = time.monotonic() + args.timeout
    matched = None
    try:
        while time.monotonic() < deadline and matched is None:
            rclpy.spin_once(node, timeout_sec=0.05)
            if targets and flanges:
                t = targets[-1]
                f = min(flanges[-30:], key=lambda x: abs(x["stamp_ns"] - t["stamp_ns"]))
                skew_ms = abs(t["stamp_ns"] - f["stamp_ns"]) / 1e6
                if skew_ms <= args.max_skew_ms and t["frame_id"] == args.optical_frame and f["frame_id"] == "base_link":
                    matched = {"skew_ms": round(skew_ms, 2), "target": t, "flange": f}
    finally:
        node.destroy_node()
        rclpy.shutdown()
    if matched is None:
        raise SystemExit(f"No matched /top/charuco/pose + /wrist_calib/flange_pose pair within {args.max_skew_ms} ms")
    print(json.dumps(matched, indent=2))


if __name__ == "__main__":
    main()
