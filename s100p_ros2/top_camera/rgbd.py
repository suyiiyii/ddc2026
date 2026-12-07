"""Capture synchronized overhead RGB-D or publish a ChArUco pose for eye-to-hand calibration."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import time

import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from message_filters import ApproximateTimeSynchronizer, Subscriber
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image

from ddc.calib import Board, detect_board
from ddc.interfaces import CameraIntrinsics


def stamp_ns(msg):
    stamp = msg.header.stamp
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def optics(image, info):
    if (image.width, image.height, image.header.frame_id) != (info.width, info.height, info.header.frame_id):
        raise ValueError("Image and CameraInfo dimensions or optical frame differ")
    if not info.header.frame_id or info.k[0] <= 0 or info.k[4] <= 0:
        raise ValueError("Missing optical frame or focal length")
    if info.distortion_model not in ("plumb_bob", "rational_polynomial") and any(info.d):
        raise ValueError(f"Unsupported distortion model {info.distortion_model}")
    return CameraIntrinsics(info.width, info.height, info.k[0], info.k[4], info.k[2], info.k[5], tuple(info.d))


class TopVision(Node):
    def __init__(self, mode, output, board, prefix="/top", reproj_max=1.5):
        super().__init__("top_" + mode)
        self.bridge = CvBridge()
        self.output = output
        self.saved = None
        self.reproj_max = reproj_max
        streams = [(Image, "color/image_raw"), (CameraInfo, "color/camera_info")]
        if mode == "capture":
            streams.extend([(Image, "depth/image_raw"), (CameraInfo, "depth/camera_info")])
        else:
            self.board = board
            self.marker_detector = cv2.aruco.ArucoDetector(
                cv2.aruco.getPredefinedDictionary(board.dictionary))
            self.board_ids = set(board.cv().getIds().ravel().tolist())
            self.pose_pub = self.create_publisher(PoseStamped, f"{prefix}/charuco/pose", 10)
        self.subs = [Subscriber(self, typ, f"{prefix}/{name}", qos_profile=qos_profile_sensor_data)
                     for typ, name in streams]
        self.sync = ApproximateTimeSynchronizer(self.subs, queue_size=15, slop=0.04)
        self.sync.registerCallback(self.capture if mode == "capture" else self.target)

    def target(self, image, info):
        intrinsics = optics(image, info)
        rgb = self.bridge.imgmsg_to_cv2(image, "rgb8")
        _, ids, _ = self.marker_detector.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        if ids is None:
            return
        if not set(ids.ravel().tolist()).issubset(self.board_ids):
            self.get_logger().warn("Frame contains marker IDs outside the configured board",
                                   throttle_duration_sec=30)
            return
        pose = detect_board(rgb, intrinsics, self.board)
        if pose is None or not np.isfinite(pose.reproj_px) or pose.reproj_px > self.reproj_max or pose.T_cam_board[2, 3] <= 0:
            return
        msg = PoseStamped()
        msg.header = image.header
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = pose.T_cam_board[:3, 3]
        q = Rotation.from_matrix(pose.T_cam_board[:3, :3]).as_quat()
        msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w = q
        self.pose_pub.publish(msg)

    def capture(self, color, color_info, depth, depth_info):
        if self.saved is not None:
            return
        intrinsics = optics(color, color_info)
        optics(depth, depth_info)
        rgb = self.bridge.imgmsg_to_cv2(color, "rgb8")
        depth_mm = self.bridge.imgmsg_to_cv2(depth, "passthrough")
        folder = self.output / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        folder.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(folder / "color.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(folder / "depth_mm.png"), depth_mm)
        valid = depth_mm > 0
        report = {
            "color_frame_id": color.header.frame_id,
            "depth_frame_id": depth.header.frame_id,
            "size": [color.width, color.height],
            "skew_ms": abs(stamp_ns(color) - stamp_ns(depth)) / 1e6,
            "valid_depth_pct": round(100.0 * float(valid.mean()), 2),
            "median_depth_mm": int(np.median(depth_mm[valid])) if np.any(valid) else 0,
            "intrinsics": {"fx": intrinsics.fx, "fy": intrinsics.fy, "cx": intrinsics.cx, "cy": intrinsics.cy, "dist": list(intrinsics.dist)},
        }
        (folder / "metadata.json").write_text(json.dumps(report, indent=2) + "\n")
        self.saved = folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["capture", "target"])
    parser.add_argument("--prefix", default="/top")
    parser.add_argument("--output", type=Path, default=Path("/root/agx_arm_ws/top_camera/captures"))
    parser.add_argument("--timeout", type=float, default=25, help="Capture timeout in seconds")
    parser.add_argument("--reproj-max", type=float, default=1.5, help="Max ChArUco reprojection RMS (px)")
    parser.add_argument("--squares", type=int, nargs=2, default=(12, 9), metavar=("X", "Y"))
    parser.add_argument("--square-mm", type=float, default=15.0)
    parser.add_argument("--marker-mm", type=float, default=11.25)
    args = parser.parse_args()
    if min(args.squares) < 2 or not 0 < args.marker_mm < args.square_mm:
        parser.error("Board must have at least 2x2 squares and 0 < marker-mm < square-mm")
    board = Board(tuple(args.squares), args.square_mm / 1000, args.marker_mm / 1000)
    rclpy.init()
    node = TopVision(args.mode, args.output, board, prefix=args.prefix, reproj_max=args.reproj_max)
    try:
        if args.mode == "target":
            rclpy.spin(node)
        else:
            deadline = time.monotonic() + args.timeout
            while node.saved is None and time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.1)
            if node.saved is None:
                raise SystemExit("Timed out waiting for synchronized /top RGB-D frames")
            print(node.saved)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
