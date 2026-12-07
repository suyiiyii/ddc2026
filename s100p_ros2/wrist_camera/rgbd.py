"""Capture synchronized wrist RGB-D or publish a ChArUco pose for hand-eye calibration."""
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


class WristVision(Node):
    def __init__(self, mode, output, board):
        super().__init__("wrist_" + mode)
        self.bridge = CvBridge()
        self.output = output
        self.saved = None
        streams = [(Image, "color/image_raw"), (CameraInfo, "color/camera_info")]
        if mode == "capture":
            streams.extend([(Image, "depth/image_raw"), (CameraInfo, "depth/camera_info")])
        else:
            self.board = board
            self.marker_detector = cv2.aruco.ArucoDetector(
                cv2.aruco.getPredefinedDictionary(board.dictionary))
            self.board_ids = set(board.cv().getIds().ravel().tolist())
            self.pose_pub = self.create_publisher(PoseStamped, "/wrist/charuco/pose", 10)
        self.subs = [Subscriber(self, typ, "/wrist/" + name, qos_profile=qos_profile_sensor_data)
                     for typ, name in streams]
        self.sync = ApproximateTimeSynchronizer(self.subs, queue_size=15, slop=0.035)
        self.sync.registerCallback(self.capture if mode == "capture" else self.target)

    def target(self, image, info):
        intrinsics = optics(image, info)
        rgb = self.bridge.imgmsg_to_cv2(image, "rgb8")
        # A different ChArUco layout can share marker IDs with this board.
        _, ids, _ = self.marker_detector.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        if ids is None:
            return
        if not set(ids.ravel().tolist()).issubset(self.board_ids):
            self.get_logger().warn("Frame contains marker IDs outside the configured board",
                                   throttle_duration_sec=30)
            return
        pose = detect_board(rgb, intrinsics, self.board)
        if pose is None or not np.isfinite(pose.reproj_px) or pose.reproj_px > 1.0 or pose.T_cam_board[2, 3] <= 0:
            return
        msg = PoseStamped()
        msg.header = image.header
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = pose.T_cam_board[:3, 3]
        q = Rotation.from_matrix(pose.T_cam_board[:3, :3]).as_quat()
        msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w = q
        self.pose_pub.publish(msg)

    def capture(self, color, color_info, depth, depth_info):
        optics(color, color_info)
        optics(depth, depth_info)
        if ((color.width, color.height, color.header.frame_id) !=
                (depth.width, depth.height, depth.header.frame_id) or
                not np.allclose(color_info.k, depth_info.k)):
            raise ValueError("Depth image does not match the color optical frame and intrinsics")
        bgr = self.bridge.imgmsg_to_cv2(color, "bgr8")
        if depth.encoding != "16UC1":
            raise ValueError(f"Expected millimetre depth (16UC1), got {depth.encoding}")
        mm = self.bridge.imgmsg_to_cv2(depth, "passthrough")
        valid = mm != 0
        if not np.any(valid):
            return
        folder = self.output / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        folder.mkdir(parents=True, exist_ok=False)
        lo, hi = np.percentile(mm[valid], [2, 98])
        scaled = np.uint8(np.clip(255 * (mm.astype(float) - lo) / max(hi - lo, 1), 0, 255))
        preview = cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO)
        preview[~valid] = 0
        for name, data in [("color.png", bgr), ("depth_mm.png", mm), ("depth_preview.png", preview)]:
            if not cv2.imwrite(str(folder / name), data):
                raise OSError(f"Could not write {name}")
        def metadata(msg, info):
            return dict(frame=msg.header.frame_id, stamp_ns=stamp_ns(msg), encoding=msg.encoding,
                        width=msg.width, height=msg.height, K=list(info.k), D=list(info.d),
                        R=list(info.r), P=list(info.p), distortion_model=info.distortion_model)
        report = dict(color=metadata(color, color_info), depth=metadata(depth, depth_info),
                      delta_ms=abs(stamp_ns(color)-stamp_ns(depth))/1e6,
                      valid_depth_fraction=float(valid.mean()), depth_median_mm=float(np.median(mm[valid])),
                      preview_range_mm=[float(lo), float(hi)])
        (folder / "metadata.json").write_text(json.dumps(report, indent=2) + "\n")
        self.saved = folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["capture", "target"])
    parser.add_argument("--output", type=Path, default=Path("/root/agx_arm_ws/wrist_camera/captures"))
    parser.add_argument("--timeout", type=float, default=25, help="Capture timeout in seconds")
    parser.add_argument("--squares", type=int, nargs=2, default=(12, 9), metavar=("X", "Y"))
    parser.add_argument("--square-mm", type=float, default=15.0)
    parser.add_argument("--marker-mm", type=float, default=11.25)
    args = parser.parse_args()
    if min(args.squares) < 2 or not 0 < args.marker_mm < args.square_mm:
        parser.error("Board must have at least 2×2 squares and 0 < marker-mm < square-mm")
    board = Board(tuple(args.squares), args.square_mm / 1000, args.marker_mm / 1000)
    rclpy.init()
    node = WristVision(args.mode, args.output, board)
    try:
        if args.mode == "target":
            rclpy.spin(node)
        else:
            deadline = time.monotonic() + args.timeout
            while node.saved is None and time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.2)
            if node.saved is None:
                raise SystemExit("No synchronized color, valid depth and CameraInfo received")
            print(node.saved)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
