"""Measure one palm using registered wrist RGB-D and the calibrated flange transform."""
import json
import os
from collections import deque
from pathlib import Path
import threading
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image

from ddc.calib import load
from ddc.geometry import make_transform, transform_points
from model.mp_palmdet import MPPalmDet

HERE = Path(__file__).resolve().parent
RUNTIME = Path("/run/ddc-palm-servo")
CALIB = Path("/root/ddc2026/calib/handeye.json")
OPTICAL = "wrist_color_optical_frame"
MAX_AGE = 0.30


def handeye():
    matrix = load(CALIB)["T_flange_wrist"]
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1])
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1.0)):
        raise ValueError(f"Invalid rigid transform in {CALIB}")
    return matrix


def write_state(name, data):
    path = RUNTIME / name
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(data, allow_nan=False))
    os.replace(temp, path)


def stamp(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def pose_matrix(p, q):
    return make_transform(Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix(), [p.x, p.y, p.z])


def palm_point(row, depth_mm, info):
    points = row[4:-1].reshape(7, 2)
    if not np.isfinite(points).all():
        return None
    center = np.median(points, axis=0)
    hull = cv2.convexHull(np.rint(center + 0.65 * (points - center)).astype(np.int32))
    mask = np.zeros(depth_mm.shape, np.uint8)
    cv2.fillConvexPoly(mask, hull, 1)
    y, x = np.nonzero(mask)
    if len(x) < 16:
        return None
    depths = depth_mm[y, x] * 0.001
    valid = (depths >= 0.12) & (depths <= 2.0)
    if valid.sum() < max(12, len(x) * 0.5):
        return None
    z = np.median(depths[valid])
    close = valid & (np.abs(depths - z) <= max(0.018, 0.04*z))
    if close.sum() < max(12, valid.sum() * 0.65):
        return None
    uv = np.array([np.median(x[close]), np.median(y[close])])
    ray = cv2.undistortPoints(uv.reshape(1, 1, 2), np.reshape(info.k, (3, 3)), np.asarray(info.d)).ravel()
    return uv, np.r_[ray, 1.0] * np.median(depths[close])


class Reader(Node):
    def __init__(self):
        super().__init__("wrist_palm_measurement")
        self.lock = threading.Lock()
        self.latest = None
        self.poses = deque(maxlen=64)
        self.sources = [Subscriber(self, cls, topic, qos_profile=qos_profile_sensor_data) for cls, topic in (
            (Image, "/wrist/color/image_raw"), (Image, "/wrist/depth/image_raw"),
            (CameraInfo, "/wrist/color/camera_info"))]
        self.sync = ApproximateTimeSynchronizer(self.sources, 5, 0.025)
        self.sync.registerCallback(self.on_frame)
        self.create_subscription(PoseStamped, "/wrist_calib/flange_pose", self.on_pose, qos_profile_sensor_data)

    def on_frame(self, rgb, depth, info):
        with self.lock:
            self.latest = (rgb, depth, info)

    def on_pose(self, msg):
        if msg.header.frame_id == "base_link":
            with self.lock:
                self.poses.append((stamp(msg), pose_matrix(msg.pose.position, msg.pose.orientation)))

    def take(self):
        with self.lock:
            latest, self.latest = self.latest, None
            return latest

    def flange_at(self, timestamp):
        with self.lock:
            if not self.poses:
                return None
            t, pose = min(self.poses, key=lambda item: abs(item[0] - timestamp))
            return (pose, t - timestamp) if abs(t - timestamp) <= 0.035 else None


def observe(inputs, node, bridge, detector, extrinsic):
    rgb, depth, info = inputs
    timestamp = stamp(rgb)
    out = dict(stamp=timestamp, valid=False)
    if not 0 <= time.time() - timestamp <= MAX_AGE:
        return dict(out, reason="stale_image")
    if (any(msg.header.frame_id != OPTICAL or (msg.width, msg.height) != (info.width, info.height)
            for msg in inputs) or depth.encoding != "16UC1" or info.k[0] <= 0 or info.k[4] <= 0
            or (any(info.d) and info.distortion_model not in ("plumb_bob", "rational_polynomial"))):
        return dict(out, reason="invalid_registered_rgbd")
    rows = detector.infer(bridge.imgmsg_to_cv2(rgb, "bgr8"))
    if len(rows) != 1:
        return dict(out, reason="no_hand" if len(rows) == 0 else "multiple_hands")
    result = palm_point(rows[0], bridge.imgmsg_to_cv2(depth, "passthrough"), info)
    if result is None:
        return dict(out, reason="invalid_palm_depth")
    pair = node.flange_at(timestamp)
    if pair is None:
        return dict(out, reason="missing_flange_at_exposure")
    uv, point = result
    flange, skew = pair
    camera = flange @ extrinsic
    if not 0 <= time.time() - timestamp <= MAX_AGE:
        return dict(out, reason="stale_inference")
    return dict(out, valid=True, uv=uv.tolist(), camera_m=point.tolist(), confidence=float(rows[0, -1]),
                base_m=transform_points(camera, point).tolist(), base_camera=camera.tolist(), skew_ms=1000*skew)


def main():
    cv2.setNumThreads(2)
    extrinsic = handeye()
    detector = MPPalmDet(str(HERE / "model/palm.onnx"), scoreThreshold=0.70)
    bridge = CvBridge()
    rclpy.init()
    node = Reader()
    thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    thread.start()
    seen = accepted = 0
    try:
        while rclpy.ok():
            inputs = node.take()
            if inputs is None:
                time.sleep(0.005)
                continue
            out = observe(inputs, node, bridge, detector, extrinsic)
            seen += 1
            accepted += int(out["valid"])
            write_state("observation.json", dict(out, processed=seen, accepted=accepted))
    finally:
        rclpy.try_shutdown()
        thread.join(2)
        node.destroy_node()


if __name__ == "__main__":
    main()
