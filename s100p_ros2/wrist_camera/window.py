"""Loopback-only eye-in-hand acquisition web server, using the existing ROS feedback topics."""
import argparse
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
from threading import Lock, Thread
import time
from urllib.parse import urlsplit

import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Image

from check_pair import describe
from ddc.calib import Sample, solve
from rgbd import stamp_ns


MIN_SAMPLES = 12
OPTICAL = "wrist_color_optical_frame"
MAX_SKEW_NS = 50_000_000
BOARD = {"squares": [12, 9], "square_mm": 15, "marker_mm": 11.25, "dictionary": "DICT_5X5_100"}


class NotReady(ValueError):
    """An operator-actionable acquisition or solve precondition."""


def transform(pose):
    matrix = np.eye(4)
    matrix[:3, 3] = pose["position_m"]
    matrix[:3, :3] = Rotation.from_quat(pose["quaternion_xyzw"]).as_matrix()
    return matrix


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


class Dataset:
    def __init__(self, root):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = Lock()
        self.samples = [json.loads(p.read_text()) for p in sorted(root.glob("sample-*/pose.json"))]
        self.result_path = root / "extrinsics.json"

    def state(self):
        with self.lock:
            result = json.loads(self.result_path.read_text()) if self.result_path.exists() else None
            latest = self.samples[-1] if self.samples else None
            return {"count": len(self.samples), "minimum": MIN_SAMPLES, "result": result,
                    "last": latest["recorded_at"] if latest else None}

    def record(self, frame, jpeg, target, flange):
        hand = transform(flange)
        with self.lock:
            for old in self.samples:
                if old["image_stamp_ns"] == str(frame):
                    raise NotReady("这帧已记录。")
                prior = np.array(old["T_base_flange"])
                shift = np.linalg.norm(hand[:3, 3] - prior[:3, 3])
                angle = Rotation.from_matrix(prior[:3, :3].T @ hand[:3, :3]).magnitude()
                if shift < 0.008 and angle < np.deg2rad(4):
                    raise NotReady("已记录过相近的法兰姿态。请换一个观察角度，停稳后再记录。")
            number = len(self.samples) + 1
            row = dict(index=number, recorded_at=datetime.now(timezone.utc).isoformat(),
                       board=BOARD, image_stamp_ns=str(frame), camera_to_board=target,
                       base_to_flange=flange, delta_ms=abs(frame - flange["stamp_ns"]) / 1e6,
                       T_base_flange=hand.tolist(), T_cam_board=transform(target).tolist())
            with tempfile.TemporaryDirectory(dir=self.root) as temp:
                staged = Path(temp) / "sample"
                staged.mkdir()
                (staged / "color.jpg").write_bytes(jpeg)
                write_json(staged / "pose.json", row)
                staged.rename(self.root / f"sample-{number:05d}")
            self.samples.append(row)
            return number

    def calculate(self):
        with self.lock:
            if len(self.samples) < MIN_SAMPLES:
                raise NotReady(f"还需记录 {MIN_SAMPLES - len(self.samples)} 组不同姿态。")
            rows = [Sample([], np.array(s["T_base_flange"]), np.array(s["T_cam_board"])) for s in self.samples]
            # A single rotation axis leaves hand-eye translation underconstrained.
            for matrices in ([s.T_base_flange for s in rows], [s.T_cam_board for s in rows]):
                rotations = Rotation.from_matrix(np.array(matrices)[:, :3, :3])
                vectors = (rotations[0].inv() * rotations).as_rotvec()
                spread = np.linalg.svd(vectors, compute_uv=False)
                if spread[1] < np.deg2rad(10):
                    raise NotReady("旋转方向变化不足，请补充绕另一根轴转动的姿态。")
            try:
                solved = solve(rows, eye_in_hand=True)
            except (cv2.error, ValueError, np.linalg.LinAlgError) as exc:
                raise NotReady("这些样本未能求解，请检查位姿配对并补充不同方向的样本。") from exc
            if not (np.isfinite(solved.T).all() and np.isfinite([solved.residual_mm, solved.residual_deg]).all()):
                raise NotReady("当前样本未得到有限解，请检查标定板固定情况和姿态分布。")
            rotation = solved.T[:3, :3]
            if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or np.linalg.det(rotation) < 0:
                raise NotReady("计算结果未得到有效旋转，请检查标定板和法兰姿态。")
            result = dict(source_frame=OPTICAL, target_frame="flange", T_flange_camera=solved.T.tolist(),
                          translation_unit="m", sample_count=len(rows), board=BOARD,
                          residual_mm=solved.residual_mm, residual_deg=solved.residual_deg,
                          computed_at=datetime.now(timezone.utc).isoformat())
            temp = self.root / ".extrinsics.tmp"
            write_json(temp, result)
            temp.replace(self.result_path)
            return result


@dataclass
class Frame:
    message: Image
    jpeg: bytes = None


class Feedback(Node):
    def __init__(self):
        super().__init__("wrist_web_viewer")
        self.lock = Lock()
        self.bridge = CvBridge()
        self.images, self.targets, self.flanges = OrderedDict(), OrderedDict(), OrderedDict()
        self.create_subscription(Image, "/wrist/color/image_raw", self.image, qos_profile_sensor_data)
        self.create_subscription(PoseStamped, "/wrist/charuco/pose",
                                 lambda m: self.pose(m, OPTICAL, self.targets), 10)
        self.create_subscription(PoseStamped, "/wrist_calib/flange_pose",
                                 lambda m: self.pose(m, "base_link", self.flanges), 10)

    def put(self, store, key, value):
        with self.lock:
            store[key] = value
            if len(store) > 90:
                store.popitem(last=False)

    def image(self, msg):
        if msg.header.frame_id == OPTICAL:
            self.put(self.images, stamp_ns(msg), Frame(msg))

    def pose(self, msg, expected, store):
        if msg.header.frame_id == expected:
            self.put(store, stamp_ns(msg), describe(msg))

    def pair(self, key):
        target = self.targets.get(key)
        if target is None or not self.flanges:
            return None
        near = min(self.flanges, key=lambda stamp: abs(stamp - key))
        if abs(near - key) <= MAX_SKEW_NS:
            return target, self.flanges[near]
        return None

    def select(self, requested=None):
        now = time.time_ns()
        with self.lock:
            if requested is None:
                recent = [key for key in reversed(self.images) if abs(now - key) <= 500_000_000]
                if not recent:
                    raise NotReady("正在等待相机画面")
                key = next((k for k in recent if self.pair(k)), recent[0])
            else:
                key = requested
                if key not in self.images or abs(now - key) > 1_500_000_000:
                    raise NotReady("这帧已过期，请在实时画面上重新记录。")
            item = self.images[key]
            pair = self.pair(key)
        if item.jpeg is None:
            img = self.bridge.imgmsg_to_cv2(item.message, "bgr8")
            ok, encoded = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
            if not ok:
                raise RuntimeError("JPEG 编码失败")
            item.jpeg = encoded.tobytes()
        return key, item.jpeg, pair


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def send_data(self, status, mime, data, headers=None):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        for key, value in (headers or {}).items():
            self.send_header(key, str(value))
        self.end_headers()
        self.wfile.write(data)

    def json(self, status, value):
        self.send_data(status, "application/json; charset=utf-8", json.dumps(value).encode())

    def dispatch(self, method):
        host = self.headers.get("Host", "")
        if urlsplit("//" + host).hostname not in {"localhost", "127.0.0.1", "::1"}:
            return self.json(403, {"message": "仅支持本机连接"})
        path = urlsplit(self.path).path
        if method == "GET":
            if path == "/":
                return self.send_data(200, "text/html; charset=utf-8", self.server.page)
            if path == "/api/state":
                return self.json(200, self.server.dataset.state())
            if path == "/api/frame":
                key, jpeg, pair = self.server.feedback.select()
                return self.send_data(200, "image/jpeg", jpeg, {"X-Stamp": key, "X-Paired": int(bool(pair))})
            if path == "/extrinsics.json":
                result = self.server.dataset.state()["result"]
                if result:
                    return self.send_data(200, "application/json", json.dumps(result, indent=2).encode(),
                                          {"Content-Disposition": 'attachment; filename="extrinsics.json"'})
        elif method == "POST":
            origin = self.headers.get("Origin")
            if self.headers.get("X-Wrist-Action") != "1" or (origin and origin != "http://" + host):
                return self.json(403, {"message": "请从标定网页操作"})
            if path == "/api/record":
                stamp = self.headers.get("X-Stamp", "")
                if not stamp.isdecimal() or len(stamp) > 20:
                    raise NotReady("尚未选中有效画面")
                key, jpeg, pair = self.server.feedback.select(int(stamp))
                if pair is None:
                    raise NotReady("这帧缺少配对的标定板或法兰位姿，请停稳并让标定板入镜。")
                index = self.server.dataset.record(key, jpeg, *pair)
                return self.json(201, {"message": f"已保存第 {index} 组照片与位姿。"})
            if path == "/api/solve":
                result = self.server.dataset.calculate()
                return self.json(200, {"message": "外参已保存。", "result": result})
        self.json(404, {"message": "路径不存在"})

    def handle_request(self, method):
        try:
            self.dispatch(method)
        except NotReady as error:
            self.json(409, {"message": str(error)})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as error:
            self.server.feedback.get_logger().error(repr(error))
            self.json(500, {"message": "操作失败，请查看板端服务日志。"})

    def do_GET(self):
        self.handle_request("GET")

    def do_POST(self):
        self.handle_request("POST")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data", type=Path, default=Path("/root/agx_arm_ws/wrist_camera/web_samples"))
    args = parser.parse_args()
    rclpy.init()
    node = Feedback()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.dataset = Dataset(args.data)
    server.feedback = node
    server.page = Path(__file__).with_name("window.html").read_bytes()
    server.timeout = 0.4
    worker = Thread(target=rclpy.spin, args=(node,), daemon=True)
    worker.start()
    try:
        while rclpy.ok():
            server.handle_request()
    finally:
        server.server_close()
        rclpy.try_shutdown()
        worker.join(timeout=2)
        node.destroy_node()


if __name__ == "__main__":
    main()
