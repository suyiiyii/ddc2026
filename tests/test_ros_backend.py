"""Pure conversion helpers of ddc.ros_backend, with stand-in message objects (no rclpy needed)."""

from types import SimpleNamespace as NS

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ddc import ros_backend as rb


def test_depth_mm_to_metres_with_row_padding():
    raw = np.array([[0, 500, 1234], [3500, 65535, 1]], dtype="<u2")
    padded = np.zeros((2, 4), dtype="<u2")  # step has one spare pixel per row
    padded[:, :3] = raw
    msg = NS(encoding="16UC1", is_bigendian=0, height=2, width=3, step=8, data=padded.tobytes())
    d = rb.depth_image_to_metres(msg, 0.0, 3.0)
    assert d.dtype == np.float32
    np.testing.assert_allclose(d, [[0, 0.5, 1.234], [0, 0, 0.001]], atol=1e-6)  # >3 m and 0 -> invalid


def test_bgr8_becomes_rgb():
    msg = NS(encoding="bgr8", height=1, width=2, step=6, data=bytes([1, 2, 3, 4, 5, 6]))
    np.testing.assert_array_equal(rb.image_to_rgb(msg), [[[3, 2, 1], [6, 5, 4]]])


def test_closest_pair():
    colour, depth = [1.000, 1.033, 1.066], [0.990, 1.030, 1.200]
    assert rb.closest_pair(colour, depth, 0.05) == (2, 1)  # newest colour 1.066 pairs with 1.030
    assert rb.closest_pair(colour, depth, 0.02) == (1, 1)  # 1.066 has no depth within 20 ms
    assert rb.closest_pair(colour, depth, 0.05, newer_than=1.066) is None  # already returned
    assert rb.closest_pair(colour, [], 0.05) is None


def test_intrinsics_from_camera_info():
    d8 = [-1.18, 0.73, 4e-4, -1e-4, -0.15, -1.17, 0.71, -0.14]
    msg = NS(width=848, height=530, k=[409.0, 0, 421.5, 0, 408.7, 266.4, 0, 0, 1], d=d8)
    intr = rb.intrinsics_from_camera_info(msg)
    assert (intr.width, intr.height, intr.fx, intr.fy, intr.cx, intr.cy) == (848, 530, 409.0, 408.7, 421.5, 266.4)
    assert intr.dist == pytest.approx(tuple(d8))
    assert rb.intrinsics_from_camera_info(NS(**{**vars(msg), "d": [0.0] * 5})).dist == ()


def test_pose_and_joints():
    q = Rotation.from_euler("zyx", [0.3, -0.2, 0.1])
    x, y, z, w = q.as_quat()
    pose = NS(position=NS(x=0.1, y=-0.2, z=0.3), orientation=NS(x=x, y=y, z=z, w=w))
    T = rb.pose_to_matrix(pose)
    np.testing.assert_allclose(T[:3, :3], q.as_matrix(), atol=1e-12)
    np.testing.assert_allclose(T[:, 3], [0.1, -0.2, 0.3, 1.0])
    msg = NS(name=["joint2", "joint1", "joint3", "joint4", "joint5", "joint6"], position=[2, 1, 3, 4, 5, 6])
    np.testing.assert_array_equal(rb.joints_from_msg(msg), [1, 2, 3, 4, 5, 6])



def diag(**values):
    """/feedback/arm_status as on the S100P (2026-12-05): DiagnosticArray, codes as decimal strings."""
    kv = [NS(key=k, value=v) for k, v in {"ctrl_mode": "0", **values, "trajectory_num": "0", "err_status": "0"}.items()]
    return NS(status=[NS(name="arm", message="arm_status=...", hardware_id="can0:arm", values=kv)])


def test_status_from_diagnostics():
    assert rb.status_from_diagnostics(diag(arm_status="0", mode_feedback="1", motion_status="1")) == {
        "arm_status": "NORMAL", "motion_status": "REACH_TARGET_POS_FAILED"}
    assert rb.status_from_diagnostics(diag(arm_status="1", motion_status="0")) == {
        "arm_status": "EMERGENCY_STOP", "motion_status": "REACH_TARGET_POS_SUCCESSFULLY"}
    assert rb.status_from_diagnostics(diag(arm_status="2", motion_status="0"))["arm_status"] == "NO_SOLUTION"
    assert rb.status_from_diagnostics(diag(arm_status="99", motion_status="x")) == {"arm_status": "UNKNOWN", "motion_status": "UNKNOWN"}
    assert rb.status_from_diagnostics(NS(status=[])) == {"arm_status": "UNKNOWN", "motion_status": "UNKNOWN"}


class FakeSubscriberNode:
    """Stands in for _SubscriberNode: records live subscriptions instead of talking to DDS."""

    def __init__(self, name):
        self.live = []
        self.node = NS(destroy_subscription=self.live.remove)

    def subscribe(self, msg_type, topic, callback):
        sub = NS(topic=topic, callback=callback)
        self.live.append(sub)
        return sub


def test_camera_pause_drops_subscriptions_and_stale_frames(monkeypatch):
    import sys
    import types

    msg = types.ModuleType("sensor_msgs.msg")
    msg.Image, msg.CameraInfo = object, object
    monkeypatch.setitem(sys.modules, "sensor_msgs", types.ModuleType("sensor_msgs"))
    monkeypatch.setitem(sys.modules, "sensor_msgs.msg", msg)
    monkeypatch.setattr(rb, "_SubscriberNode", FakeSubscriberNode)
    cam = rb.RosCamera("wrist", "/wrist")
    topics = ["/wrist/color/image_raw", "/wrist/depth/image_raw", "/wrist/color/camera_info"]
    assert [s.topic for s in cam._ros.live] == topics
    cam._ros.live[0].callback("colour frame")
    cam._ros.live[2].callback("info")
    cam.pause()
    assert cam._ros.live == [] and not cam._colour and cam._info == "info"  # camera_info survives the pause
    cam.pause()  # idempotent
    cam.resume()
    cam.resume()
    assert [s.topic for s in cam._ros.live] == topics
