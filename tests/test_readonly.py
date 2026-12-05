"""ros-readonly backend with stand-ins for the ROS readers (no rclpy, no network)."""

import json

import numpy as np
import pytest

from ddc import backend, calib, ros_backend
from ddc.agent import LLM, Agent
from ddc.interfaces import CameraIntrinsics, RGBDFrame
from ddc.perception import Detection
from ddc.skills import Skills

DOWN = np.diag([1.0, -1.0, -1.0, 1.0])  # flange pointing at the table


def flange(x, y, z):
    T = DOWN.copy()
    T[:3, 3] = x, y, z
    return T


class FakeState:
    def __init__(self):
        self.T = flange(0.2, 0.0, 0.5)
        self.closed = False

    def joint_angles(self):
        return np.zeros(6)

    def flange_pose(self):
        return self.T.copy()

    def close(self):
        self.closed = True


class FakeCamera:
    """100x100 view of a flat surface 0.3 m in front of the lens."""

    name = "wrist"

    def __init__(self, *a, **kw):
        self.intr = CameraIntrinsics(100, 100, 100.0, 100.0, 49.5, 49.5)

    def intrinsics(self):
        return self.intr

    def read(self):
        return RGBDFrame(np.zeros((100, 100, 3), np.uint8), np.full((100, 100), 0.3, np.float32), self.intr, 0.0)

    def close(self):
        pass


class CentreDetector:
    def detect(self, rgb, query):
        mask = np.zeros(rgb.shape[:2], bool)
        mask[45:55, 45:55] = True
        return [Detection("剪刀", (45, 45, 55, 55), 0.42, mask)]


@pytest.fixture
def rig(monkeypatch):
    state = FakeState()
    monkeypatch.setattr(ros_backend, "RosArmState", lambda: state)
    monkeypatch.setattr(ros_backend, "RosCamera", FakeCamera)
    monkeypatch.setattr(calib, "load", lambda *a: {"T_flange_wrist": np.eye(4)})
    r = backend.open_rig("ros-readonly")
    r.state = state
    yield r
    r.close()
    assert state.closed


def test_readonly_arm_refuses_motion(rig):
    arm = rig.arm
    assert arm.move_j(np.zeros(6)) is False
    assert arm.move_p(np.eye(4)) is False
    assert arm.set_gripper(0.05) is False
    np.testing.assert_array_equal(arm.flange_pose(), rig.state.T)
    arm.stop()
    assert arm.halted
    arm.resume()
    assert not arm.halted


def test_extrinsics_follow_the_flange(rig):
    skills = Skills(rig.arm, rig.cameras["overhead"], rig.T_base_overhead(), CentreDetector())
    np.testing.assert_allclose(skills.find("剪刀", park=False).located.position, [0.2, 0.0, 0.2], atol=0.005)
    rig.state.T = flange(0.3, 0.1, 0.45)  # the teammate moved the arm
    np.testing.assert_allclose(skills.find("剪刀", park=False).located.position, [0.3, 0.1, 0.15], atol=0.005)
    assert skills.last_view[1][0].label == "剪刀"


def test_readonly_agent_offers_only_looking(rig):
    sent = []

    def transport(url, headers, body, timeout):
        sent.append(json.loads(json.dumps(body)))
        return {"choices": [{"message": {"content": "只读模式下不能动。"}}]}

    skills = Skills(rig.arm, rig.cameras["overhead"], rig.T_base_overhead(), CentreDetector())
    agent = Agent(skills, LLM("http://llm.invalid/v1", "k", "m", transport=transport), readonly=True)
    agent.handle("把剪刀递给我")
    assert {t["function"]["name"] for t in sent[0]["tools"]} == {"look", "find", "recall"}
    assert "只读" in sent[0]["messages"][0]["content"]
    for name, args in [("pick", {"query": "剪刀"}), ("point", {"query": "剪刀"}), ("go_home", {})]:
        assert agent.run_tool(name, args) == {"ok": False, "error": "只读模式：机械臂不能动"}
    res = agent.run_tool("find", {"query": "剪刀"})
    assert res["ok"] and res["name"] == "剪刀" and res["score"] == 0.42
