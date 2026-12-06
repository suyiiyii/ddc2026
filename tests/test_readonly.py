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
# Camera 5 cm along flange x, turned 90 deg about z: a swapped product would land elsewhere.
T_FLANGE_WRIST = np.array([[0.0, -1, 0, 0.05], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])


def flange(x, y, z):
    T = DOWN.copy()
    T[:3, 3] = x, y, z
    return T


class FakeState:
    def __init__(self):
        self.T = flange(0.2, 0.0, 0.5)
        self.q = np.zeros(6)
        self.closed = False
        self.calls = []  # every motion or joint read the arm wrapper passes on

    def joint_angles(self):
        self.calls.append("joint_angles")
        return self.q

    def flange_pose(self):
        return self.T.copy()

    def status(self):
        return {"arm_status": "EMERGENCY_STOP", "motion_status": "REACH_TARGET_POS_FAILED", "gripper_width": None, "gripper_force": None}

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


class OffCentreDetector:
    """One object 20 px right of the optical centre: 0.06 m along camera x at 0.3 m depth."""

    def detect(self, rgb, query):
        mask = np.zeros(rgb.shape[:2], bool)
        mask[45:55, 65:75] = True
        return [Detection("剪刀", (65, 45, 75, 55), 0.42, mask)]


@pytest.fixture
def rig(monkeypatch):
    state = FakeState()
    monkeypatch.setattr(ros_backend, "RosArmState", lambda: state)
    monkeypatch.setattr(ros_backend, "RosCamera", FakeCamera)
    monkeypatch.setattr(calib, "load", lambda *a: {"T_flange_wrist": T_FLANGE_WRIST})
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
    assert arm.status()["arm_status"] == "EMERGENCY_STOP"  # the real arm's, passed through
    arm.stop()
    assert arm.halted
    arm.resume()
    assert not arm.halted


def test_extrinsics_follow_the_flange(rig):
    # By hand: p_cam (0.06, 0, 0.3) -> T_flange_wrist -> (0.05, 0.06, 0.3) in the flange frame;
    # DOWN flips y and z -> (0.05, -0.06, -0.3), plus the flange origin.
    skills = Skills(rig.arm, rig.cameras["wrist"], rig.T_base_wrist(), OffCentreDetector())
    np.testing.assert_allclose(skills.find("剪刀", park=False).located.position, [0.25, -0.06, 0.2], atol=0.005)
    rig.state.T = flange(0.3, 0.1, 0.45)  # the teammate moved the arm
    np.testing.assert_allclose(skills.find("剪刀", park=False).located.position, [0.35, 0.04, 0.15], atol=0.005)


def test_readonly_agent_offers_only_looking(rig):
    sent = []

    def transport(url, headers, body, timeout):
        sent.append(json.loads(json.dumps(body)))
        return {"choices": [{"message": {"content": "只读模式下不能动。"}}]}

    skills = Skills(rig.arm, rig.cameras["wrist"], rig.T_base_wrist(), OffCentreDetector())
    agent = Agent(skills, LLM("http://llm.invalid/v1", "k", "m", transport=transport), readonly=True)
    agent.handle("把剪刀递给我")
    assert {t["function"]["name"] for t in sent[0]["tools"]} == {"look", "recall", "get_state", "height_at", "grasp_options", "view", "history"}
    assert "只读" in sent[0]["messages"][0]["content"]
    for name, args in [("pick", {"target": "剪刀"}), ("point", {"target": "剪刀"}), ("inspect", {"target": "剪刀"}), ("place", {"where": "user"}), ("go_home", {})]:
        assert agent.run_tool(name, args) == {"ok": False, "error": "只读模式：机械臂不能动"}
    (res,) = agent.run_tool("look", {"query": "剪刀"})["objects"]
    assert res["id"] == "A" and res["name"] == "剪刀" and res["name_confidence"] == 0.42
    assert agent.run_tool("view", {"region": "A"})["ids_in_view"] == ["A"] and agent.run_tool("history", {"id": "A"})["ok"]
    st = agent.run_tool("get_state", {})
    assert st["ok"] and st["taken_over"] is None and not st["holding"]
    opts = agent.run_tool("grasp_options", {"target": "A"})  # the planner runs read-only too (fk without moving)
    assert opts["ok"] or opts.get("reason"), opts


def test_readonly_agent_never_tries_to_park(rig, monkeypatch):
    for name in ("move_j", "move_p", "set_gripper"):
        monkeypatch.setattr(rig.arm, name, lambda *a, _n=name, **kw: rig.state.calls.append(_n) or False)
    rig.state.q = np.full(6, 0.5)  # far from the park pose
    skills = Skills(rig.arm, rig.cameras["wrist"], rig.T_base_wrist(), OffCentreDetector())
    agent = Agent(skills, LLM("http://llm.invalid/v1", "k", "m"), readonly=True)
    assert agent.run_tool("look", {})["ok"] and agent.run_tool("look", {"query": "剪刀"})["ok"]
    assert rig.state.calls == []  # no motion, not even a joint read for the park check


def test_overhead_joins_the_ros_rig_only_once_calibrated(monkeypatch, tmp_path, caplog):
    """The 335 (/top) is added with T_base_overhead in calib/handeye.json; without it the rig keeps only the
    wrist camera and says why."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ros_backend, "RosArmState", FakeState)
    opened = []
    monkeypatch.setattr(ros_backend, "RosCamera", lambda name, prefix: opened.append((name, prefix)) or FakeCamera())
    calib.save(calib.DEFAULT_PATH, T_flange_wrist=T_FLANGE_WRIST)
    r = backend.open_rig("ros-readonly")
    assert sorted(r.cameras) == ["wrist"] and opened == [("wrist", "/wrist")] and "T_base_overhead" in caplog.text
    r.close()
    T = np.eye(4)
    T[:3, 3] = 0.24, -0.22, 0.46
    calib.save(calib.DEFAULT_PATH, T_base_overhead=T)
    opened.clear()
    r = backend.open_rig("ros-readonly")
    assert sorted(r.cameras) == ["overhead", "wrist"] and ("overhead", "/top") in opened
    np.testing.assert_array_equal(r.T_base_overhead(), T)
    r.close()
