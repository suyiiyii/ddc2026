"""RosArm (moves the real arm through agx_arm_ros) against fake ROS objects: no rclpy, nothing on the board."""

import sys
import threading
import time
import types
from types import SimpleNamespace as NS

import numpy as np
import pytest

from ddc import backend, robot
from ddc import ros_backend as rb


class Msg:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class Srv:
    Request = Msg


@pytest.fixture(autouse=True)
def fake_ros_modules(monkeypatch):
    for name, attrs in {"sensor_msgs": {}, "sensor_msgs.msg": {"JointState": Msg, "Image": object, "CameraInfo": object},
                        "std_srvs": {}, "std_srvs.srv": {"Empty": type("Empty", (Srv,), {}), "SetBool": type("SetBool", (Srv,), {})}}.items():
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)


class FakeState:
    """Arm state the fake driver updates: joints follow /control/move_j (``follow`` of each step), the
    gripper closes until it meets an object ``object_w`` wide."""

    def __init__(self, q=robot.READY_JOINTS):
        self.q = np.array(q, float)
        self.arm_status, self.ctrl_mode, self.enabled = "NORMAL", "1", True
        self.width, self.force, self.object_w = 0.08, None, None
        self.fresh, self.closed = True, False

    @property
    def joints_at(self):
        return time.monotonic() if self.fresh else -np.inf

    def joint_angles(self):
        return self.q.copy()

    def status(self):
        return {"arm_status": self.arm_status, "motion_status": "REACH_TARGET_POS_SUCCESSFULLY",
                "gripper_width": self.width, "gripper_force": self.force}

    def values(self):
        return {"ctrl_mode": self.ctrl_mode, "teach_status": "0"}

    def motors_enabled(self):
        return self.enabled

    def close(self):
        self.closed = True


class FakeRos:
    """Stands in for _SubscriberNode: records publishes and service calls, and plays the driver."""

    def __init__(self, state, follow=1.0):
        self.state, self.follow = state, follow
        self.sent, self.calls, self.publishers, self.subs = [], [], {}, {}
        self.streaming = False  # arm_controller publishing /control/joint_states
        self.on_publish = None
        self.service_ok, self.closed = True, False

    def subscribe(self, msg_type, topic, cb):
        self.subs[topic] = cb
        if topic == "/control/joint_states" and self.streaming:
            cb(Msg())

    def publisher(self, msg_type, topic):
        assert topic == "/control/move_j"
        return NS(publish=self._publish)

    def _publish(self, msg):
        self.sent.append(msg)
        if msg.name == list(rb.JOINT_NAMES):
            self.state.q += self.follow * (np.array(msg.position) - self.state.q)
        elif msg.name == ["gripper"]:
            w = msg.position[0]
            self.state.width = max(w, self.state.object_w) if self.state.object_w and w < self.state.width else w
            self.state.force = msg.effort[0]
        if self.on_publish:
            self.on_publish(len(self.sent))

    def call(self, srv_type, name, request, timeout=3.0):
        self.calls.append((name, getattr(request, "data", None)))
        if not self.service_ok:
            raise TimeoutError(name)
        if name == "/enable_agx_arm":
            self.state.enabled = request.data
        return NS(success=True, message="")

    def other_publishers(self, topic):
        return self.publishers.get(topic, [])

    def close(self):
        self.closed = True


def make(state=None, ros=None, owners=lambda: [], **kw):
    state = state or FakeState()
    ros = ros or FakeRos(state)
    arm = rb.RosArm(state, ros=ros, owners=owners, listen=0.0, box=kw.pop("box", rb.DEFAULT_BOX), **kw)
    arm.RATE = 1000.0  # same path, sent faster: keeps the tests quick
    return arm, state, ros


def tip(q):
    T = rb.fk(q)
    return T[:3, 3] + T[:3, 2] * robot.FINGERTIP_Z


def test_opens_the_control_gate_and_closes_it():
    state = FakeState()
    state.enabled = False
    arm, _, ros = make(state)
    assert ros.calls == [("/enable_agx_arm", True), ("/control_enable", True)]
    arm.close()
    assert ros.calls[-1] == ("/control_enable", False) and ros.closed and state.closed


def test_enabled_motors_are_left_alone():
    _, _, ros = make()
    assert ros.calls == [("/control_enable", True)]


def test_move_j_streams_a_slow_path_to_the_target():
    arm, state, ros = make(speed_scale=0.15)
    target = robot.READY_JOINTS + np.array([0.3, 0.1, -0.1, 0.0, 0.05, 0.2])
    assert arm.move_j(target) is True
    q = np.array([m.position for m in ros.sent])
    assert all(m.name == list(rb.JOINT_NAMES) for m in ros.sent)  # all six joints every time (missing ones become 0)
    np.testing.assert_allclose(q[-1], target)
    steps = np.abs(np.diff(np.vstack([robot.READY_JOINTS, q]), axis=0)).max(axis=1)
    assert steps.max() * arm.RATE <= 0.15 * rb.RosArm.JOINT_SPEED_MAX * 1.01  # fastest joint at the speed cap
    assert steps[0] < steps.max() / 10 and steps[-1] < steps.max() / 10  # starts and ends gently
    assert arm.status()["arm_status"] == "NORMAL"


@pytest.mark.parametrize("setup, reason", [
    (lambda s, r: setattr(s, "arm_status", "COLLISION_OCCURRED"), "COLLISION_OCCURRED"),
    (lambda s, r: setattr(s, "ctrl_mode", "2"), "TEACH_MODE"),
    (lambda s, r: setattr(s, "enabled", False), "NOT_ENABLED"),
    (lambda s, r: setattr(s, "fresh", False), "NO_FEEDBACK"),
    (lambda s, r: r.publishers.update({"/control/move_j": ["su_palm_follow"]}), "ARM_BUSY"),
])
def test_refuses_to_move_when_the_arm_is_not_ready(setup, reason):
    arm, state, ros = make()
    setup(state, ros)
    assert arm.move_j(robot.READY_JOINTS + 0.1) is False
    assert arm.set_gripper(0.02) is False
    assert ros.sent == [] and arm.status()["arm_status"] == reason


def test_refuses_targets_beyond_joint_limits():
    arm, _, ros = make()
    assert arm.move_j(np.array([0, -0.5, 0, 0, 0, 0])) is False
    assert arm.status()["arm_status"] == "TARGET_POS_EXCEEDS_LIMIT" and ros.sent == []


def test_safety_box_refuses_before_anything_is_sent():
    low = robot.READY_JOINTS + np.array([0.0, 0.25, 0.0, 0.0, 0.0, 0.0])  # reaches down and forward
    assert tip(low)[2] < tip(robot.READY_JOINTS)[2] - 0.02
    box = (np.array([0.05, -0.42, tip(robot.READY_JOINTS)[2] - 0.01]), np.array([0.5, 0.42, 0.4]))
    arm, _, ros = make(box=box)
    assert arm.move_j(low) is False
    assert arm.status()["arm_status"] == "OUTSIDE_SAFETY_BOX" and ros.sent == []
    assert arm.move_j(robot.READY_JOINTS + np.array([0.1, 0, 0, 0, 0, 0])) is True  # sideways stays inside


def test_box_config_file(tmp_path):
    p = tmp_path / "box.json"
    p.write_text('{"min": [0.1, -0.2, 0.0], "max": [0.4, 0.2, 0.3]}')
    lo, hi = rb.load_box(p)
    np.testing.assert_array_equal(lo, [0.1, -0.2, 0.0])
    assert rb.load_box(tmp_path / "missing.json") is rb.DEFAULT_BOX


def test_default_box_holds_the_usual_poses():
    arm, _, _ = make()
    for q in (np.zeros(6), robot.READY_JOINTS, np.radians([0, 50, -65, 80, 0, -90])):  # rest, ready, teammate's scan
        assert not arm._outside(q)


def test_arm_that_does_not_follow_is_a_tracking_error_and_holds():
    state = FakeState()
    arm, _, ros = make(state, FakeRos(state, follow=0.0))  # e.g. the control gate was closed behind our back
    assert arm.move_j(robot.READY_JOINTS + np.array([0.5, 0, 0, 0, 0, 0])) is False
    assert arm.status()["arm_status"] == "TRACKING_ERROR"
    np.testing.assert_allclose(ros.sent[-1].position, robot.READY_JOINTS)  # hold where it is


def test_stopping_short_times_out():
    arm, _, ros = make()
    ros.on_publish = lambda n: setattr(ros, "follow", 0.0) if n == 3 else None  # stops after three points, within the tracking limit
    t0 = time.monotonic()
    assert arm.move_j(robot.READY_JOINTS + np.array([0.03, 0, 0, 0, 0, 0]), timeout=0.2) is False
    assert arm.status()["arm_status"] == "TIMEOUT" and time.monotonic() - t0 < 2.0


def test_fault_while_moving_aborts():
    arm, state, ros = make()
    ros.on_publish = lambda n: setattr(state, "arm_status", "COLLISION_OCCURRED") if n == 20 else None
    assert arm.move_j(robot.READY_JOINTS + np.array([0.5, 0, 0, 0, 0, 0])) is False
    assert 20 <= len(ros.sent) <= 22


def test_stop_from_another_thread_halts_the_stream():
    arm, state, ros = make()
    arm.RATE = 200.0
    stopper = threading.Timer(0.1, arm.stop)
    stopper.start()
    assert arm.move_j(robot.READY_JOINTS + np.array([0.6, 0, 0, 0, 0, 0])) is False
    stopper.join()
    n = len(ros.sent)
    assert ("/emergency_stop", None) in ros.calls and arm.halted
    assert arm.status()["arm_status"] == "EMERGENCY_STOP"
    assert arm.move_j(robot.READY_JOINTS) is False and len(ros.sent) == n
    arm.resume()
    assert arm.move_j(robot.READY_JOINTS) is True


def test_stop_holds_itself_when_the_service_does_not_answer():
    arm, state, ros = make()
    ros.service_ok = False
    arm.stop()
    np.testing.assert_allclose(ros.sent[-1].position, state.q)


def test_move_l_seeds_only_from_the_current_joints():
    arm, state, ros = make()
    near = rb.fk(robot.READY_JOINTS + np.array([0.05, 0.05, -0.05, 0, 0, 0]))
    assert arm.move_l(near) is True
    far = rb.fk(robot.READY_JOINTS + np.array([1.2, 0.0, 0.0, 0.0, 0.0, 0.0]))  # joint 1 swings 1.2 rad
    n = len(ros.sent)
    assert arm.move_l(far) is False
    assert arm.status()["arm_status"] == "SEED_TOO_FAR" and len(ros.sent) == n


def test_move_p_goes_through_ik():
    arm, state, _ = make()
    target = robot.READY_JOINTS + np.array([0.2, 0.05, -0.05, 0, 0, 0])
    assert arm.move_p(rb.fk(target)) is True
    np.testing.assert_allclose(rb.fk(state.q)[:3, 3], rb.fk(target)[:3, 3], atol=1e-3)


def test_gripper_closes_onto_an_object_with_capped_force():
    arm, state, ros = make()
    state.object_w = 0.035
    assert arm.set_gripper(0.0, force=3.0) is True
    assert arm.gripper_width() == pytest.approx(0.035)
    assert all(m.name == ["gripper"] for m in ros.sent)  # the arm joints are not commanded
    assert ros.sent[0].position == [0.0] and ros.sent[0].effort == [1.5]  # force capped
    state.object_w = None
    arm.set_gripper(0.5, force=0.2)
    assert ros.sent[-1].position == [robot.GRIPPER_MAX_WIDTH] and ros.sent[-1].effort == [1.0]  # opening: >= 1 N
    assert arm.set_gripper(0.05, force=0.1) is True and ros.sent[-1].effort == [0.5]  # floor


def test_gripper_that_does_not_move_times_out():
    arm, state, ros = make()
    ros._publish = lambda msg: ros.sent.append(msg)  # driver ignores us
    arm._pub = NS(publish=ros._publish)
    assert arm.set_gripper(0.0, timeout=0.2) is False
    assert arm.status()["arm_status"] == "TIMEOUT"


@pytest.mark.parametrize("busy", ["owners", "graph", "controller"])
def test_someone_else_driving_the_arm_blocks_startup(busy):
    state = FakeState()
    ros = FakeRos(state)
    owners = lambda: ["ddc-su-follow is active"] if busy == "owners" else []
    if busy == "graph":
        ros.publishers["/control/move_js"] = ["ddc_grasp_anything_rrt"]
    ros.streaming = busy == "controller"
    with pytest.raises(rb.ArmBusy):
        rb.RosArm(state, ros=ros, owners=owners, listen=0.0)
    assert ros.calls == [] and ros.sent == [] and ros.closed


def test_process_owners():
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        return NS(returncode=0 if cmd[-1] in ("ddc-su-follow", "python.* .*rrt_grasp.py") else 3)

    assert rb.process_owners(run) == ["ddc-su-follow is active", "rrt_grasp.py is running"]
    assert rb.process_owners(lambda cmd, **kw: NS(returncode=1)) == []


def test_state_helpers():
    js = NS(name=[*rb.JOINT_NAMES, "gripper"], position=[0] * 6 + [0.0714], effort=[0] * 6 + [-0.006])
    assert rb.gripper_from_msg(js) == (0.0714, -0.006)
    assert rb.gripper_from_msg(NS(name=list(rb.JOINT_NAMES), position=[0] * 6, effort=[])) is None
    on = [NS(key="enabled", value="true")]
    motors = NS(status=[NS(name=n, values=on) for n in rb.JOINT_NAMES])
    assert rb.motors_enabled(motors)
    motors.status[3].values = [NS(key="enabled", value="false")]
    assert not rb.motors_enabled(motors)


def test_ros_backend_needs_confirmation(monkeypatch):
    with pytest.raises(ValueError, match="e-stop"):
        backend.open_rig("ros")
    built = {}
    monkeypatch.setattr(rb, "RosArmState", lambda: "state")
    monkeypatch.setattr(rb, "RosArm", lambda state, **kw: built.update(kw, state=state) or NS(close=lambda: None))
    monkeypatch.setattr(rb, "RosCamera", lambda *a: NS(close=lambda: None))
    monkeypatch.setattr(backend.calib, "load", lambda *a: {"T_flange_wrist": np.eye(4)})
    monkeypatch.setenv("DDC_ROS_SPEED_SCALE", "0.05")
    rig = backend.open_rig("ros", confirm_motion=True)
    assert rig.backend == "ros" and built == {"state": "state", "speed_scale": 0.05, "grip_force": (0.5, 1.5)}
