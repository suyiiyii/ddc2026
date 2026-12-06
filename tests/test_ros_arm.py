"""RosArm (moves the real arm through agx_arm_ros) against fake ROS objects: no rclpy, nothing on the board."""

import json
import sys
import threading
import time
import types
from types import SimpleNamespace as NS

import numpy as np
import pytest

from ddc import backend, kinematics, robot
from ddc import ros_backend as rb
from ddc.geometry import make_transform

CAMERA = np.array([-0.016, -0.067, 0.072])  # wrist camera origin in the flange frame (S100P handeye.json, 12-05)


class Msg:
    def __init__(self, **kw):
        self.header = NS(frame_id="")
        self.__dict__.update(kw)


class Srv:
    Request = Msg


@pytest.fixture(autouse=True)
def fake_ros_modules(monkeypatch):
    for name, attrs in {"sensor_msgs": {}, "sensor_msgs.msg": {"JointState": Msg, "Image": object, "CameraInfo": object},
                        "std_srvs": {}, "std_srvs.srv": {"Empty": type("Empty", (Srv,), {}), "SetBool": type("SetBool", (Srv,), {})},
                        "controller_manager_msgs": {}, "controller_manager_msgs.srv": {
                            "ListControllers": type("ListControllers", (Srv,), {}), "SwitchController": type("SwitchController", (Srv,), {})}}.items():
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)


class FakeState:
    """Arm state the fake driver updates: joints follow /control/move_j (``follow`` of each step), the
    gripper closes until it meets an object ``object_w`` wide."""

    def __init__(self, q=robot.READY_JOINTS):
        self.q = np.array(q, float)
        self.arm_status, self.ctrl_mode, self.teach_status, self.enabled = "NORMAL", "1", "0", True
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
        return {"ctrl_mode": self.ctrl_mode, "teach_status": self.teach_status}

    def motors_enabled(self):
        return self.enabled

    def close(self):
        self.closed = True


class FakeRos:
    """Stands in for _SubscriberNode: records publishes and service calls, and plays the driver (a joint
    command puts a teach-ended arm back under CAN control, as on the PiPER-X)."""

    def __init__(self, state, follow=1.0):
        self.state, self.follow = state, follow
        self.sent, self.calls, self.publishers, self.subs = [], [], {}, {}
        self.streaming = False  # arm_controller publishing /control/joint_states
        self.arm_controller = None  # None: no controller_manager; else whether arm_controller is active
        self.on_publish = None
        self.service_ok, self.closed = True, False
        self.times = []

    def subscribe(self, msg_type, topic, cb):
        self.subs[topic] = cb
        if topic == "/control/joint_states" and self.streaming:
            cb(Msg())

    def publisher(self, msg_type, topic):
        assert topic == "/control/move_j"
        return NS(publish=self._publish)

    def _publish(self, msg):
        self.sent.append(msg)
        self.times.append(time.monotonic())
        self.subs["/control/move_j"](msg)  # DDS delivers our own messages to our subscription too
        if msg.name == list(rb.JOINT_NAMES):
            self.state.q += self.follow * (np.array(msg.position) - self.state.q)
            if self.state.teach_status != "1":
                self.state.ctrl_mode = "1"
        elif msg.name == ["gripper"]:
            w = msg.position[0]
            self.state.width = max(w, self.state.object_w) if self.state.object_w and w < self.state.width else w
            self.state.force = msg.effort[0]
        if self.on_publish:
            self.on_publish(len(self.sent))

    def call(self, srv_type, name, request, timeout=3.0):
        if name.startswith("/controller_manager/"):
            if self.arm_controller is None:
                raise TimeoutError(f"service {name} not available")
            self.calls.append((name, getattr(request, "deactivate_controllers", None)))
            if name.endswith("/list_controllers"):
                return NS(controller=[NS(name="arm_controller", state="active" if self.arm_controller else "inactive")])
            self.arm_controller = self.streaming = False  # deactivated: stops publishing /control/joint_states
            return NS(ok=True)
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


OLD_BOX = (np.array([0.05, -0.42, rb.TABLE_Z - 0.003]), np.array([0.40, 0.42, 0.55]))  # the box these cases were set in (before T14)


def make(state=None, ros=None, owners=lambda: [], take_over=True, **kw):
    state = state or FakeState()
    ros = ros or FakeRos(state)
    kw = {"box": OLD_BOX, "zone": None, "camera": CAMERA, **kw}
    arm = rb.RosArm(state, ros=ros, owners=owners, listen=0.0, **kw)
    arm.RATE = 1000.0  # same path, sent faster: keeps the tests quick
    if take_over:
        arm.take_over()
        ros.sent.clear()
    return arm, state, ros


def down(x, y, tip_z):
    """Joints for a top-down gripper with the fingertips at (x, y, tip_z)."""
    return kinematics.solve_ik(rb.fk, make_transform(np.diag([1.0, -1.0, -1.0]), (x, y, tip_z + robot.FINGERTIP_Z)), robot.READY_JOINTS)


# -- construction and take-over ------------------------------------------------------------------

def test_construction_touches_no_service_and_nothing_moves_before_take_over():
    arm, state, ros = make(take_over=False)
    assert ros.calls == [] and ros.sent == []
    assert state.ctrl_mode == "1" and arm.status()["arm_status"] == "NOT_TAKEN_OVER"  # someone else's script left ctrl_mode 1
    assert arm.move_j(robot.READY_JOINTS + 0.05) is False and arm.set_gripper(0.02) is False
    assert arm.status()["arm_status"] == "NOT_TAKEN_OVER" and ros.sent == []
    arm.close()
    assert ros.calls == [] and ros.closed and state.closed  # never opened the gate, so does not close it


def test_take_over_enables_opens_the_gate_and_holds_the_measured_joints():
    state = FakeState()
    state.ctrl_mode, state.teach_status = "2", "2"  # teach mode just ended on the arm: stays 2 until a CAN command
    arm, _, ros = make(state, take_over=False)
    arm.take_over()
    assert ros.calls == [("/enable_agx_arm", True), ("/control_enable", True)]  # enable always (driver's own flag)
    assert len(ros.sent) == 5 and all(np.allclose(m.position, robot.READY_JOINTS) for m in ros.sent)
    assert state.ctrl_mode == "1"
    arm.close()
    assert ros.calls[-1] == ("/control_enable", False)


@pytest.mark.parametrize("setup, match", [
    (lambda s: setattr(s, "teach_status", "1"), "dragging"),
    (lambda s: setattr(s, "arm_status", "COLLISION_OCCURRED"), "COLLISION"),
    (lambda s: setattr(s, "fresh", False), "joint_states"),
])
def test_take_over_refuses_before_enabling(setup, match):
    arm, state, ros = make(take_over=False)
    setup(state)
    with pytest.raises(rb.ArmError, match=match):
        arm.take_over()
    assert ros.calls == [] and ros.sent == []


def test_take_over_fails_if_ctrl_mode_stays():
    state = FakeState()
    state.ctrl_mode = "2"
    ros = FakeRos(state)
    ros.on_publish = lambda n: setattr(state, "ctrl_mode", "2")  # the arm ignores the hold
    arm, _, _ = make(state, ros, take_over=False)
    with pytest.raises(rb.ArmError, match="ctrl_mode stays 2"):
        arm.take_over(timeout=0.1)
    assert arm.move_j(robot.READY_JOINTS) is False


def test_speed_scale_bounds():
    for bad in (0.0, -0.1, 0.31, float("nan")):
        with pytest.raises(ValueError):
            make(speed_scale=bad, take_over=False)
    make(speed_scale=0.3, take_over=False)


# -- move_j --------------------------------------------------------------------------------------

def test_move_j_streams_a_slow_path_to_the_target():
    arm, state, ros = make(speed_scale=0.15)
    target = robot.READY_JOINTS + np.array([0.3, 0.1, -0.1, 0.0, 0.05, 0.2])
    assert arm.move_j(target) is True
    q = np.array([m.position for m in ros.sent])
    assert all(m.name == list(rb.JOINT_NAMES) and m.header.frame_id == rb.MARK for m in ros.sent)  # all six joints every time
    np.testing.assert_allclose(q[-1], target)
    steps = np.abs(np.diff(np.vstack([robot.READY_JOINTS, q]), axis=0)).max(axis=1)
    assert steps.max() * arm.RATE <= 0.15 * rb.RosArm.JOINT_SPEED_MAX * 1.01  # fastest joint at the speed cap
    assert steps[0] < steps.max() / 10 and steps[-1] < steps.max() / 10  # starts and ends gently
    assert arm.status()["arm_status"] == "NORMAL"


def test_a_late_tick_slows_down_instead_of_catching_up():
    arm, state, ros = make()
    arm.RATE = 100.0
    ros.on_publish = lambda n: time.sleep(0.05) if n == 3 else None  # one 50 ms hiccup
    assert arm.move_j(robot.READY_JOINTS + np.array([0.02, 0, 0, 0, 0, 0])) is True
    assert np.min(np.diff(ros.times)) >= 0.95 / arm.RATE


@pytest.mark.parametrize("setup, reason", [
    (lambda s, r: setattr(s, "arm_status", "COLLISION_OCCURRED"), "COLLISION_OCCURRED"),
    (lambda s, r: setattr(s, "ctrl_mode", "2"), "NOT_CAN_CONTROL"),
    (lambda s, r: setattr(s, "ctrl_mode", "0"), "NOT_CAN_CONTROL"),
    (lambda s, r: setattr(s, "enabled", False), "NOT_ENABLED"),
    (lambda s, r: setattr(s, "fresh", False), "NO_FEEDBACK"),
    (lambda s, r: r.publishers.update({"/control/move_j": ["su_palm_follow"]}), "ARM_BUSY"),
    (lambda s, r: r.subs["/control/move_j"](Msg(name=["joint1"], position=[0.0])), "ARM_BUSY"),  # a foreign command
])
def test_refuses_to_move_when_the_arm_is_not_ready(setup, reason):
    arm, state, ros = make()
    setup(state, ros)
    assert arm.move_j(robot.READY_JOINTS + 0.1) is False
    assert arm.set_gripper(0.02) is False
    assert ros.sent == [] and arm.status()["arm_status"] == reason


def test_our_own_echoed_commands_are_not_foreign():
    arm, _, ros = make()
    assert arm.move_j(robot.READY_JOINTS + np.array([0.02, 0, 0, 0, 0, 0])) is True  # every send echoes back
    assert arm.move_j(robot.READY_JOINTS) is True


@pytest.mark.parametrize("bad", [np.array([0, -0.5, 0, 0, 0, 0]), np.full(6, np.nan), np.zeros(5)])
def test_refuses_invalid_targets(bad):
    arm, _, ros = make()
    assert arm.move_j(bad) is False
    assert arm.status()["arm_status"] == "TARGET_POS_EXCEEDS_LIMIT" and ros.sent == []


def test_arm_that_does_not_follow_is_a_tracking_error_and_holds():
    state = FakeState()
    arm, _, ros = make(state, FakeRos(state, follow=0.0))  # e.g. the control gate was closed behind our back
    assert arm.move_j(robot.READY_JOINTS + np.array([0.5, 0, 0, 0, 0, 0])) is False
    assert arm.status()["arm_status"] == "TRACKING_ERROR"
    np.testing.assert_allclose(ros.sent[-1].position, robot.READY_JOINTS)  # hold where it is
    q = np.array([m.position for m in ros.sent[:-1]])
    assert np.abs(q - robot.READY_JOINTS).max() <= arm.track_limit + 0.01  # gave up within the 0.12 rad limit


def test_stopping_short_times_out():
    arm, _, ros = make()
    ros.on_publish = lambda n: setattr(ros, "follow", 0.0) if n == 3 else None  # stops after three points, within the tracking limit
    t0 = time.monotonic()
    assert arm.move_j(robot.READY_JOINTS + np.array([0.03, 0, 0, 0, 0, 0]), timeout=0.2) is False
    assert arm.status()["arm_status"] == "TIMEOUT" and time.monotonic() - t0 < 2.0


@pytest.mark.parametrize("event", [
    lambda s, r: setattr(s, "arm_status", "COLLISION_OCCURRED"),
    lambda s, r: setattr(s, "teach_status", "1") or setattr(s, "ctrl_mode", "2"),  # someone pressed teach
    lambda s, r: r.subs["/control/joint_states"](Msg()),  # arm_controller started streaming
])
def test_events_while_moving_abort(event):
    arm, state, ros = make()
    ros.on_publish = lambda n: event(state, ros) if n == 20 else None
    assert arm.move_j(robot.READY_JOINTS + np.array([0.5, 0, 0, 0, 0, 0])) is False
    assert 20 <= len(ros.sent) <= 22


def test_stop_from_another_thread_halts_the_stream_and_needs_a_new_take_over():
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
    arm.resume()  # = take_over
    assert ros.calls[-2:] == [("/enable_agx_arm", True), ("/control_enable", True)]
    assert arm.move_j(robot.READY_JOINTS) is True


def test_stop_holds_itself_when_the_service_does_not_answer():
    arm, state, ros = make()
    ros.service_ok = False
    arm.stop()
    np.testing.assert_allclose(ros.sent[-1].position, state.q)


# -- safety region ---------------------------------------------------------------------------------

def test_box_refuses_before_anything_is_sent():
    arm, state, ros = make()
    state.q = down(0.25, 0.0, 0.06)
    assert arm.move_j(down(0.25, 0.0, 0.03)) is True
    assert arm.move_j(down(0.25, 0.0, 0.005)) is True  # fingertips 1.3 cm above the table: a low object's grip
    assert arm.move_j(down(0.25, 0.0, rb.TABLE_Z - 0.005)) is False  # 5 mm into the table
    assert arm.status()["arm_status"] == "OUTSIDE_SAFETY_BOX" and "fingertip" in arm.detail
    n = len(ros.sent)
    assert arm.move_j(down(0.37, 0.0, 0.05)) is False  # its far fingertip, 5 cm past the flange, crosses x 0.40
    assert "fingertip +x" in arm.detail and len(ros.sent) == n


@pytest.mark.parametrize("table", [-0.002, 0.002])
def test_fingertip_floor_follows_the_measured_table(table):
    """Measured table (robot.TABLE_PLANE): fingertips may skim it and touch it lightly, never more than 5 mm under it
    (robot.DIG_M), wherever the box floor is; not measured: the box floor, as before."""
    arm, state, _ = make(box=rb.DEFAULT_BOX)
    w = robot.GRIPPER_MAX_WIDTH
    assert "fingertip" in arm._why_outside(down(0.30, 0.0, -0.006), w)  # not measured: the box floor (-0.005)
    robot.TABLE_PLANE = np.array([0.0, 0.0, table])
    assert arm._why_outside(down(0.30, 0.0, table + robot.TIP_CLEAR_M), w) is None  # the planner's floor
    assert arm._why_outside(down(0.30, 0.0, table - 0.004), w) is None  # a light touch
    assert "fingertip" in arm._why_outside(down(0.30, 0.0, table - 0.006), w)  # digging in
    state.q = down(0.30, 0.0, 0.03)
    assert arm.move_j(down(0.30, 0.0, table - 0.006)) is False and arm.status()["arm_status"] == "OUTSIDE_SAFETY_BOX"


def test_fingertips_follow_the_opening():
    arm, state, _ = make()
    q = down(0.345, 0.0, 0.05)  # far fingertip at 0.345 + opening / 2 + 1 cm
    state.width = 0.02
    assert arm._why_outside(q, arm._opening()) is None
    assert arm._why_outside(q, arm._opening(0.098)) is not None  # opening wide there would cross x 0.40
    state.q = q
    assert arm.set_gripper(0.098) is False and arm.status()["arm_status"] == "OUTSIDE_SAFETY_BOX"


def test_radius_and_camera_are_checked(monkeypatch):
    monkeypatch.setattr(rb, "MAX_RADIUS", 0.50)  # the radius before T14 (now 0.58): the case was set at it
    arm, _, _ = make(box=(np.array([-1.0, -1.0, -1.0]), np.array([1.0, 1.0, 1.0])))
    q = down(0.45, 0.0, 0.06)
    assert arm._why_outside(q, 0.0) is None and "from the base axis" in arm._why_outside(q, 0.098)  # far fingertip at 0.509 m
    q = down(0.25, 0.0, 0.05)
    cam = (rb.fk(q) @ np.append(CAMERA, 1.0))[:3]
    assert cam[1] > 0.05  # the camera sits off to the side: only it leaves a box that ends just short of it
    arm.box = (np.array([-1.0, -1.0, -1.0]), np.array([1.0, cam[1] - 0.001, 1.0]))
    assert arm._why_outside(q, 0.0).startswith("camera")


def test_owner_zone_limits_flange_and_camera(tmp_path):
    sectors = [None] * 36
    sectors[18] = sectors[19] = {"az0": 0.0, "n": 10, "rmax": None, "zmin": 0.15, "zmax": 0.5}  # 0..20 deg only
    p = tmp_path / "zone.json"
    p.write_text(json.dumps({"sector_deg": 10.0, "r_min": 0.15, "sectors": sectors}))
    zone = rb.Zone.load(p)
    assert zone.why_not([0.3, 0.01, 0.2]) is None
    assert "never dragged" in zone.why_not([0.3, -0.01, 0.2])
    assert "z 0.1" in zone.why_not([0.3, 0.01, 0.1])
    assert "r 0.100" in zone.why_not([0.1, 0.001, 0.2])
    assert rb.Zone.load(tmp_path / "missing.json") is None
    assert zone.excess([0.3, 0.01, 0.2]) == 0 and 0 < zone.excess([0.3, -0.01, 0.2]) < zone.excess([0.3, -0.05, 0.2])
    assert zone.excess([0.3, 0.01, 0.1]) == pytest.approx(0.05)
    arm, state, ros = make(zone=p)
    assert arm.zone is not None
    assert arm.move_j(robot.READY_JOINTS + np.array([0.05, 0, 0, 0, 0, 0])) is True  # flange and camera (19 deg) stay in
    ros.sent.clear()
    assert arm.move_j(robot.READY_JOINTS + np.array([-0.05, 0, 0, 0, 0, 0])) is False  # flange right of 0 deg: never dragged
    assert "owner's zone" in arm.detail and ros.sent == []


def test_box_config_file(tmp_path):
    p = tmp_path / "box.json"
    p.write_text('{"min": [0.1, -0.2, 0.0], "max": [0.4, 0.2, 0.3]}')
    lo, hi = rb.load_box(p)
    np.testing.assert_array_equal(lo, [0.1, -0.2, 0.0])
    assert rb.load_box(tmp_path / "missing.json") is rb.DEFAULT_BOX


def test_default_region_holds_the_usual_poses():
    arm, _, _ = make()
    now = np.array([0.103, 0.067, -0.055, -0.037, 0.092, -0.094])  # rest, read on the S100P 12-06
    for q in (now, np.zeros(6), robot.READY_JOINTS, np.radians([0, 50, -65, 80, 0, -90])):  # rest, ready, teammate's scan
        assert arm._why_outside(q, robot.GRIPPER_MAX_WIDTH) is None
    for s in np.linspace(0, 1, 21):  # and the way from rest to ready
        assert arm._why_outside(now + s * (robot.READY_JOINTS - now), 0.08) is None


@pytest.mark.parametrize("top_z", [rb.TABLE_Z + 0.018, 0.018])  # 1.8 cm tall on the real table; on z = 0
def test_picking_a_low_object_stays_inside_the_default_box(top_z):
    from ddc.skills import FINGERTIP_BELOW_TCP, grasp_heights

    grip, hover = (z - FINGERTIP_BELOW_TCP for z in grasp_heights(top_z))  # fingertip heights
    assert grip < rb.TABLE_Z + 0.02  # what the old box floor refused
    arm, state, ros = make(state=FakeState(q=down(0.30, 0.05, hover)))  # normal reach, fingers open 8 cm
    assert arm.move_l(rb.fk(down(0.30, 0.05, grip))) is True, arm.detail
    assert arm.set_gripper(0.0) is True, arm.detail
    assert arm.move_l(rb.fk(down(0.30, 0.05, hover))) is True, arm.detail
    assert arm.move_j(robot.READY_JOINTS) is True, arm.detail


# -- IK moves --------------------------------------------------------------------------------------

def test_move_l_seeds_only_from_the_previous_joints():
    arm, state, ros = make()
    near = rb.fk(robot.READY_JOINTS + np.array([0.05, 0.05, -0.05, 0, 0, 0]))
    assert arm.move_l(near) is True
    arm.SEED_LIMIT = 0.01  # a segment whose IK solution jumps: refused before anything moves
    n = len(ros.sent)
    assert arm.move_l(rb.fk(robot.READY_JOINTS)) is False
    assert arm.status()["arm_status"] == "SEED_TOO_FAR" and "segment 1/" in arm.detail and len(ros.sent) == n


def test_move_l_splits_a_long_line_and_checks_every_segment():
    arm, state, ros = make()
    calls, move_j, why = [], arm.move_j, arm._why_outside
    arm.move_j = lambda q, timeout=10.0: calls.append("move_j") or move_j(q, timeout)
    arm._why_outside = lambda q, w: calls.append("check") or why(q, w)
    T = rb.fk(state.q)
    T[0, 3] += 0.10  # 10 cm in one IK step was SEED_TOO_FAR on the S100P (12-06)
    assert arm.move_l(T) is True
    np.testing.assert_allclose(rb.fk(state.q)[:3, 3], T[:3, 3], atol=1e-3)
    segments = "".join("|" if c == "move_j" else "c" for c in calls).split("|")[1:]
    assert len(segments) == 4 and all(segments)  # 3 cm steps, each streamed path checked against the region


def test_move_l_stops_at_the_segment_that_leaves_the_region():
    lo, hi = OLD_BOX
    start = rb.fk(robot.READY_JOINTS)
    arm, state, ros = make(box=(lo, np.array([start[0, 3] + 0.11, hi[1], hi[2]])))  # open fingertips 5 cm ahead of the flange: ~6 cm to go
    T = start.copy()
    T[0, 3] += 0.10
    assert arm.move_l(T) is False
    assert arm.status()["arm_status"] == "OUTSIDE_SAFETY_BOX" and arm.detail.startswith("segment ")
    k = int(arm.detail.split()[1].split("/")[0])
    assert 1 < k <= 4  # the first segments went
    np.testing.assert_allclose(rb.fk(state.q)[:3, 3], start[:3, 3] + [(k - 1) * 0.025, 0, 0], atol=1e-3)  # stopped where it got to


def test_move_p_goes_through_ik_but_not_far():
    arm, state, ros = make()
    target = robot.READY_JOINTS + np.array([0.2, 0.05, -0.05, 0, 0, 0])
    assert arm.move_p(rb.fk(target)) is True
    np.testing.assert_allclose(rb.fk(state.q)[:3, 3], rb.fk(target)[:3, 3], atol=1e-3)
    n = len(ros.sent)
    assert arm.move_p(rb.fk(robot.READY_JOINTS + np.array([-1.7, 0, 0, 0, 0, 0]))) is False  # joint 1 would swing 1.7 rad
    assert arm.status()["arm_status"] == "IK_TOO_FAR" and len(ros.sent) == n


# -- recovery: back into the region ----------------------------------------------------------------

OUT = np.array([0.03, 1.53, -0.70, -0.39, 0.07, -1.55])  # reaching forward, fingertips at x 0.497 (S100P 12-06)


def test_recover_goes_back_inside_only_ever_getting_closer():
    arm, state, ros = make(state=FakeState(q=OUT))
    assert arm._why_outside(OUT, 0.08)
    assert arm.move_j(robot.READY_JOINTS) is False and ros.sent == []  # a normal move from outside: still refused
    assert arm.status()["arm_status"] == "OUTSIDE_SAFETY_BOX"
    assert arm.recover(robot.READY_JOINTS) is True
    assert arm._why_outside(state.q, 0.08) is None  # stopped at the first point inside: go_pose takes it from there
    assert np.linalg.norm(state.q - robot.READY_JOINTS) > 0.5
    v = [arm._violation(q, 0.08) for q in [OUT] + [m.position for m in ros.sent if m.name == list(rb.JOINT_NAMES)]]
    assert all(np.all(b <= a + 1e-9) and (b.sum() < a.sum() or not b.any()) for a, b in zip(v, v[1:]))  # per point and term
    assert not v[-1].any()
    assert arm.recover(robot.READY_JOINTS) is False and "only for an arm outside" in arm.detail  # inside: move_j's job


def test_recover_refuses_when_one_point_gets_further_out_though_the_total_falls():
    arm, state, ros = make(state=FakeState(q=OUT))
    real = arm._violation
    arm._violation = lambda q, w: np.append(real(q, w), 0.001 + 0.01 * np.linalg.norm(np.asarray(q) - OUT))  # one term grows
    assert arm.recover(robot.READY_JOINTS) is False
    assert "further out" in arm.detail and ros.sent == []


def test_recover_refuses_a_path_that_never_gets_inside_or_goes_under_the_table():
    arm, state, ros = make(state=FakeState(q=OUT))
    assert arm.recover(OUT + np.array([0, 0.1, 0, 0, 0, 0])) is False  # further out still
    assert arm.status()["arm_status"] == "OUTSIDE_SAFETY_BOX" and "recovering" in arm.detail and ros.sent == []
    low = robot.READY_JOINTS + np.array([0, 0.55, 0, 0, 0, 0])  # fingertips 2.8 cm under the table top
    arm, state, ros = make(state=FakeState(q=low))
    assert arm.recover(robot.READY_JOINTS) is False and "below the table" in arm.detail and ros.sent == []


def test_refusal_is_logged_with_its_detail(caplog):
    arm, state, ros = make()
    with caplog.at_level("WARNING", logger="ddc.ros_backend"):
        assert arm.move_j(robot.READY_JOINTS + np.array([0, 0, 0, 0, 0, 9.0])) is False
    assert "refused TARGET_POS_EXCEEDS_LIMIT: joints" in caplog.text


def test_recover_still_needs_the_take_over():
    arm, state, ros = make(state=FakeState(q=OUT), take_over=False)
    assert arm.recover(robot.READY_JOINTS) is False and arm.status()["arm_status"] == "NOT_TAKEN_OVER" and ros.sent == []


def test_status_says_why_the_next_command_would_be_refused():
    arm, state, ros = make()
    assert arm.status()["arm_status"] == "NORMAL"
    state.ctrl_mode, state.teach_status = "2", "1"  # someone grabbed it for teaching
    assert arm.status()["arm_status"] == "NOT_CAN_CONTROL"
    state.ctrl_mode, state.teach_status, state.enabled = "1", "0", False
    assert arm.status()["arm_status"] == "NOT_ENABLED"
    arm.take_over()
    assert arm.status()["arm_status"] == "NORMAL"


# -- gripper ---------------------------------------------------------------------------------------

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


@pytest.mark.parametrize("width, force", [(float("nan"), 1.0), (0.05, float("inf"))])
def test_gripper_rejects_non_finite(width, force):
    arm, _, ros = make()
    assert arm.set_gripper(width, force) is False and ros.sent == []


def test_gripper_that_does_not_move_times_out():
    arm, state, ros = make()
    arm._pub = NS(publish=ros.sent.append)  # the driver ignores us
    assert arm.set_gripper(0.0, timeout=0.2) is False
    assert arm.status()["arm_status"] == "TIMEOUT"


# -- someone else on the arm -------------------------------------------------------------------------

@pytest.mark.parametrize("busy", ["owners", "graph", "controller"])
def test_someone_else_driving_the_arm_blocks_startup(busy):
    state = FakeState()
    ros = FakeRos(state)
    owners = lambda: ["ddc-su-follow is active"] if busy == "owners" else []
    if busy == "graph":
        ros.publishers["/control/move_js"] = ["ddc_grasp_anything_rrt"]
    ros.streaming = busy == "controller"
    with pytest.raises(rb.ArmBusy):
        rb.RosArm(state, ros=ros, owners=owners, listen=0.0, zone=None, camera=CAMERA)
    assert ros.calls == [] and ros.sent == [] and ros.closed


def test_process_owners():
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        return NS(returncode=0 if cmd[-1] in ("ddc-su-follow", r"[ /]rrt_grasp\.py( |$)", r"[ /]palm\.sh( |$)") else 3)

    assert rb.process_owners(run) == ["ddc-su-follow is active", "rrt_grasp.py is running", "palm.sh is running"]
    assert [c[-1] for c in calls if c[0] == "pgrep"] == [r"[ /]rrt_grasp\.py( |$)", r"[ /]follow\.py( |$)", r"[ /]palm\.sh( |$)"]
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


def test_ros_backend_needs_confirmation_and_a_sane_speed(monkeypatch):
    with pytest.raises(ValueError, match="e-stop"):
        backend.open_rig("ros")
    built = {}
    monkeypatch.setattr(rb, "RosArmState", lambda: "state")
    monkeypatch.setattr(rb, "RosArm", type("A", (), {"MAX_SPEED_SCALE": 0.3, "__init__": lambda self, state, **kw: built.update(kw, state=state),
                                                       "close": lambda self: None}))
    monkeypatch.setattr(rb, "RosCamera", lambda *a: NS(close=lambda: None))
    monkeypatch.setattr(backend.calib, "load", lambda *a: {"T_flange_wrist": np.eye(4)})
    monkeypatch.setenv("DDC_ROS_SPEED_SCALE", "0.5")
    with pytest.raises(ValueError, match="DDC_ROS_SPEED_SCALE"):
        backend.open_rig("ros", confirm_motion=True)
    assert built == {}
    monkeypatch.setenv("DDC_ROS_SPEED_SCALE", "0.05")
    rig = backend.open_rig("ros", confirm_motion=True)
    assert rig.backend == "ros" and built["speed_scale"] == 0.05 and built["grip_force"] == (0.5, 1.5)
    assert built["zone"] == "calib/zone.json" and list(built["camera"]) == [0, 0, 0]


def test_fingertip_floor_uses_the_extended_tip(monkeypatch):
    """A finger sleeve (DDC_FINGER_EXT_M) lengthens robot.FINGERTIP_Z: the box floor is checked at the new tips."""
    arm, state, ros = make()
    q = down(0.25, 0.0, 0.03)  # stock fingertips 3 cm over the table
    assert arm._why_outside(q, arm._opening()) is None
    monkeypatch.setattr(robot, "FINGERTIP_Z", robot.FINGERTIP_Z + 0.05)  # same joints, tips 5 cm longer: 2 cm into the table
    assert "fingertip" in arm._why_outside(q, arm._opening())


def test_resume_reason_in_chinese_for_teach_mode_and_generic_failure():
    from ddc.skills import Skills
    state = FakeState()
    state.ctrl_mode = "2"
    ros = FakeRos(state)
    ros.on_publish = lambda n: setattr(state, "ctrl_mode", "2")  # the arm ignores the hold: still in teach mode
    arm, _, _ = make(state, ros, take_over=False)
    m = Skills.__new__(Skills)
    m.arm = arm
    arm.take_over = lambda timeout=0.1, f=arm.take_over: f(timeout)
    assert m.resume() is False
    assert "示教模式（ctrl_mode=2）" in m.resume_reason
    state.ctrl_mode, state.arm_status = "1", "COLLISION_OCCURRED"
    assert m.resume() is False and "arm_status=COLLISION" in m.resume_reason
    state.arm_status, state.fresh = "NORMAL", True
    arm._service = lambda *a, **k: (_ for _ in ()).throw(rb.ArmError("x"))
    assert m.resume() is False and "x" in m.resume_reason
