"""The 335 placed by printed ArUco markers (ddc.markers): markers rendered on a synthetic bench at known poses, the
pose solved back; measuring them with the wrist camera (calibrate markers); the fallbacks. The tapes path on the real
335 frames is tests/test_tapes.py, unchanged."""

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from ddc import markers as mk
from ddc import tapes as tp
from ddc.geometry import make_transform, transform_points
from ddc.interfaces import CameraIntrinsics, RGBDFrame

K = CameraIntrinsics(1280, 720, 691.8, 691.9, 637.5, 359.2)  # the real 335's colour camera_info
SIDE = 0.04  # black square (m)
PLACES = {0: (0.0, 0.125, 0.01, 0.2), 1: (0.0, -0.125, 0.01, -0.1), 2: (0.22, 0.06, 0.0005, 0.3),  # x, y, z, yaw
          3: (0.30, -0.30, 0.0005, 0.0), 5: (0.40, 0.10, 0.0005, 1.2)}


def corners(x, y, z, yaw, side=SIDE):
    return transform_points(make_transform(cv2.Rodrigues(np.array([0.0, 0.0, yaw]))[0], (x, y, z)), mk.square(side))


TRUTH = {i: corners(*p) for i, p in PLACES.items()}
ROWS = np.array([np.r_[i, c.ravel()] for i, c in TRUTH.items()])


def look_at(eye, target, up=(-1.0, 0.0, 0.0)):
    z = np.subtract(target, eye)
    z = z / np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    return make_transform(np.stack([x, np.cross(z, x), z], axis=1), eye)


POSES = {
    "bench": look_at((0.45, 0.02, 0.42), (0.20, 0.0, 0.0)),
    "turned": look_at((0.40, -0.10, 0.45), (0.18, 0.05, 0.0), up=(-1.0, 0.3, 0.0)),
    "steep": look_at((0.30, 0.05, 0.55), (0.25, 0.0, 0.0)),
}


def render(T_base_cam, places=PLACES, k=K, seed=0) -> RGBDFrame:
    """A grey table (z = 0) with each marker printed as the thermal prints are (black square 6/8 of the print, a white
    cell around), warped in at its pose; depth of the table and of each print; a little blur and noise."""
    rng = np.random.default_rng(seed)
    Kc = mk._K(k)
    inv = np.linalg.inv(T_base_cam)
    v, u = np.mgrid[0 : k.height, 0 : k.width]
    rays = np.stack([(u - k.cx) / k.fx, (v - k.cy) / k.fy, np.ones(u.shape)], -1) @ T_base_cam[:3, :3].T
    o = T_base_cam[:3, 3]
    plane = lambda z: (z - o[2]) / rays[..., 2]  # z-depth to the plane at height z
    rgb = np.full((k.height, k.width, 3), 110, np.uint8)
    depth = plane(0.0)
    for i, (x, y, z, yaw) in places.items():
        img = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), i, 288)
        img = cv2.copyMakeBorder(img, 48, 48, 48, 48, cv2.BORDER_CONSTANT, value=255)  # 384 px, as mk_aruco.py
        outer = transform_points(inv, corners(x, y, z, yaw, SIDE * 8 / 6))
        if (outer[:, 2] <= 0).any():
            continue
        px = (outer @ Kc.T)[:, :2] / outer[:, 2:]
        H = cv2.getPerspectiveTransform(np.float32([[0, 0], [383, 0], [383, 383], [0, 383]]), px.astype(np.float32))
        warp = cv2.warpPerspective(img, H, (k.width, k.height), flags=cv2.INTER_AREA)
        mask = cv2.warpPerspective(np.full_like(img, 255), H, (k.width, k.height)) > 127
        rgb[mask] = warp[mask, None]
        depth = np.where(mask, plane(z), depth)
    rgb = cv2.GaussianBlur(rgb, (3, 3), 0.6)
    rgb = np.clip(rgb + rng.normal(0, 3, rgb.shape), 0, 255).astype(np.uint8)
    return RGBDFrame(rgb, depth.astype(np.float32), k, 0.0)


@pytest.mark.parametrize("name", sorted(POSES))
def test_markers_recover_the_pose(name):
    T, q = mk.estimate(render(POSES[name]), TRUTH)
    assert q["ok"] and len(q["anchors"]) >= 2 and 3 not in q["anchors"], q  # the cabinet's 3 is no anchor
    mm, deg = tp.pose_delta(T, POSES[name])
    assert mm < 3.0 and deg < 0.3, (mm, deg, q)


def test_one_marker_gives_no_pose_and_registration_holds():
    reg = mk.MarkerRegistration(ROWS)
    assert reg.update(render(POSES["bench"]))
    held = reg.T.copy()
    only = {1: PLACES[1], 3: PLACES[3]}  # the arm over 0, 2 and 5
    T, q = mk.estimate(render(POSES["bench"], only), TRUTH)
    assert T is None and q["why"] == "定位码不到两个", q
    assert not reg.update(render(POSES["bench"], only)) and np.array_equal(reg.T, held) and reg.quality["held"]


def test_a_moved_marker_is_dropped():
    moved = {**PLACES, 2: (0.25, 0.06, 0.0005, 0.3)}  # the table one knocked 3 cm
    T, q = mk.estimate(render(POSES["bench"], moved), TRUTH)
    assert q["ok"] and q["dropped"] == [2], q
    assert tp.pose_delta(T, POSES["bench"])[0] < 3.0


def test_falls_back_to_the_tapes(monkeypatch):
    tapes = np.array([[0.0, 0.125, 0.01], [0.0, -0.125, 0.01]])
    monkeypatch.setattr(mk, "tapes_estimate", lambda frame, t, prior=None: (POSES["bench"], {"ok": True}))
    reg = mk.MarkerRegistration(ROWS, tapes)
    assert reg.update(render(POSES["bench"], {}))  # no marker in view
    assert reg.quality["via"] == "tapes" and np.allclose(reg.T, POSES["bench"])
    assert isinstance(mk.registration({"overhead_markers": ROWS, "overhead_tapes": tapes}), mk.MarkerRegistration)
    assert type(mk.registration({"overhead_tapes": tapes})) is tp.TapeRegistration
    assert mk.registration({"T_base_overhead": np.eye(4)}) is None


def test_cabinet_markers_are_located():
    T = POSES["bench"]
    got = mk.locate(render(T), T, SIDE)
    c = transform_points(got[3], mk.square(SIDE))
    assert np.abs(c - TRUTH[3]).max() < 0.004, c


def test_calibrate_markers_cli_read_only(monkeypatch, tmp_path):
    """python -m ddc.calibrate markers: two teach-mode looks with the wrist camera (305-like intrinsics, 30 cm up)
    measure every marker's corners in the base frame; saved merged by id with the side."""
    from ddc import calib, calibrate, ros_backend

    wk = CameraIntrinsics(640, 480, 385.0, 385.0, 320.0, 240.0)
    looks = iter([look_at((0.12, 0.0, 0.32), (0.04, 0.0, 0.0)), look_at((0.30, -0.05, 0.32), (0.30, 0.0, 0.0))])
    state = {"T": next(looks)}
    rig = SimpleNamespace(cameras={"wrist": SimpleNamespace(read=lambda: render(state["T"], k=wk))},
                          arm=SimpleNamespace(joint_angles=lambda: np.zeros(6)), close=lambda: None)
    monkeypatch.setattr(calibrate, "open_rig", lambda backend, **kw: rig if backend == "ros-readonly" else None)
    monkeypatch.setattr(ros_backend, "fk", lambda q: state["T"])
    real_load = calib.load
    monkeypatch.setattr(calib, "load", lambda path=calib.DEFAULT_PATH: {"T_flange_wrist": np.eye(4)} if path == calib.DEFAULT_PATH else real_load(path))
    answers = iter(["", "", "", "q"])

    def answer(prompt=""):
        if prompt.startswith("[2]"):
            state["T"] = next(looks)
        return next(answers)

    monkeypatch.setattr("builtins.input", answer)
    out = tmp_path / "handeye.json"
    calib.save(out, overhead_markers=np.r_[7, np.zeros(12)][None])  # an earlier id stays
    assert calibrate.main(["markers", "--side-mm", "40", "-n", "3", "--out", str(out)]) == 0
    saved = json.loads(out.read_text())
    got = mk.table(saved["overhead_markers"])
    assert {0, 1, 2, 7} <= set(got) and saved["aruco_side_m"] == pytest.approx(0.04)
    for i in (0, 1, 2):
        assert np.abs(got[i] - TRUTH[i]).max() < 0.002, (i, got[i] - TRUTH[i])


def test_a_wrong_side_shows_in_the_depth_check():
    T = look_at((0.12, 0.0, 0.32), (0.04, 0.0, 0.0))
    frames = [(render(T, seed=s), T) for s in range(3)]
    _, _, implied = mk.measure(frames, 0.035)  # printed 40 mm, typed 35
    assert implied == pytest.approx(SIDE, abs=0.001)


REAL = Path(__file__).parent / "data" / "real-top-1206"


@pytest.mark.skipif(not REAL.exists(), reason="no real 335 frames")
def test_no_marker_in_the_real_tape_frames():
    """The real 335 frames (tapes, no markers): nothing misread as a marker, so the tapes path is the one used."""
    for f in sorted(REAL.glob("*-rgb.jpg")):
        assert mk.detect(cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)) == {}, f
