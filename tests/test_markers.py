"""The 335 placed by printed ArUco markers (ddc.markers): markers rendered on a synthetic bench laid out as on site
(1, 2 on the base plate; 0, 3, 4 on the cloth ~0.4 m out), the pose solved back, the cloth ones learned and
followed; measuring them (calibrate markers); the fallbacks; the real 335 / wrist frames of 12-07 16:2x. The tapes
path on the real 335 frames is tests/test_tapes.py, unchanged."""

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
SIDE = 0.036  # black square (m), 主人 12-07
PLACES = {1: (0.0, 0.10, 0.01, 0.2), 2: (0.0, -0.10, 0.01, -0.1),  # x, y, z, yaw: base plate, 10 mm above the table
          0: (0.42, 0.10, 0.0005, 0.3), 3: (0.42, -0.11, 0.0005, 0.0), 4: (0.26, -0.01, 0.0005, 1.2),  # cloth
          5: (0.48, 0.25, 0.0005, 0.0), 7: (0.30, 0.25, 0.0005, 0.5)}  # the drawer cabinet's (here flat on the table)
TRUTH = {i: np.array(p[:3]) for i, p in PLACES.items()}
RIGID_ROWS = np.array([np.r_[i, TRUTH[i]] for i in (1, 2)])


def look_at(eye, target, up=(-1.0, 0.0, 0.0)):
    z = np.subtract(target, eye)
    z = z / np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    return make_transform(np.stack([x, np.cross(z, x), z], axis=1), eye)


POSES = {  # the real 335: base markers 0.8-0.9 m away, cloth ones 0.55 m
    "bench": look_at((0.75, 0.02, 0.45), (0.20, 0.0, 0.0)),
    "turned": look_at((0.70, -0.25, 0.50), (0.20, 0.02, 0.0), up=(-1.0, 0.4, 0.0)),
    "high": look_at((0.55, 0.05, 0.75), (0.22, 0.0, 0.0)),
}


def render(T_base_cam, places=PLACES, k=K, seed=0) -> RGBDFrame:
    """A grey table (z = 0) with each marker printed as the thermal prints are (black square 6/8 of the print, a white
    cell around), warped in at its pose; depth of the table and of each print (noisy); a little blur and noise."""
    rng = np.random.default_rng(seed)
    Kc = mk._K(k)
    inv = np.linalg.inv(T_base_cam)
    v, u = np.mgrid[0 : k.height, 0 : k.width]
    rays = np.stack([(u - k.cx) / k.fx, (v - k.cy) / k.fy, np.ones(u.shape)], -1) @ T_base_cam[:3, :3].T
    o = T_base_cam[:3, 3]
    plane = lambda z: (z - o[2]) / rays[..., 2]  # z-depth to the plane at height z
    rgb = np.full((k.height, k.width, 3), 60, np.uint8)
    depth = plane(0.0)
    for i, (x, y, z, yaw) in places.items():
        img = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), i, 288)
        img = cv2.copyMakeBorder(img, 48, 48, 48, 48, cv2.BORDER_CONSTANT, value=255)  # 384 px, as mk_aruco.py
        outer = transform_points(inv, transform_points(make_transform(cv2.Rodrigues(np.array([0.0, 0.0, yaw]))[0], (x, y, z)), mk.square(SIDE * 8 / 6)))
        if (outer[:, 2] <= 0).any():
            continue
        px = (outer @ Kc.T)[:, :2] / outer[:, 2:]
        H = cv2.getPerspectiveTransform(np.float32([[0, 0], [383, 0], [383, 383], [0, 383]]), px.astype(np.float32))
        warp = cv2.warpPerspective(img, H, (k.width, k.height), flags=cv2.INTER_AREA)
        mask = cv2.warpPerspective(np.full_like(img, 255), H, (k.width, k.height)) > 127
        rgb[mask] = warp[mask, None]
        depth = np.where(mask, plane(z), depth)
    depth = depth + rng.normal(0, 0.001, depth.shape)
    rgb = cv2.GaussianBlur(rgb, (3, 3), 0.6)
    rgb = np.clip(rgb + rng.normal(0, 3, rgb.shape), 0, 255).astype(np.uint8)
    return RGBDFrame(rgb, depth.astype(np.float32), k, 0.0)


GRID = np.array([[x, y, 0.0] for x in np.linspace(0.15, 0.5, 6) for y in np.linspace(-0.2, 0.2, 5)])  # the work table


def table_mm(T, truth):
    """What matters: how far the solved pose puts table points the camera sees from where they are (max, mm). The
    camera centre itself can be several mm off along a tilt that moves nothing on the table."""
    return float(np.linalg.norm(transform_points(T, transform_points(np.linalg.inv(truth), GRID)) - GRID, axis=1).max() * 1000)


def without(*ids, **moved):
    return {i: moved.get(f"m{i}", p) for i, p in PLACES.items() if i not in ids}


def learned(T=POSES["bench"], frames=3):
    reg = mk.MarkerRegistration(RIGID_ROWS)
    for s in range(frames):
        assert reg.update(render(T, seed=s)), reg.quality
    return reg


@pytest.mark.parametrize("name", sorted(POSES))
def test_base_pair_places_the_335_and_the_cloth_ones_are_learned(name):
    T, q = mk.estimate(render(POSES[name]), mk.table(RIGID_ROWS))
    assert q["ok"] and q["used"] == [1, 2] and q["rigid"] == 2 and {0, 1, 2, 3, 4} <= set(q["seen"]), q
    assert table_mm(T, POSES[name]) < 4.0 and tp.pose_delta(T, POSES[name])[1] < 0.4, (tp.pose_delta(T, POSES[name]), q)
    reg = learned(POSES[name])
    for i in (0, 3, 4):
        assert np.linalg.norm(reg.known[i] - TRUTH[i]) < 0.005, (i, reg.known[i] - TRUTH[i])
    assert 5 not in reg.known and 7 not in reg.known  # the cabinet's: located, never learned as anchors


def test_cabinet_markers_are_located_never_used():
    reg = learned()
    for i in (5, 7):
        if i in reg.located:
            assert np.linalg.norm(reg.located[i] - TRUTH[i]) < 0.005, (i, reg.located[i] - TRUTH[i])
    assert reg.located, "neither cabinet marker in view"
    T, q = mk.estimate(render(POSES["bench"], without(1)), {**reg.known, 5: TRUTH[5], 7: TRUTH[7]})
    assert 5 not in q["used"] and 7 not in q["used"], q


def test_start_with_id1_under_the_arm_from_the_saved_positions():
    """ID 1 stands by the column, the arm parked over it (X5 16:4x): the cloth positions saved in handeye.json place it."""
    reg = mk.MarkerRegistration(np.array([np.r_[i, TRUTH[i]] for i in (0, 1, 2, 3, 4)]))
    assert reg.update(render(POSES["bench"], without(1))), reg.quality
    assert reg.quality["rigid"] == 1 and table_mm(reg.T, POSES["bench"]) < 4.0


@pytest.mark.parametrize("hidden, rigid", [((1,), 1), ((1, 2), 0)])
def test_base_markers_covered_the_learned_cloth_ones_place_it(hidden, rigid):
    """The arm over ID 1 (it stands by the column), or over both: one base marker + cloth, or the cloth alone."""
    reg = learned()
    T, q = mk.estimate(render(POSES["bench"], without(*hidden)), reg.known)
    assert q["ok"] and q["rigid"] == rigid, q
    assert table_mm(T, POSES["bench"]) < 4.0, (tp.pose_delta(T, POSES["bench"]), q)


def test_the_335_moved_is_placed_again():
    """「335 不管放在什么地方，都能快速定位」: moved elsewhere, a few frames bring the registration onto the new pose."""
    reg = learned()
    for s in range(3):
        reg.update(render(POSES["high"], seed=s))
    assert reg.moves == 1 and table_mm(reg.T, POSES["high"]) < 4.0


def test_cloth_bumped_1cm_is_followed_and_never_moves_the_pose():
    reg = learned()
    bumped = without(m4=(0.27, -0.01, 0.0005, 1.2))  # 1 cm along x
    T, q = mk.estimate(render(POSES["bench"], bumped), reg.known)
    assert q["used"] == [1, 2] and table_mm(T, POSES["bench"]) < 4.0  # both base ones seen: the cloth unused
    for s in range(mk.LEARN_N):
        reg.update(render(POSES["bench"], bumped, seed=s))
    assert np.linalg.norm(reg.known[4] - (0.27, -0.01, 0.0005)) < 0.004


def test_a_moved_cloth_marker_is_dropped_when_the_base_is_covered():
    reg = learned()
    T, q = mk.estimate(render(POSES["bench"], without(1, m3=(0.45, -0.11, 0.0005, 0.0))), reg.known)  # 3 cm
    assert q["ok"] and q["dropped"] == [3], q
    assert table_mm(T, POSES["bench"]) < 4.0


def test_one_marker_gives_no_pose_and_registration_holds():
    reg = learned()
    held = reg.T.copy()
    only = without(0, 1, 3, 4)
    T, q = mk.estimate(render(POSES["bench"], only), reg.known)
    assert T is None and q["why"] == "认出的定位码不到两个", q
    assert not reg.update(render(POSES["bench"], only)) and np.array_equal(reg.T, held) and reg.quality["held"]


def test_falls_back_to_the_tapes(monkeypatch):
    tapes = np.array([[0.0, 0.125, 0.01], [0.0, -0.125, 0.01]])
    monkeypatch.setattr(mk, "tapes_estimate", lambda frame, t, prior=None: (POSES["bench"], {"ok": True}))
    reg = mk.MarkerRegistration(RIGID_ROWS, tapes)
    assert reg.update(render(POSES["bench"], {}))  # no marker in view
    assert reg.quality["via"] == "tapes" and np.allclose(reg.T, POSES["bench"])
    assert isinstance(mk.registration({"overhead_markers": RIGID_ROWS, "overhead_tapes": tapes}), mk.MarkerRegistration)
    assert type(mk.registration({"overhead_tapes": tapes})) is tp.TapeRegistration
    assert mk.registration({"T_base_overhead": np.eye(4)}) is None


def _rig(monkeypatch, calibrate, wrist=None, overhead=None):
    rig = SimpleNamespace(cameras={"wrist": wrist, "overhead": overhead}, arm=SimpleNamespace(joint_angles=lambda: np.zeros(6)),
                          close=lambda: None)
    monkeypatch.setattr(calibrate, "open_rig", lambda backend, **kw: rig if backend == "ros-readonly" else None)


def test_calibrate_markers_cli_read_only(monkeypatch, tmp_path):
    """python -m ddc.calibrate markers --side-mm 36: teach-mode looks with the wrist camera (305-like, 25 cm up), one
    on the base pair and one on the cloth; centres saved (id, x, y, z) merged by id, with the side."""
    from ddc import calib, calibrate, ros_backend

    wk = CameraIntrinsics(640, 480, 385.0, 385.0, 320.0, 240.0)
    looks = iter([look_at((0.10, 0.0, 0.26), (0.0, 0.0, 0.0)), look_at((0.42, 0.0, 0.30), (0.42, 0.0, 0.0))])
    state = {"T": next(looks)}
    _rig(monkeypatch, calibrate, wrist=SimpleNamespace(read=lambda: render(state["T"], k=wk)))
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
    calib.save(out, overhead_markers=np.array([[7, 1.0, 1.0, 0.0]]))  # an earlier id stays
    assert calibrate.main(["markers", "--side-mm", "36", "-n", "3", "--out", str(out)]) == 0
    saved = json.loads(out.read_text())
    got = mk.table(saved["overhead_markers"])
    assert {0, 1, 2, 3, 7} <= set(got) and saved["aruco_side_m"] == pytest.approx(0.036)
    for i in (0, 1, 2, 3):
        assert np.linalg.norm(got[i] - TRUTH[i]) < 0.002, (i, got[i] - TRUTH[i])


def test_calibrate_markers_from_overhead(monkeypatch, tmp_path):
    from itertools import count

    from ddc import calib, calibrate

    seeds = count()
    _rig(monkeypatch, calibrate, overhead=SimpleNamespace(read=lambda: render(POSES["bench"], seed=next(seeds))))
    out = tmp_path / "handeye.json"
    calib.save(out, overhead_markers=RIGID_ROWS, aruco_side_m=SIDE)
    assert calibrate.main(["markers", "--from-overhead", "-n", "3", "--out", str(out)]) == 0
    got = mk.table(calib.load(out)["overhead_markers"])
    assert set(got) == {0, 1, 2, 3, 4} and np.array_equal(got[1], TRUTH[1])  # the cabinet's 5, 7 not saved
    assert max(np.linalg.norm(got[i] - TRUTH[i]) for i in (0, 3, 4)) < 0.005


def test_a_wrong_side_shows_in_the_depth_check():
    T = look_at((0.10, 0.0, 0.26), (0.0, 0.0, 0.0))
    frames = [(render(T, k=CameraIntrinsics(640, 480, 385.0, 385.0, 320.0, 240.0), seed=s), T) for s in range(3)]
    _, _, implied = mk.measure(frames, 0.030)  # printed 36 mm, typed 30
    assert implied == pytest.approx(SIDE, abs=0.001)


# -- real frames, 12-07 16:2x (ops-74): the 335 on the MBA (ffmpeg, RGB only), the wrist preview via 8092 ----------
REAL = Path(__file__).parent / "data" / "real-aruco-1207"
REAL_K = CameraIntrinsics(1280, 720, 691.76, 691.90, 637.54, 359.23)  # 2123 record


def _rgb(name):
    return cv2.cvtColor(cv2.imread(str(REAL / name)), cv2.COLOR_BGR2RGB)


def test_real_335_frame_sees_all_five_and_the_base_pair_spacing():
    seen = mk.detect(_rgb("top-335-rgb.jpg"))
    assert sorted(seen) == [0, 1, 2, 3, 4]
    p = {i: mk.marker_pose(seen[i], SIDE, REAL_K)[:3, 3] for i in (1, 2)}  # no depth in this shot: the corners alone
    assert 0.19 <= np.linalg.norm(p[1] - p[2]) <= 0.21  # the tapes measured 0.1997


MEASURED_1645 = {0: (0.4027, -0.1031, -0.0099), 1: (0.0004, -0.0904, 0.0117), 2: (0.0037, 0.0971, 0.0086),  # ops-74,
                 3: (0.4029, 0.1060, -0.0106), 4: (0.2493, 0.0106, -0.0072)}  # wrist RGB-D, 5 looks, 16:3x-16:4x


def test_real_335_frame_placed_by_the_measured_markers():
    """The real 335 frame (RGB only) placed by the five markers as measured in the base frame: every centre
    reprojects within ~1 px (~1 mm on the table at that range)."""
    known = {i: np.array(p) for i, p in MEASURED_1645.items()}
    T, q = mk.estimate(RGBDFrame(_rgb("top-335-rgb.jpg"), np.zeros((720, 1280), np.float32), REAL_K, 0.0), known)
    assert q["ok"] and q["via"] == "markers-rgb" and q["used"] == [0, 1, 2, 3, 4], q
    assert max(q["reproj_px"].values()) < 1.5, q
    assert 0.3 < T[2, 3] < 0.6  # the 335 ~0.4 m above the table, looking down


def test_real_wrist_preview_reads_the_glared_marker():
    """ID 0 top right under glare: missed with the default perspectiveRemovePixelPerCell 4."""
    assert sorted(mk.detect(_rgb("wrist-preview.jpg"))) == [0, 3, 4]


def test_no_marker_in_older_real_frames():
    """The real 335 / wrist frames of 12-06 (tapes, no markers): nothing misread as a marker."""
    files = sorted((REAL.parent).glob("real-*-1206/*-rgb.jpg"))
    assert files
    for f in files:
        assert mk.detect(cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)) == {}, f
