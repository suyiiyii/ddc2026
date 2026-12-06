"""Live 335 registration from the two base-plate tapes (ddc.tapes): a ray-cast synthetic bench, and real 335 frames."""

import json
import logging
from pathlib import Path

import cv2
import numpy as np
import pytest

from ddc import tapes as tp
from ddc.geometry import make_transform
from ddc.interfaces import CameraIntrinsics, RGBDFrame

K = CameraIntrinsics(1280, 720, 691.8, 691.9, 637.5, 359.2)  # the real 335's colour camera_info
TAPES = np.array([[0.0, 0.125, 0.01], [0.0, -0.125, 0.01]])  # on the plate top, 10 mm above the table (z = 0)
TABLE_TAPE = np.array([0.22, 0.06, 0.0005])  # a third tape stuck on the table cloth
TAPES3 = np.vstack([TAPES, TABLE_TAPE])
BLACK, RED, PINK, GREY = (25, 25, 25), (200, 40, 45), (220, 90, 140), (150, 150, 140)


def look_at(eye, target, up=(-1.0, 0.0, 0.0)) -> np.ndarray:
    """T_base_cam (OpenCV camera: z forward, y down the image), image-up roughly toward the base (as on the bench)."""
    z = np.subtract(target, eye)
    z = z / np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    return make_transform(np.stack([x, np.cross(z, x), z], axis=1), eye)


def square(c, side, yaw=0.0):
    c, cs, sn = np.asarray(c), np.cos(yaw), np.sin(yaw)

    def inside(xy):
        d = xy - c
        return (np.abs(d @ [cs, sn]) <= side / 2) & (np.abs(d @ [-sn, cs]) <= side / 2)

    return inside


def box(x0, x1, y0, y1):
    return lambda xy: (xy[..., 0] >= x0) & (xy[..., 0] <= x1) & (xy[..., 1] >= y0) & (xy[..., 1] <= y1)


def render(T_base_cam, occlude=None, noise=0.0005, seed=0, table_tape=TABLE_TAPE) -> RGBDFrame:
    """Horizontal surfaces only (z, inside(xy), rgb), nearest hit wins: floor, table, base plate with the two tapes,
    a black arm-base column, and red decoys: two strips on the table edge 25 cm apart, the tape roll lying flat, pink
    keycaps 26 mm up. ``occlude``: a base point hidden behind a black disc 0.3 m up on its line of sight (the arm over a tape)."""
    surfaces = [
        (-0.75, lambda xy: np.ones(xy.shape[:-1], bool), GREY),
        (0.0, box(-0.15, 0.75, -0.5, 0.5), BLACK),
        (0.0005, square((0.30, -0.47), 0.02), RED),
        (0.0005, square((0.55, -0.47), 0.02), RED),
        (0.025, lambda xy: np.linalg.norm(xy - (0.30, 0.25), axis=-1) <= 0.05, RED),
        (0.0251, lambda xy: np.linalg.norm(xy - (0.30, 0.25), axis=-1) < 0.035, BLACK),
        (0.026, square((0.35, -0.10), 0.013), PINK),
        (0.026, square((0.35, -0.035), 0.013), PINK),
        (0.01, box(-0.07, 0.06, -0.17, 0.17), BLACK),
        (0.0101, square(TAPES[0, :2], 0.014, 0.2), RED),
        (0.0101, square(TAPES[1, :2], 0.014, -0.1), RED),
        (0.0005, square(table_tape[:2], 0.025, 0.3), RED),
        (0.12, lambda xy: np.linalg.norm(xy - (-0.02, 0.0), axis=-1) < 0.05, BLACK),
    ]
    if occlude is not None:
        o = T_base_cam[:3, 3]
        c = (o + (0.3 - o[2]) / (occlude[2] - o[2]) * (occlude - o))[:2]
        surfaces.append((0.3, lambda xy: np.linalg.norm(xy - c, axis=-1) < 0.03, BLACK))
    v, u = np.mgrid[0 : K.height, 0 : K.width]
    rays = np.stack([(u - K.cx) / K.fx, (v - K.cy) / K.fy, np.ones(u.shape)], -1) @ T_base_cam[:3, :3].T
    o = T_base_cam[:3, 3]
    depth = np.full(u.shape, np.inf)
    rgb = np.zeros((*u.shape, 3), np.uint8)
    for z, inside, colour in surfaces:
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (z - o[2]) / rays[..., 2]  # ray in camera z units: t is the z-depth
        hit = (t > 0) & inside(o[:2] + t[..., None] * rays[..., :2]) & (t < depth)
        depth[hit], rgb[hit] = t[hit], colour
    depth = np.where(np.isfinite(depth), depth, 0.0)
    depth += np.random.default_rng(seed).normal(0, noise, depth.shape) * (depth > 0)
    return RGBDFrame(rgb, depth.astype(np.float32), K, 0.0)


POSES = {  # the real 335 sits ~0.35-0.6 m from the table, looking down at the bench with the base at the top
    "bench": look_at((0.45, 0.02, 0.42), (0.20, 0.0, 0.0)),
    "turned": look_at((0.40, -0.10, 0.45), (0.18, 0.05, 0.0), up=(-1.0, 0.3, 0.0)),
    "steep": look_at((0.30, 0.05, 0.55), (0.25, 0.0, 0.0)),
}


@pytest.mark.parametrize("name", sorted(POSES))
def test_solver_recovers_synthetic_pose(name):
    truth = POSES[name]
    T, q = tp.estimate(render(truth), TAPES)
    assert q["ok"], q
    mm, deg = tp.pose_delta(T, truth)
    assert mm < 2.0 and deg < 0.1, (mm, deg, q)
    assert abs(q["tape_h_mm"] - 10.0) < 1.5


def test_red_decoys_never_make_the_pair():
    """Table strips 25 cm apart (the tapes' spacing, but on the table), the roll, pink keycaps at 26 mm: all are red
    blobs in the image, none ends up on the plate; with the tapes covered there is no pose."""
    frame = render(POSES["bench"])
    assert len(tp.red_blobs(frame)) >= 4  # two tapes + strips + keycaps (the roll fails the shape gate)
    _, q = tp.estimate(frame, TAPES)
    assert q["on_plate"] == 2, q
    T, q = tp.estimate(render(POSES["bench"], occlude=TAPES[0]), TAPES)
    assert T is None and q["on_plate"] == 1, q


def test_holds_through_occlusion_and_logs_a_move(caplog):
    reg = tp.TapeRegistration(TAPES)
    truth = POSES["bench"]
    for s in range(3):
        assert reg.update(render(truth, seed=s))
    T0 = reg.T.copy()
    assert not reg.update(render(truth, occlude=TAPES[1]))  # the arm over a tape: keep the last good pose
    assert reg.quality["held"] and np.array_equal(reg.T, T0)
    moved = make_transform(np.eye(3), (0.03, 0.0, 0.0)) @ truth  # someone nudged the 335 by 3 cm
    with caplog.at_level(logging.WARNING, logger="ddc.tapes"):
        assert reg.update(render(moved, seed=7))
        assert tp.pose_delta(reg.T, T0)[0] < 5  # one frame does not move the median
        for s in range(8, 12):
            reg.update(render(moved, seed=s))
    assert tp.pose_delta(reg.T, moved)[0] < 2 and reg.moves == 1
    assert "335 挪了" in caplog.text


def test_three_anchors_by_least_squares():
    """The table tape joins the base pair: three anchors, a residual, the same accuracy."""
    truth = POSES["turned"]
    T, q = tp.estimate(render(truth), TAPES3)
    assert q["ok"] and set(q["anchors"]) == {"base_left", "base_right", "table_1"} and q["residual_mm"] < 1.5, q
    mm, deg = tp.pose_delta(T, truth)
    assert mm < 2.0 and deg < 0.1, (mm, deg)


def test_moved_table_tape_is_dropped_and_logged(caplog):
    """The cloth was bumped (table tape 2 cm off): the base tapes stay the authority, the table tape is left out."""
    truth = POSES["bench"]
    reg = tp.TapeRegistration(TAPES3)
    with caplog.at_level(logging.WARNING, logger="ddc.tapes"):
        for s in range(2):
            assert reg.update(render(truth, seed=s, table_tape=TABLE_TAPE + (0.02, 0.0, 0.0)))
    assert reg.quality["dropped"] == ["table_1"] and set(reg.quality["anchors"]) == {"base_left", "base_right"}
    assert caplog.text.count("桌面胶带被挪了") == 1  # once, not every frame
    assert tp.pose_delta(reg.T, truth)[0] < 2


def test_one_base_tape_covered_uses_the_table_tape():
    """The arm over one base tape: the other one and the table tape, found where the last pose puts them, still solve."""
    truth = POSES["bench"]
    frame = render(truth, occlude=TAPES[0])
    assert tp.estimate(frame, TAPES3)[0] is None  # no pair, no prior: nothing to tell the table tape by
    T, q = tp.estimate(frame, TAPES3, prior=make_transform(np.eye(3), (0.005, 0.0, 0.0)) @ truth)
    assert q["ok"] and set(q["anchors"]) == {"base_right", "table_1"}, q
    assert tp.pose_delta(T, truth)[0] < 2


class _Cam:
    name = "overhead"

    def __init__(self, frames):
        self.frames = frames

    def read(self):
        return self.frames[0]

    def intrinsics(self):
        return K


def test_live_overhead_gives_the_pose_per_frame_and_none_before():
    cam = tp.LiveOverhead(_Cam([render(POSES["bench"], occlude=TAPES[0])]), tp.TapeRegistration(TAPES), period=0.0)
    assert not cam.register(frames=2)
    with pytest.raises(RuntimeError, match="335 还没配准上"):
        cam.T()
    cam.camera.frames = [render(POSES["bench"])]
    cam.read()
    assert tp.pose_delta(cam.T(), POSES["bench"])[0] < 2
    assert cam.intrinsics() is K and cam.name == "overhead"


def test_overview_falls_back_to_wrist_when_the_tapes_are_not_seen(monkeypatch, tmp_path):
    """build_agent: a rig whose 335 cannot be registered (tapes not in view) takes the wrist camera as the global view."""
    from unittest.mock import Mock

    from ddc import assistant
    from ddc.assistant import build_agent
    from ddc.backend import open_rig

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(assistant.LLM, "from_env", lambda **kw: Mock())
    for k in ("DDC_OVERVIEW", "ALLDAYREC_URL", "LIVE_RECORD_URL"):
        monkeypatch.delenv(k, raising=False)
    rig = open_rig("sim")
    try:
        rig.cameras["overhead"] = tp.LiveOverhead(rig.cameras["overhead"], tp.TapeRegistration(TAPES))  # sim: no tapes
        agent = build_agent(rig, "color")
        assert agent.skills.overhead is rig.cameras["wrist"]
        rig.cameras["overhead"].registration.T = POSES["bench"]  # registered: the 335 stays the global view
        rig.cameras["overhead"].register = lambda: True
        agent = build_agent(rig, "color")
        assert agent.skills.overhead is rig.cameras["overhead"] and callable(agent.skills.T_base_overhead)
    finally:
        rig.close()


# -- real 335 frames (S100P /top, 2026-12-06, captured read-only) ------------------------------------------------
REAL = Path(__file__).parent / "data" / "real-top-1206"


def _real(name: str) -> RGBDFrame:
    meta = json.loads((REAL / "meta.json").read_text())
    rgb = cv2.cvtColor(cv2.imread(str(REAL / f"{name}-rgb.jpg")), cv2.COLOR_BGR2RGB)
    depth = cv2.imread(str(REAL / f"{name}-depth.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
    return RGBDFrame(rgb, depth, CameraIntrinsics(*meta["K"][:2], *meta["K"][2:]), 0.0)


@pytest.mark.skipif(not REAL.exists(), reason="no real 335 frames")
def test_real_335_frame_finds_both_tapes_and_the_table():
    meta = json.loads((REAL / "meta.json").read_text())
    tapes = np.array(meta["tapes_assumed"])
    Ts = []
    for name in meta["both_tapes"]:
        T, q = tp.estimate(_real(name), tapes)
        assert q["ok"], (name, q)
        assert q["plane_inliers"] > 0.4 and q["plane_rms_mm"] < 3 and 5 < q["tape_h_mm"] < 15, q
        for uv, want in zip(sorted(q["tape_px"]), meta["tape_px"]):
            assert np.hypot(*np.subtract(uv, want)) < 4, (uv, want)
        Ts.append(T)
    ref = Ts[0]
    for T in Ts[1:]:  # the 335 stood still: the same pose frame to frame
        mm, deg = tp.pose_delta(T, ref)
        assert mm < 3 and deg < 0.5, (mm, deg)
    for name in meta["arm_over_tape"]:  # the arm covers one tape: no pose (the registration holds the last one)
        T, q = tp.estimate(_real(name), tapes)
        assert T is None, (name, q)


def test_wrist_measures_the_tapes_in_the_base_frame():
    """calibrate tapes: a camera at a known pose (the wrist) finds both tapes on the plate, not the decoys."""
    T = look_at((0.20, 0.0, 0.30), (0.0, 0.0, 0.0))
    frames = [render(T, seed=s) for s in range(3)]
    found = tp.cluster([p for f in frames for p in tp.tapes_seen(f, T, table_z=0.0)], len(frames))
    assert len(found) == 2
    A, B = sorted(found, key=lambda p: -p[1])
    assert np.linalg.norm(A - TAPES[0]) < 0.003 and np.linalg.norm(B - TAPES[1]) < 0.003, (A, B)


def test_calibrate_tapes_cli_read_only(monkeypatch, tmp_path):
    """python -m ddc.calibrate tapes (read-only): two teach-mode looks, both tapes saved +y first as overhead_tapes."""
    from types import SimpleNamespace

    from ddc import calib, calibrate, ros_backend

    T = look_at((0.15, 0.0, 0.35), (0.10, 0.0, 0.0))
    frame = render(T)
    rig = SimpleNamespace(cameras={"wrist": SimpleNamespace(read=lambda: frame)}, arm=SimpleNamespace(joint_angles=lambda: np.zeros(6)),
                          close=lambda: None)
    monkeypatch.setattr(calibrate, "open_rig", lambda backend, confirm_motion=False: rig if backend == "ros-readonly" else None)
    monkeypatch.setattr(ros_backend, "fk", lambda q: T)
    monkeypatch.setattr(ros_backend, "TABLE_Z", 0.0)
    real_load = calib.load
    monkeypatch.setattr(calib, "load", lambda path=calib.DEFAULT_PATH: {"T_flange_wrist": np.eye(4)} if path == calib.DEFAULT_PATH else real_load(path))
    answers = iter(["", "q"])  # one look, then done
    monkeypatch.setattr("builtins.input", lambda *_: next(answers))
    out = tmp_path / "handeye.json"
    assert calibrate.main(["tapes", "-n", "2", "--out", str(out)]) == 0
    saved = json.loads(out.read_text())["overhead_tapes"]
    np.testing.assert_allclose(saved, TAPES3, atol=0.003)  # base pair (+y first) and the table tape
    assert calibrate.main(["tapes", "--set", "0,0.1,0.01;0,-0.1,0.01", "--out", str(out)]) == 0  # the 2-row format still works
    assert len(json.loads(out.read_text())["overhead_tapes"]) == 2


@pytest.mark.skipif(not REAL.exists(), reason="no real 335 frames")
def test_real_335_table_tape_joins_the_base_pair():
    meta = json.loads((REAL / "meta.json").read_text())
    T2s, T3s = [], []
    for name in meta["three_tapes"]:
        T2, _ = tp.estimate(_real(name), np.array(meta["tapes_assumed"]))
        T3, q = tp.estimate(_real(name), np.array(meta["tapes3_assumed"]))
        assert q["ok"] and set(q["anchors"]) == {"base_left", "base_right", "table_1"} and q["residual_mm"] < 2, (name, q)
        assert np.hypot(*np.subtract(q["anchors"]["table_1"], (778, 268))) < 6, q
        assert tp.pose_delta(T2, T3)[0] < 4
        T2s.append(T2)
        T3s.append(T3)
    assert tp.pose_delta(*T3s)[0] < 3


def test_table_tape_learned_from_the_overhead(monkeypatch, tmp_path):
    """calibrate tapes --add-table-from-overhead: with only the base pair measured (the 2-row file on the board), the
    335 places the table tape itself; the edge strips (beyond 35 cm) and the keycaps (not table height) stay out."""
    from itertools import count
    from types import SimpleNamespace

    from ddc import calib, calibrate

    seeds = count()
    cam = SimpleNamespace(read=lambda: render(POSES["bench"], seed=next(seeds)))
    rig = SimpleNamespace(cameras={"overhead": tp.LiveOverhead(cam, tp.TapeRegistration(TAPES))}, close=lambda: None)
    monkeypatch.setattr(calibrate, "open_rig", lambda backend, **kw: rig if backend == "ros-readonly" else None)
    out = tmp_path / "handeye.json"
    calib.save(out, T_flange_wrist=np.eye(4), overhead_tapes=TAPES)
    assert calibrate.main(["tapes", "--add-table-from-overhead", "-n", "4", "--out", str(out)]) == 0
    saved = calib.load(out)
    np.testing.assert_allclose(saved["overhead_tapes"], TAPES3, atol=0.003)
    assert "T_flange_wrist" in saved


# -- real wrist frames (S100P /wrist, 2026-12-06 ~21:00, read-only): what calibrate tapes sees ----------------------
WRIST = Path(__file__).parent / "data" / "real-wrist-tapes-1206"


def test_real_wrist_sees_the_pink_violet_base_tape():
    """The base tapes are red to the 335 but pink-violet to the wrist 305 (H ~132): found, marked not red; the table
    tape stays red. Colour stage only (that frame was saved without depth: a flat stand-in depth)."""
    meta = json.loads((WRIST / "meta.json").read_text())
    rgb = cv2.cvtColor(cv2.imread(str(WRIST / "baselook-rgb.jpg")), cv2.COLOR_BGR2RGB)
    frame = RGBDFrame(rgb, np.full(rgb.shape[:2], 0.25, np.float32), CameraIntrinsics(*map(int, meta["K"][:2]), *meta["K"][2:]), 0.0)
    blobs = tp.red_blobs(frame)
    base = [b for b in blobs if np.hypot(*(b.uv - (116, 462))) < 4]
    table = [b for b in blobs if np.hypot(*(b.uv - (400, 304))) < 4]
    assert len(base) == 1 and not base[0].red and len(table) == 1 and table[0].red, [(b.uv, b.red) for b in blobs]


def test_real_wrist_measures_the_table_tape_not_the_keycap():
    """A real RGB-D wrist frame at a known flange pose: the table tape placed in the base frame (table height), the
    pink keycap and the red block next to it never."""
    from ddc.ros_backend import TABLE_Z

    meta = json.loads((WRIST / "meta.json").read_text())
    rgb = cv2.cvtColor(cv2.imread(str(WRIST / "table-rgb.jpg")), cv2.COLOR_BGR2RGB)
    depth = cv2.imread(str(WRIST / "table-depth.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
    frame = RGBDFrame(rgb, depth, CameraIntrinsics(*map(int, meta["K"][:2]), *meta["K"][2:]), 0.0)
    T_fw = np.array(json.loads((Path(__file__).parent / "data" / "real-wrist-1206" / "meta.json").read_text())["T_flange_wrist"])
    seen = tp.tapes_seen(frame, np.array(meta["T_base_flange"]) @ T_fw, TABLE_Z)
    assert len(seen) == 1 and np.linalg.norm(seen[0] - meta["table_tape_base"]) < 0.003, seen
