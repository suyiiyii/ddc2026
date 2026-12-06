"""Grasp network candidate source: decoding, the virtual top-down view's geometry, merging into planning, fallback."""

import numpy as np
import pytest

from ddc import grasp_net as gn
from ddc import planning
from ddc.feasibility import Feasibility
from ddc.planning import plan_grasp
from ddc.skills import Workspace

HAVE_MODEL = (gn.MODELS / gn.DEFAULT_MODEL).exists()


@pytest.fixture
def feas(world):
    return Feasibility(world.arm.fk, Workspace())


def bar(cx, cy, lx, ly, z=0.02, step=0.002):
    g = np.mgrid[cx - lx / 2 : cx + lx / 2 : step, cy - ly / 2 : cy + ly / 2 : step].reshape(2, -1).T
    return np.column_stack([g, np.full(len(g), z)])


def test_decode_angle_halves_and_width_in_pixels():
    a = 0.6
    q, ang, w = gn.decode(np.full((gn.N, gn.N), 0.8), np.full((gn.N, gn.N), np.cos(2 * a)), np.full((gn.N, gn.N), np.sin(2 * a)), np.full((gn.N, gn.N), 0.25))
    assert np.allclose(q, 0.8, atol=1e-5) and np.allclose(ang, a, atol=1e-5)
    assert np.allclose(w, 0.25 * gn.N / 2, atol=1e-4)  # 28 px: labels were opening / (N / 2)
    _, ang2, _ = gn.decode(*(np.full((gn.N, gn.N), v) for v in (0, np.cos(2 * (a + np.pi)), np.sin(2 * (a + np.pi)), 0)))
    assert np.allclose(ang2, a, atol=1e-5)  # a and a + pi: the same parallel grip


def test_decode_smooths_across_the_90_degree_wrap():
    """Angles alternating 89 / -89 degrees are one direction: the smoothed angle stays near +-90, not 0."""
    a = np.where(np.indices((gn.N, gn.N)).sum(0) % 2 == 0, np.radians(89), np.radians(-89))
    _, ang, _ = gn.decode(np.zeros((gn.N, gn.N)), np.cos(2 * a), np.sin(2 * a), np.zeros((gn.N, gn.N)))
    assert np.all(np.abs(ang[10:-10, 10:-10]) > np.radians(85))


@pytest.mark.skipif(not HAVE_MODEL, reason="models/ has no grasp net (scripts/fetch_grasp_net_onnx.sh)")
def test_model_closes_across_a_bar_along_y():
    """A 1.5 x 6 cm bar along base y is horizontal in the view: closing across it is image-vertical, +-90 deg."""
    net = gn.GraspNet(gn.MODELS / gn.DEFAULT_MODEL)
    pts = bar(0.30, 0.0, 0.015, 0.06)
    v = gn.topdown(pts, None, (0.30, 0.0), gn.view_size(pts), obj_pts=pts)
    v.maps = net(None, v.height)
    u, w = np.round(v.to_px([0.30, 0.0])).astype(int)
    assert abs(np.cos(v.maps[1][w, u])) < np.cos(np.radians(70)), np.degrees(v.maps[1][w, u])


def test_view_pixels_and_angles_map_to_the_base_frame():
    v = gn.View(np.array([0.30, -0.05]), 0.224)  # 1 mm per pixel
    u, w = v.to_px([0.30, -0.05])
    assert abs(u - 111.5) < 1e-9 and abs(w - 111.5) < 1e-9
    assert np.allclose(v.to_px([0.31, -0.05]), [111.5, 101.5])  # +x (away from the base) is image up
    assert np.allclose(v.to_px([0.30, -0.04]), [101.5, 111.5])  # +y is image left
    assert np.allclose(v.to_xy(*v.to_px([0.27, 0.01])), [0.27, 0.01])
    for a in (0.0, 0.5, -1.2):  # image direction of angle a (x right, y up) is base direction yaw
        d = v.to_xy(111.5 + 10 * np.cos(a), 111.5 - 10 * np.sin(a)) - v.centre
        yaw = gn.angle_to_yaw(a)
        assert np.allclose(d / np.linalg.norm(d), [np.cos(yaw), np.sin(yaw)], atol=1e-9)
    assert np.isclose(gn.yaw_to_angle(gn.angle_to_yaw(0.3)), 0.3)


def test_topdown_keeps_the_highest_point_and_the_object_mask():
    obj = bar(0.30, 0.0, 0.06, 0.02, z=0.03)
    under = bar(0.30, 0.0, 0.06, 0.02, z=0.01)  # hidden under the top face
    table = bar(0.30, 0.0, 0.2, 0.2, z=0.0, step=0.001)
    table = table[(abs(table[:, 0] - 0.30) > 0.03) | (abs(table[:, 1]) > 0.01)]  # the camera does not see under it
    v = gn.topdown(np.concatenate([table, under, obj]), None, (0.30, 0.0), 0.15, obj_pts=obj)
    u, w = np.round(v.to_px([0.30, 0.0])).astype(int)
    assert abs(v.height[w, u] - 0.03) < 1e-6 and v.height[5, 5] == 0
    vs, us = np.nonzero(v.mask)
    assert np.allclose(v.to_xy(us.mean(), vs.mean()), [0.30, 0.0], atol=0.002)
    assert np.ptp(vs) > 2 * np.ptp(us)  # 6 cm along x = image up / down, 2 cm along y


def test_net_input_layout():
    rgb = np.full((gn.N, gn.N, 3), 200, np.uint8)
    h = np.zeros((gn.N, gn.N), np.float32)
    h[100:120, 100:120] = 0.02
    x = gn.net_input(rgb, h, 4)
    assert x.shape == (1, 4, gn.N, gn.N) and x.dtype == np.float32
    assert x[0, 0, 110, 110] < x[0, 0, 0, 0]  # depth channel first: the object is nearer the camera
    assert np.allclose(x[0, 1:], 0, atol=1e-5)  # RGB minus its mean
    assert gn.net_input(rgb, h, 1).shape == (1, 1, gn.N, gn.N) and gn.net_input(rgb, h, 3).shape == (1, 3, gn.N, gn.N)


def _fake_hint(seeds, grid, quality=None):
    v = gn.View(np.array([0.30, 0.0]), 0.15)
    q = np.zeros((gn.N, gn.N), np.float32) if quality is None else quality
    v.maps = (q, np.zeros_like(q), np.zeros_like(q))
    return gn.Hint(seeds, grid, v)


def test_network_seed_goes_through_the_same_checks(feas):
    """Network only: a seed on the bar plans (measured width, top), one off the object gives nothing."""
    pts = bar(0.30, 0.0, 0.06, 0.02)
    plan = plan_grasp(pts, {}, feas, 3, source=lambda *_: _fake_hint([(np.array([0.30, 0.0]), np.pi / 2)], grid=False))
    assert isinstance(plan, list) and len(plan) == 1
    assert abs(plan[0].width - 0.02) < 0.004 and abs(plan[0].point[2] - 0.02) < 1e-6 and abs(plan[0].yaw - np.pi / 2) < 1e-9
    off = plan_grasp(pts, {}, feas, 3, source=lambda *_: _fake_hint([(np.array([0.40, 0.10]), 0.0)], grid=False))
    assert isinstance(off, planning.Failure)
    big = bar(0.30, 0.0, 0.12, 0.12)
    wide = plan_grasp(big, {}, feas, 3, source=lambda *_: _fake_hint([(np.array([0.30, 0.0]), 0.0)], grid=False))
    assert isinstance(wide, planning.Failure) and wide.reason == "too_wide"  # the network does not get past the width check


def test_rescore_picks_the_networks_yaw_near_the_middle_only(feas):
    """Re-ranking: among grips at the middle the network's preferred yaw wins; a grip it likes 3 cm off the
    middle does not (held off-centre a tape ring swings and lands off: bench 2026-12-06)."""
    block = bar(0.30, 0.0, 0.025, 0.025)
    geo = plan_grasp(block, {}, feas, 1, source=False)
    q = np.ones((gn.N, gn.N), np.float32)
    h = _fake_hint([], grid=True, quality=q)
    h.view.centre = block[:, :2].mean(0)
    want = geo[0].yaw + np.pi / 2
    h.view.maps = (q, np.full_like(q, gn.yaw_to_angle(want)), np.zeros_like(q))
    net = plan_grasp(block, {}, feas, 1, source=lambda *_: h)
    assert abs(np.sin(net[0].yaw - want)) < 0.3 and abs(np.sin(net[0].yaw - geo[0].yaw)) > 0.9, (geo[0].yaw, net[0].yaw)

    long = bar(0.30, 0.0, 0.02, 0.08)  # geometry grips its middle
    q = np.zeros((gn.N, gn.N), np.float32)
    h = _fake_hint([], grid=True, quality=q)
    h.view.centre = long[:, :2].mean(0)
    u, v = np.round(h.view.to_px([0.30, 0.03])).astype(int)
    q[v - 3 : v + 4, u - 3 : u + 4] = 1.0
    h.view.maps = (q, np.full_like(q, gn.yaw_to_angle(0.0)), np.zeros_like(q))
    net = plan_grasp(long, {}, feas, 1, source=lambda *_: h)
    assert abs(net[0].point[1]) < 0.012, net[0].point


def test_source_failure_and_missing_model_fall_back_to_geometry(feas, monkeypatch, tmp_path):
    pts = bar(0.30, 0.0, 0.02, 0.06)

    def boom(*_):
        raise RuntimeError("inference failed")

    geo = plan_grasp(pts, {}, feas, 1, source=False)
    assert isinstance(plan_grasp(pts, {}, feas, 1, source=boom), list)
    for env in ("off", str(tmp_path / "missing.onnx")):
        monkeypatch.setattr(gn, "_net", None)
        monkeypatch.setattr(gn, "_failed", False)
        monkeypatch.setenv("DDC_GRASP_NET", env)
        assert gn.candidate_source(pts, {}) is None
    same = plan_grasp(pts, {}, feas, 1)
    np.testing.assert_allclose(same[0].point, geo[0].point)


def test_fallback_keeps_geometrys_first_grip_and_lists_the_networks_next(feas):
    """Fallback: the first candidate is geometry's best (tapes and boxes unchanged on the first try); the
    network's seeds follow, for Agent.pick to try after a miss; the other geometric ones last."""
    pts = bar(0.30, 0.0, 0.02, 0.08)
    geo = plan_grasp(pts, {}, feas, 3, source=False)
    q = np.ones((gn.N, gn.N), np.float32)
    h = _fake_hint([(np.array([0.30, 0.03]), 0.0), (np.array([0.30, -0.03]), 0.0)], grid=True, quality=q)
    h.first = 1
    plan = plan_grasp(pts, {}, feas, 4, source=lambda *_: h)
    assert [c.source for c in plan] == ["geometry", "net", "net", "geometry"]
    np.testing.assert_allclose(plan[0].point, geo[0].point)
    assert plan[0].yaw == geo[0].yaw and abs(abs(plan[1].point[1]) - 0.03) < 0.006


@pytest.mark.skipif(not HAVE_MODEL, reason="models/ has no grasp net (scripts/fetch_grasp_net_onnx.sh)")
def test_default_source_is_the_networks_fallback(feas, monkeypatch):
    monkeypatch.delenv("DDC_GRASP_NET", raising=False)
    monkeypatch.setattr(gn, "_net", None)
    monkeypatch.setattr(gn, "_failed", False)
    pts = bar(0.30, 0.0, 0.02, 0.08)
    h = gn.candidate_source(pts, {"B": bar(0.30, 0.08, 0.03, 0.03, z=0.04)})
    assert isinstance(h, gn.Hint) and h.view.maps[0].shape == (gn.N, gn.N) and h.first == 1 and h.seeds
    geo = plan_grasp(pts, {}, feas, 1, source=False)
    plan = plan_grasp(pts, {}, feas, 3)
    np.testing.assert_allclose(plan[0].point, geo[0].point)
    assert plan[0].source == "geometry" and "net" in [c.source for c in plan]


def test_fallback_keeps_a_rings_middle_first(feas):
    """A tape: geometry's ring-middle grip (across the whole ring) stays the first try; the network's wall grip
    comes only as the retry."""
    def ring(x, y):
        r = np.hypot(x - 0.30, y)
        return (r >= 0.019) & (r <= 0.033)

    g = np.mgrid[0.26:0.34:0.002, -0.04:0.04:0.002].reshape(2, -1).T
    g = g[ring(g[:, 0], g[:, 1])]
    pts = np.column_stack([g, np.full(len(g), 0.02)])
    geo = plan_grasp(pts, {}, feas, 1, source=False)
    h = _fake_hint([(np.array([0.30, 0.026]), np.pi / 2)], grid=True, quality=np.ones((gn.N, gn.N), np.float32))
    h.first = 1
    plan = plan_grasp(pts, {}, feas, 3, source=lambda *_: h)
    assert plan[0].source == "geometry" and np.linalg.norm(plan[0].point[:2] - (0.30, 0.0)) < 0.004 and plan[0].width > 0.06
    np.testing.assert_allclose(plan[0].point, geo[0].point)
    assert plan[1].source == "net"
