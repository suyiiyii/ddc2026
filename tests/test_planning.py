"""Planning layer: feasibility (θ / θ+π), grasp candidates on masks, covered / too wide / out of reach, placing."""

import numpy as np
import pytest

from ddc import poses, robot
from ddc.feasibility import Approach, Feasibility, Infeasible, wrap
from ddc.perception import ColorDetector
from ddc.planning import REGRASP_MARGIN, Failure, GraspCandidate, plan_grasp, plan_into, plan_place
from ddc.skills import Skills, Workspace, grasp_heights


@pytest.fixture
def feas(world):
    return Feasibility(world.arm.fk, Workspace(r_max=0.42, transit_z=0.14))  # the envelope these cases were measured in


def flat(xy_fn, z=0.015, step=0.002, x=(0.2, 0.45), y=(-0.15, 0.15)):
    """Top-face points of a flat object whose outline is ``xy_fn(x, y) -> bool``."""
    g = np.mgrid[x[0] : x[1] : step, y[0] : y[1] : step].reshape(2, -1).T
    g = g[xy_fn(g[:, 0], g[:, 1])]
    return np.column_stack([g, np.full(len(g), z)])


def box(cx, cy, lx, ly, z=0.015):
    return flat(lambda x, y: (abs(x - cx) <= lx / 2) & (abs(y - cy) <= ly / 2), z, x=(cx - lx, cx + lx), y=(cy - ly, cy + ly))


def test_yaw_falls_back_to_yaw_plus_pi(world, feas):
    """Joint 6 (±2.967) rules out one of θ / θ+π at some points; the fingers grip the same either way."""
    xy = (0.30, 0.10)
    yaw = np.arctan2(xy[1], xy[0]) - np.pi / 2 - 3.05  # joint 6 would need ±3.05 rad
    assert feas.ik((*xy, 0.14), yaw) is None
    ap = feas.top_down(xy, grasp_heights(0.02)[0], yaw)
    assert isinstance(ap, Approach) and abs(wrap(ap.yaw - yaw - np.pi)) < 1e-9
    tcp = world.arm.fk(ap.low) @ robot.T_FLANGE_TCP  # the joints it hands over are the checked pose
    np.testing.assert_allclose(tcp[:3, 3], (*xy, grasp_heights(0.02)[0]), atol=1e-3)
    assert feas.top_down(xy, grasp_heights(0.02)[0], yaw) is ap  # L1 re-checks: the very same solution


def test_grasp_at_a_yaw_joint6_cannot_reach(world, tmp_path):
    """Before: move_p at this yaw was NO_SOLUTION (run 20261205-213942). Now L1 turns the wrist by pi."""
    world.settle(0.3)
    cam = world.cameras["overhead"]
    sk = Skills(world.arm, cam, cam.true_pose(), ColorDetector(), poses=poses.load(tmp_path / "p.json"))
    loc = sk.find("red").located
    yaw = np.arctan2(loc.position[1], loc.position[0]) - np.pi / 2 - 3.05
    assert sk.grasp(loc.aim, loc.width, yaw)
    world.settle(0.3)
    assert world.object_pose("red_block")[2, 3] > 0.06


def test_out_of_reach_and_too_low_say_so(feas):
    assert feas.top_down((0.50, 0.0), 0.05, 0.0).reason == "out_of_reach"
    assert feas.top_down((0.30, 0.0), 0.0, 0.0).reason == "too_low"


def test_dumbbell_is_gripped_at_its_narrow_neck(feas):
    """Scissors / pliers: wide ends (rings, handles) and a narrow middle. The grip goes on the neck."""
    pts = flat(lambda x, y: ((abs(x - 0.30) <= 0.01) & (abs(y) <= 0.07)) | ((abs(y) >= 0.05) & (abs(y) <= 0.10) & (abs(x - 0.30) <= 0.05)))
    plan = plan_grasp(pts, {}, feas)
    assert isinstance(plan, list) and plan
    best = plan[0]
    assert abs(best.point[0] - 0.30) < 0.012 and abs(best.point[1]) < 0.03, best.point  # on the neck, near the middle
    assert best.width < 0.03 and best.approach is not None


def test_u_shape_is_gripped_on_one_arm_not_across_the_gap(feas):
    """An open U 10 cm across (pliers handles apart): across both arms is too wide, one arm is not."""
    pts = flat(lambda x, y: (((abs(y) >= 0.03) & (abs(y) <= 0.05)) & (abs(x - 0.30) <= 0.05)) | ((x >= 0.34) & (x <= 0.35) & (abs(y) <= 0.05)))
    plan = plan_grasp(pts, {}, feas)
    assert isinstance(plan, list)
    for c in plan:
        assert c.width <= 0.03, c
        d = np.linalg.norm(pts[:, :2] - c.point[:2], axis=1).min()
        assert d < 0.005, c.point  # on the object, not in the gap


def test_tape_is_gripped_across_its_middle_with_a_clean_hole(feas):
    """A tape ring (6.5 cm across, hole 3.8 cm) whose points leave the hole empty, as the geometry layer gives them:
    the grip goes across the middle (fingers on both walls). Before, the middle was dropped as "in a gap" unless
    stray points sat in the hole (YOLOE masks), and the best grip was a chord ~1 cm off the diameter that slipped
    (real-owner, 2026-12-06)."""
    pts = flat(lambda x, y: (np.hypot(x - 0.25, y + 0.10) <= 0.0325) & (np.hypot(x - 0.25, y + 0.10) >= 0.019), z=0.019)
    plan = plan_grasp(pts, {}, feas)
    assert isinstance(plan, list) and plan
    best = plan[0]
    assert np.linalg.norm(best.point[:2] - [0.25, -0.10]) < 0.003, best.point
    assert best.width == pytest.approx(0.065, abs=0.004)
    # With grasp-network seeds on the wall (tried first after a miss) the ring's middle is still among geometry's.
    class OnTheWall:
        seeds = [(np.array([0.25, -0.074]), np.pi / 2)]

        def order(self, cands):
            return [c for c in cands if c.source == "net"] + [c for c in cands if c.source != "net"]

    plan = plan_grasp(pts, {}, feas, 4, source=lambda p, o: OnTheWall())
    assert any(c.source == "geometry" and np.linalg.norm(c.point[:2] - [0.25, -0.10]) < 0.003 for c in plan), plan


def test_covered_object_is_reported_with_who_covers_it(feas):
    """Covered is per grip: B over the middle of A leaves no grip on A without B on or beside it."""
    a = box(0.30, 0.0, 0.06, 0.06, z=0.01)
    b = box(0.30, 0.0, 0.05, 0.05, z=0.03)
    a = a[(np.abs(a[:, 0] - 0.30) > 0.025) | (np.abs(a[:, 1]) > 0.025)]  # B hides A's middle from the camera
    plan = plan_grasp(a, {"B": b}, feas)
    # Grips across the visible rim have B on them (covered); along it, B is where a finger lands (crowded).
    assert isinstance(plan, Failure) and plan.reason in ("covered", "crowded") and plan.detail["by"] == "B"
    d = plan.to_dict()
    assert d["ok"] is False and "B" in d["error"] and "B" in d["suggestion"]
    # The lower one lying in a U's gap does not cover the U.
    u = flat(lambda x, y: (((abs(y) >= 0.03) & (abs(y) <= 0.045)) & (abs(x - 0.30) <= 0.05)) | ((x >= 0.34) & (x <= 0.35) & (abs(y) <= 0.045)), z=0.02)
    assert isinstance(plan_grasp(u, {"S": box(0.30, 0.0, 0.02, 0.02, z=0.005)}, feas), list)
    # B on one end of a bar: a third of B sits within 1 cm of where the bar shows -> on it, whole bar covered.
    bar = box(0.30, 0.0, 0.02, 0.12, z=0.01)
    on_end = box(0.30, 0.04, 0.03, 0.03, z=0.03)
    plan = plan_grasp(bar[bar[:, 1] < 0.025], {"B": on_end}, feas)
    assert isinstance(plan, Failure) and plan.reason == "covered" and plan.detail["by"] == "B"
    # A taller box 2 cm beside the bar is not on it.
    assert isinstance(plan_grasp(bar, {"C": box(0.34, 0.0, 0.03, 0.03, z=0.05)}, feas), list)


def test_too_wide_and_out_of_reach_failures(feas):
    wide = plan_grasp(box(0.30, 0.0, 0.10, 0.10), {}, feas)
    assert isinstance(wide, Failure) and wide.reason == "too_wide" and wide.detail["width_cm"] > 8.8
    far = plan_grasp(box(0.48, 0.0, 0.03, 0.03), {}, feas)
    assert isinstance(far, Failure) and far.reason == "out_of_reach"
    assert {"reason", "error", "suggestion"} <= set(far.to_dict())


def test_too_flat_for_the_fingertips(feas):
    """Tweezers 3 mm thick: the fingertips stop 5 mm above the table, so it is not a grasp at all."""
    res = plan_grasp(box(0.30, 0.0, 0.12, 0.01, z=0.003), {}, feas)
    assert isinstance(res, Failure) and res.reason == "too_flat" and "3.0" in res.to_dict()["error"]


def test_crowded_fingers_have_nowhere_to_land(feas):
    """A 3 cm block with taller blocks tight on both sides along every direction: no finger room."""
    target = box(0.30, 0.0, 0.03, 0.03)
    ring = flat(lambda x, y: (np.hypot(x - 0.30, y) > 0.025) & (np.hypot(x - 0.30, y) < 0.06), z=0.03)
    plan = plan_grasp(target, {"R": ring}, feas)
    assert isinstance(plan, Failure) and plan.reason == "crowded" and plan.detail["by"] == "R"


def test_placed_object_can_be_picked_up_again(feas):
    """A spot is taken only if it can be gripped again 1 cm either way (perception error), inside the
    0.42 m ring that pick also keeps to. Where the arm cannot reach down, the spot is refused."""
    shape = box(0, 0, 0.06, 0.03)[:, :2]
    xy, ap, _ = plan_place(np.array([[0.415, 0.0], [0.405, 0.0]]), 0.02, 0.0, shape, 0.0, 0.03, {}, feas)
    np.testing.assert_allclose(xy, (0.405, 0.0), atol=1e-9)  # 0.415 + 1 cm is out of the ring: a later pick would refuse it
    for s in (-1, 0, 1):
        assert isinstance(feas.top_down(xy + s * REGRASP_MARGIN * xy / np.hypot(*xy), grasp_heights(0.02)[0], ap.yaw), Approach)
    tall = plan_place(np.array([[0.415, 0.0], [0.30, 0.0]]), 0.15, 0.0, shape, 0.0, 0.03, {}, feas)  # a 15 cm tall top at the edge
    assert isinstance(tall, tuple) and np.allclose(tall[0], (0.30, 0.0))


def test_place_keeps_the_footprint_and_fingers_off_others(feas):
    other = {"B": box(0.30, 0.0, 0.04, 0.04)}
    shape = box(0, 0, 0.03, 0.06)[:, :2]  # 6 cm along y, gripped across its 3 cm (yaw 0: fingers along x)
    xy, _, _ = plan_place(np.array([[0.30, 0.0], [0.30, 0.05], [0.30, 0.10]]), 0.02, 0.0, shape, 0.0, 0.03, other, feas)
    np.testing.assert_allclose(xy, (0.30, 0.10))  # 5 cm off: its 3 cm half-length would reach 1 cm of B
    res = plan_place(np.array([[0.30, 0.0]]), 0.02, 0.0, shape, 0.0, 0.03, other, feas)  # right on B: nothing to offer
    assert isinstance(res, Failure) and res.reason == "no_spot"


def walls(gap, cx=0.30, z=0.05):
    """Two tall 20 cm walls along y, their near faces ``gap`` either side of x = ``cx``."""
    return {"L": box(cx - gap - 0.01, 0.0, 0.02, 0.20, z), "R": box(cx + gap + 0.01, 0.0, 0.02, 0.20, z)}


def test_place_checks_the_release_sweep_at_held_width_plus_1cm(feas):
    """real-owner 2026-12-06: fingers fixed at +3 cm came 0.2 mm off the scissors and the tape was refused though
    it fitted. L1 lets go at the fingers' width + 1 cm and the planner checks that sweep; the object itself still
    keeps 1 cm off everything."""
    shape = box(0, 0, 0.03, 0.06)[:, :2]  # held across its 3 cm (yaw 0: fingers along x)
    spot = np.array([[0.30, 0.0]])
    near = walls(0.0445)  # fingers at +1 cm reach 3.2 cm out, + 1 cm clearance: 4.2 cm
    xy, _, _ = plan_place(spot, 0.02, 0.0, shape, 0.0, 0.03, near, feas)
    assert np.linalg.norm((shape + xy)[:, None] - np.concatenate(list(near.values()))[None, :, :2], axis=2).min() >= 0.01
    res = plan_place(spot, 0.02, 0.0, shape, 0.0, 0.03, walls(0.039), feas)  # the object fits (2.4 cm), no fingers do
    assert isinstance(res, Failure) and res.reason == "tight" and res.detail["can_override"]  # advice (T14), with its risk
    assert res.detail["by"] in "LR" and 0 < res.detail["gap_mm"] < 10
    d = res.to_dict()
    assert "_options" not in d and d["options"][0]["gap_mm"] == res.detail["gap_mm"] and "毫米" in d["error"]
    xy, ap, _ = res.detail["_options"][0]  # what an override takes: a checked release line
    assert isinstance(ap, Approach) and np.allclose(xy, (0.30, 0.0))


def test_carried_object_turns_to_fit_a_gap_along_its_fingers(feas):
    """Carrying, the gripper may turn up to 90 deg (a hand turns to slide its fingers into a slot): a 3 cm square
    between walls 2.6 cm out fits (1.1 cm clear) but no fingers across the gap do; fingers along it do."""
    shape = box(0, 0, 0.03, 0.03)[:, :2]
    near = walls(0.026)
    xy, ap, _ = plan_place(np.array([[0.30, 0.0]]), 0.02, 0.0, shape, 0.0, 0.03, near, feas, j6=0.0)
    assert abs(wrap(ap.yaw)) >= np.radians(60)  # turned (which way and how far: the j6 limit and the walls' grid)
    unturned = plan_place(np.array([[0.30, 0.0]]), 0.02, 0.0, shape, 0.0, 0.03, near, feas)  # θ / θ+π only: fingers across
    assert isinstance(unturned, Failure) and unturned.reason == "tight"  # fits only closer than 1 cm: advice
    W = np.concatenate(list(near.values()))[:, :2]
    t = ap.yaw
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    assert np.linalg.norm((shape @ R.T + xy)[:, None] - W[None], axis=2).min() >= 0.01  # the object turned with it
    h = (0.03 + 0.01) / 2 + 0.012  # held width + 1 cm, FINGER_T
    f = np.mgrid[-h : h + 1e-9 : 0.002, -0.0075 : 0.0075 + 1e-9 : 0.0025].reshape(2, -1).T @ R.T + xy
    assert np.linalg.norm(f[:, None] - W[None], axis=2).min() >= 0.01


def test_a_preferred_spot_that_needs_a_turn_beats_a_later_one_that_does_not(feas):
    """The order of the spots is the caller's preference (the user zone, next to X): turning is tried at a spot
    before moving on, not only once every spot has failed as carried."""
    shape = box(0, 0, 0.03, 0.03)[:, :2]
    xy, ap, spot = plan_place(np.array([[0.30, 0.0], [0.30, 0.15]]), 0.02, 0.0, shape, 0.0, 0.03, walls(0.026), feas, j6=0.0)
    np.testing.assert_allclose(spot, (0.30, 0.0))
    assert abs(wrap(ap.yaw)) >= np.radians(60)


def test_turning_never_eats_the_unturned_search(feas):
    """Review 2026-12-06: 13 headings per spot spent the 40-check budget on 3 spots at the rim (no IK for a 15 cm
    top) and missed a plain spot further down the list. Every spot is tried as carried first."""
    shape = box(0, 0, 0.03, 0.06)[:, :2]
    a = np.radians(np.linspace(-40, 40, 9))
    spots = np.vstack([np.c_[0.415 * np.cos(a), 0.415 * np.sin(a)], [[0.30, 0.0]]])
    xy, ap, spot = plan_place(spots, 0.15, 0.0, shape, 0.0, 0.03, {}, feas, j6=0.0)
    np.testing.assert_allclose(spot, (0.30, 0.0))
    assert abs(wrap(ap.yaw)) < 1e-9  # not turned


def test_grasp_opens_as_wide_as_the_gap_allows(feas):
    """Same for picking: the finger landing spots decide the opening, +3 cm where there is room, narrower only past
    things lower than the object (a taller one may lie on it: clutter-2, the notebook on the box)."""
    bar = box(0.30, 0.0, 0.03, 0.12, z=0.03)  # 12 cm along y: gripped across x only; fingertips 1.5 cm down
    assert all(c.open_w == pytest.approx(c.width + 0.03) for c in plan_grasp(bar, {}, feas))
    low = walls(0.0325, z=0.025)  # an open finger reaches <= 0.032 m out at +1 cm, >= 0.035 m at +2 cm (width 2.6-3 cm)
    plan = plan_grasp(bar, low, feas)
    assert isinstance(plan, list) and plan[0].open_w == pytest.approx(plan[0].width + 0.01)
    plan = plan_grasp(bar, walls(0.0325, z=0.05), feas)  # taller than the bar: as with a fixed +3 cm
    assert isinstance(plan, Failure) and plan.reason == "crowded"
    plan = plan_grasp(bar, walls(0.025, z=0.025), feas)  # no room even at +1 cm
    assert isinstance(plan, Failure) and plan.reason == "crowded"


def test_candidates_are_ranked_and_feasible(feas):
    pts = box(0.30, 0.05, 0.08, 0.02)
    plan = plan_grasp(pts, {}, feas)
    assert all(isinstance(c, GraspCandidate) and isinstance(c.approach, Approach) for c in plan)
    assert [c.score for c in plan] == sorted(c.score for c in plan)
    assert abs(np.cos(plan[0].yaw)) < 0.3  # closes across the 2 cm side (along x... the bar's short axis is x)
    assert not isinstance(feas.top_down((0.30, 0.05), 0.03, 0.0), Infeasible)


def _clutter(seed):
    """Clutter scene, parked arm, ground-truth segmentation; points per object name (tests only)."""
    from ddc.backend import open_rig
    from ddc.planning import track_points
    from ddc.world import Segment, WorldModel, appearance, segment_of

    rig = open_rig("sim", scene="clutter", seed=seed)
    rig.world.settle(0.3)
    sk = Skills(rig.arm, rig.cameras["overhead"], rig.T_base_overhead(), None, poses=poses.load(include_sim_handover=True))
    sk.go_pose("park")
    frame, masks, names = rig.cameras["overhead"].read_segmented(names=True)
    T = rig.cameras["overhead"].true_pose()
    wm = WorldModel()
    segs, kept = [], []
    for m, n in zip(masks, names):
        s = segment_of(frame, T, m, name=n, with_crop=False)
        if s is not None:
            segs.append(s)
            kept.append(n)
    ids = wm.observe(segs, "gt", frame=frame)
    pts = {n: track_points(wm.get(k), frame, T, wm.frame_seq) for n, k in zip(kept, ids)}
    return rig, sk, pts


def test_clutter_seed2_covered_only_what_lies_under_something():
    """Review of 2026-12-05: the banana was "under the can" (172 can points in its convex outline, none on the
    banana) and the red tape "under the cup" with no contact. Judged on the object's own cells now."""
    rig, sk, pts = _clutter(2)
    try:
        def verdict(name):
            return plan_grasp(pts[name], {k: v for k, v in pts.items() if k != name}, sk.feas, 1)

        for name in ("banana", "red_tape"):
            v = verdict(name)
            assert not (isinstance(v, Failure) and v.reason == "covered"), (name, v)
        assert isinstance(verdict("tweezers"), Failure)  # under the cable and the red tape (and 3 mm thin anyway)
        v = verdict("rdk_x5_box")  # the notebook lies on it: no grip, and it is named
        assert isinstance(v, Failure) and v.reason in ("covered", "crowded") and v.detail["by"] == "notebook"

        class Reach:  # reach never decides: no grip on the box at all (a +1 cm opening once gripped it under the notebook)
            ws = sk.feas.ws

            def top_down(self, xy, *a, **k):
                return Approach((float(xy[0]), float(xy[1])), 0.0, np.zeros(6), np.zeros(6))

        v = plan_grasp(pts["rdk_x5_box"], {k: q for k, q in pts.items() if k != "rdk_x5_box"}, Reach(), 50)
        assert isinstance(v, Failure) and v.detail["by"] == "notebook"
    finally:
        rig.close()



BLOCK = np.mgrid[-0.02:0.021:0.004, -0.02:0.021:0.004].reshape(2, -1).T  # a 4 cm block's outline around its grip


def open_box_cloud(inner=(0.09, 0.09), depth=0.04, wall=0.005, c=(0.30, 0.0), floor=0.005, hide_near=False):
    """Top-down points of an open box: wall tops at ``depth``, the floor at ``floor`` (None: not seen, a floor thin
    enough to pass for the table); ``hide_near``: the floor's half towards the camera (+x) hidden by the near wall."""
    g = np.mgrid[-inner[0] / 2 - wall : inner[0] / 2 + wall + 1e-9 : 0.003, -inner[1] / 2 - wall : inner[1] / 2 + wall + 1e-9 : 0.003].reshape(2, -1).T
    wall_pt = (np.abs(g[:, 0]) > inner[0] / 2) | (np.abs(g[:, 1]) > inner[1] / 2)
    keep = wall_pt | ((floor is not None) & ~(hide_near & (g[:, 0] > 0)))
    z = np.where(wall_pt, depth, floor if floor is not None else 0.0)
    return np.column_stack([g[keep] + c, z[keep]])


def into(pts, feas, others=None, grip_z=0.04, shape=BLOCK, table=None, j6=0.0):
    from ddc.planning import plan_into

    return plan_into(pts, grip_z, 0.0, shape, 0.0, 0.04, others or {}, feas, j6=j6, table=table)


def test_into_aims_at_the_opening_from_the_box_outline(feas):
    """Review 12-06: the rim was the 95th percentile height, so a lid standing on one edge became "the rim", the real
    rim "inside", and the aim went to the far corner; a deep box's hidden near floor read as 盒口太小. Now the opening is
    the outline less its walls; what stands in it is in the way."""
    from ddc.planning import INTO_DROP_M

    res = into(open_box_cloud(), feas)  # plain 9 cm box: over its centre, bottom over the rim
    assert not isinstance(res, Failure), res
    np.testing.assert_allclose(res[0], (0.30, 0.0), atol=0.01)
    assert res[2] == pytest.approx(0.04 + 0.04 + INTO_DROP_M)
    box = open_box_cloud(inner=(0.14, 0.15))
    ly = np.arange(-0.08, 0.0801, 0.003)
    lid = np.array([(0.30 + 0.075 - 0.002, y, z) for y in ly for z in np.arange(0.0, 0.081, 0.005)])  # 8 cm lid up on +x
    res = into(np.vstack([box, lid]), feas)
    assert not isinstance(res, Failure) and np.linalg.norm(res[0] - (0.30, 0.0)) < 0.015, res
    assert res[2] == pytest.approx(0.04 + 0.04 + INTO_DROP_M)  # its rim, not the lid's top
    s = np.linspace(0, 1, 25)  # a ruler leaning from the floor at x -4 cm onto the -x wall, up past the rim
    ruler = np.array([(0.30 - 0.04 - 0.03 * u, y, 0.005 + 0.065 * u) for u in s for y in np.arange(-0.06, -0.029, 0.003)])
    res = into(np.vstack([box, ruler]), feas)
    assert not isinstance(res, Failure), res
    assert np.linalg.norm(ruler[:, :2] - res[0], axis=1).min() >= 0.02 + 0.01 - 1e-6  # the block's half + clearance
    deep = open_box_cloud(inner=(0.10, 0.10), depth=0.08, hide_near=True)  # near half of the floor hidden
    res = into(deep, feas, grip_z=0.01)
    assert not isinstance(res, Failure) and np.linalg.norm(res[0] - (0.30, 0.0)) < 0.01, res
    floor = np.column_stack([np.mgrid[0.26:0.341:0.003, -0.04:0.041:0.003].reshape(2, -1).T, np.zeros(28 * 27)])
    assert not isinstance(into(open_box_cloud(floor=None), feas, table=floor), Failure)  # floor dropped as table: still open
    # Real arm 12-06 (an 8 x 3 cm keycap holder into the empty 15 x 10 cm white box): the opening's widest room runs 5 cm
    # along the box; argmax took its end, 2.5 cm off centre, and the object hit the short wall: 盒口太小. Now its middle.
    long = np.mgrid[-0.04:0.0401:0.004, -0.015:0.0151:0.004].reshape(2, -1).T
    res = into(open_box_cloud(inner=(0.14, 0.09)), feas, shape=long, grip_z=0.01)
    assert not isinstance(res, Failure) and np.linalg.norm(res[0] - (0.30, 0.0)) < 0.006, res


def test_into_refusals(feas):
    assert into(open_box_cloud(inner=(0.045, 0.045)), feas).reason == "opening_small"
    inside = np.column_stack([BLOCK * 1.2 + (0.30, 0.0), np.full(len(BLOCK), 0.03)])
    assert into(open_box_cloud(), feas, {"X": inside}).reason == "container_full"
    assert into(open_box_cloud(depth=0.12), feas).reason == "box_too_high"  # not 盒口太小
    closed = open_box_cloud(floor=0.04)  # a lid on: flat at the rim
    assert into(closed, feas).reason == "not_open"
    tray = open_box_cloud()
    tray = tray[~((tray[:, 1] < -0.045) & (tray[:, 2] > 0.01))]  # no wall on -y: the floor runs to the edge
    tray = np.vstack([tray, np.column_stack([np.arange(0.25, 0.35, 0.003), np.full(34, -0.05), np.full(34, 0.005)])])
    assert into(tray, feas).reason == "not_open"
    # No depth inside the walls at all (the floor's pixels unread, or a white lid saturated) and no table seen there:
    # the opening is unseen, never assumed open (a lid read in full is not_open, ``closed`` above).
    sparse = open_box_cloud(floor=None)
    sparse = np.vstack([sparse, [(0.30, 0.0, 0.04), (0.31, 0.01, 0.04), (0.29, -0.01, 0.04)]])  # a few lid points
    res = into(sparse, feas, table=np.zeros((0, 3)))
    assert res.reason == "opening_unseen" and "看不清盒口" in res.to_dict()["error"] and "_geom" not in res.to_dict()
    assert res.detail["_geom"]["inner"] < 10  # the run log says why
    # Something standing over the rim where the fingers open, not where the object goes: its own reason.
    box = open_box_cloud(inner=(0.09, 0.15))
    posts = np.array([(0.30 + sx * 0.042, y, 0.13) for sx in (-1, 1) for y in np.arange(-0.06, 0.061, 0.003)])
    assert into(np.vstack([box, posts]), feas, j6=None).reason == "fingers_hit_rim"


def test_catalog_container_is_never_closed(feas):
    """Owner 12-06 「你能不能定义一下，盒子不可能是盖着的」: the white box (2.3 cm rim, 9.5 x 12.2 cm, run 20261206-205911
    u002) seen slanted read 不是开着口的容器（顶上是平的）: its far inner walls and the depth's smear put over half the
    inner points near rim height, and rim-height points 1.9 cm in made the walls that thick. A catalog container skips the
    lid test, its own points in the wall band are walls, not contents; a wall's top is capped at 1 cm; a 3.9 x 6.0 cm
    object goes in."""
    from ddc.planning import WALL_T_MAX_M

    box = open_box_cloud(inner=(0.085, 0.112), depth=0.023, floor=0.003)
    xy = box[:, :2] - (0.30, 0.0)
    # The inner walls and the depth's smear on white plastic: the floor within 2 cm of the walls reads 1.6-2.2 cm high.
    near = np.minimum(0.0425 - np.abs(xy[:, 0]), 0.056 - np.abs(xy[:, 1]))
    smear = (box[:, 2] < 0.01) & (near < 0.02)
    box[smear, 2] = 0.022 - 0.006 * near[smear] / 0.02
    held = np.mgrid[-0.0195:0.0196:0.004, -0.03:0.0301:0.004].reshape(2, -1).T
    assert isinstance(into(box, feas, shape=held, grip_z=0.02), Failure)  # not known to be a box: refused (the real frame: not_open, below)
    res = plan_into(box, 0.02, 0.0, held, 0.0, 0.04, {}, feas, j6=0.0, container=True)
    assert not isinstance(res, Failure), res
    # The real checks stay: too small, full.
    assert plan_into(open_box_cloud(inner=(0.045, 0.045), depth=0.023), 0.02, 0.0, held, 0.0, 0.04, {}, feas, j6=0.0,
                     container=True).reason == "opening_small"
    inside = np.column_stack([BLOCK * 1.6 + (0.30, 0.0), np.full(len(BLOCK), 0.02)])
    assert plan_into(open_box_cloud(depth=0.023), 0.02, 0.0, held, 0.0, 0.04, {"X": inside}, feas, j6=0.0,
                     container=True).reason == "container_full"
    assert WALL_T_MAX_M <= 0.01


def test_into_real_wrist_frame_of_the_empty_white_box(feas):
    """Real wrist frame 12-06 20:30 (tests/data/real-wrist-look-1206): the empty white box, ~3 cm over the table, read
    not_open (rim 2.0, walls 1.5 cm) and, past that, 盒口太小 (room 2.9 cm). As a catalog container: it goes in."""
    import json
    from pathlib import Path

    import cv2

    from ddc.interfaces import CameraIntrinsics, RGBDFrame
    from ddc.planning import mask_points

    d = Path(__file__).parent / "data" / "real-wrist-look-1206"
    meta = json.loads((d / "meta.json").read_text())
    k = meta["K"]
    rgb = cv2.imread(str(d / "rgb.jpg"))
    depth = cv2.imread(str(d / "depth.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
    frame = RGBDFrame(rgb[..., ::-1].copy(), depth, CameraIntrinsics(int(k[0]), int(k[1]), *k[2:]), 0.0)
    T = np.array(meta["T_base_flange"]) @ np.array(meta["T_flange_wrist"])
    hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)
    _, lab, st, _ = cv2.connectedComponentsWithStats(((hsv[..., 1] < 50) & (hsv[..., 2] > 150)).astype(np.uint8))
    mask = lab == 1 + np.argmax(st[1:, 4])  # the box: the biggest white blob
    pts, table = mask_points(mask, frame, T), mask_points(mask, frame, T, table=True)
    held = np.mgrid[-0.0195:0.0196:0.004, -0.03:0.0301:0.004].reshape(2, -1).T

    def plan(**kw):
        return plan_into(pts, 0.02, 0.0, held, 0.0, 0.04, {}, feas, j6=0.0, table=table, **kw)

    assert plan().reason == "not_open"
    res = plan(container=True)
    assert not isinstance(res, Failure), res


def test_reach_env_parsed_and_validated(monkeypatch):
    """DDC_REACH_M / DDC_TRANSIT_Z set Workspace (owner 12-06: widen the safe area); out of range is an error."""
    ws = Workspace()
    assert (ws.r_max, ws.transit_z) == (0.50, 0.10)  # the board's widened standard is the default since T14
    assert ws.widened().r_max == 0.60  # override: past the advice, IK decides
    monkeypatch.setenv("DDC_REACH_M", "0.42")
    monkeypatch.setenv("DDC_TRANSIT_Z", "0.14")
    ws = Workspace()
    assert (ws.r_max, ws.transit_z) == (0.42, 0.14)
    for name, bad in (("DDC_REACH_M", "0.29"), ("DDC_REACH_M", "0.61"), ("DDC_TRANSIT_Z", "0.05"), ("DDC_TRANSIT_Z", "0.26")):
        monkeypatch.setenv(name, bad)
        with pytest.raises(ValueError, match=name):
            Workspace()
        monkeypatch.setenv(name, "0.50" if name == "DDC_REACH_M" else "0.10")


def test_max_radius_env_must_not_be_inside_the_reach():
    import os
    import subprocess
    import sys

    def run(**env):
        return subprocess.run([sys.executable, "-c", "from ddc import ros_backend as r; print(r.MAX_RADIUS)"],
                              env={**os.environ, **env}, capture_output=True, text=True)

    assert run().stdout.strip() == "0.58"
    assert run(DDC_REACH_M="0.50", DDC_MAX_RADIUS="0.58").stdout.strip() == "0.58"
    bad = run(DDC_REACH_M="0.50", DDC_MAX_RADIUS="0.45")
    assert bad.returncode != 0 and "DDC_MAX_RADIUS" in bad.stderr


def test_place_at_047_plans_with_the_board_reach(world):
    """The board's widened envelope (r_max 0.50, transit 0.10, the default since T14): a spot at r 0.47 is placeable;
    the old 0.42 ring calls it out_of_reach, and widened (override) plans it again."""
    shape = box(0, 0, 0.06, 0.03)[:, :2]
    spot = np.array([[0.47, 0.0]])
    old = Workspace(r_max=0.42, transit_z=0.14)
    far = plan_place(spot, 0.02, 0.0, shape, 0.0, 0.03, {}, Feasibility(world.arm.fk, old))
    assert isinstance(far, Failure) and far.reason == "out_of_reach"
    for ws in (Workspace(), Workspace(r_max=0.42).widened()):  # (at transit 0.14 there is no IK out there: physical)
        res = plan_place(spot, 0.02, 0.0, shape, 0.0, 0.03, {}, Feasibility(world.arm.fk, ws))
        assert isinstance(res, tuple) and np.allclose(res[0], (0.47, 0.0)), res


@pytest.mark.parametrize("table", [-0.002, 0.002])
def test_flat_pliers_grasp_and_a_card_is_refused_on_the_measured_table(feas, table):
    """Owner 12-06 「去改吧」: with the table measured (robot.TABLE_PLANE) the fingertip floor is 0.5 mm over it, so
    5.6 mm flat pliers are a grasp (refused too_flat at 5 mm over an assumed z = 0, real 12-06 u005) and only things
    under ~1.5 mm are too flat; a 1 mm card still is."""
    from ddc.skills import FINGERTIP_BELOW_TCP

    robot.TABLE_PLANE = np.array([0.0, 0.0, table])
    pliers = plan_grasp(box(0.30, 0.0, 0.12, 0.02, z=table + 0.0056), {}, feas)
    assert not isinstance(pliers, Failure), pliers
    c = pliers[0]
    assert grasp_heights(c.point[2], c.point[:2])[0] - FINGERTIP_BELOW_TCP == pytest.approx(table + 0.0028, abs=5e-4)
    card = plan_grasp(box(0.30, 0.0, 0.085, 0.054, z=table + 0.001), {}, feas)
    assert isinstance(card, Failure) and card.reason == "too_flat"
    assert "1.0 毫米" in card.to_dict()["error"] and "0.5 毫米" in card.to_dict()["error"]
    assert not isinstance(plan_grasp(box(0.30, 0.0, 0.085, 0.02, z=table + 0.0018), {}, feas), Failure)  # 1.8 mm: still a grasp
