import numpy as np
import pytest

from ddc import calib
from ddc.backend import _mode, open_rig
from ddc.drawers import DrawerBox, Inventory
from ddc.geometry import rotation_error


def test_sim_rig_calibrates_overhead_instead_of_reading_truth(tmp_path):
    rig = open_rig("sim")
    try:
        assert set(rig.cameras) == {"overhead", "wrist"}
        T, truth = rig.T_base_overhead(), rig.cameras["overhead"].true_pose()
        assert not np.array_equal(T, truth)  # from the board-in-gripper calibration, not the true pose
        assert np.linalg.norm(T[:3, 3] - truth[:3, 3]) < 0.003 and rotation_error(T[:3, :3], truth[:3, :3]) < np.radians(0.5)
        assert rig.T_base_overhead() is T  # once per rig
        with pytest.raises(FileNotFoundError):
            rig.T_base_overhead(tmp_path / "none.json")
        p = tmp_path / "h.json"
        calib.save(p, T_base_overhead=np.eye(4))
        np.testing.assert_array_equal(rig.T_base_overhead(p), np.eye(4))
    finally:
        rig.close()


def test_detailed_tool_scene_is_opt_in():
    default = open_rig("sim")
    tools = open_rig("sim", scene="tools")
    try:
        assert {obj.name for obj in default.world.cfg.objects} == {
            "red_block", "blue_cylinder", "green_block", "yellow_block"
        }
        expected = {
            "needle_nose_pliers", "diagonal_cutters", "red_tape", "black_tape",
            "solder_spool", "tweezers", "perfboard",
        }
        assert {obj.name for obj in tools.world.cfg.objects} == expected
        assert tools.world.model.body("needle_nose_pliers").id >= 0
        assert tools.world.model.geom("red_tape_part8").id >= 0  # segmented hollow ring
        assert len(tools.world.cfg.objects[-1].parts) > 30  # board edge plus visible hole pattern
    finally:
        tools.close()
        default.close()


def test_tool_scene_rejects_incompatible_modes():
    with pytest.raises(ValueError):
        open_rig("sim", drawers=True, scene="tools")
    with pytest.raises(ValueError):
        open_rig("real", scene="tools")


def test_drawer_sim_populates_inventory_with_pickable_blocks(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    inventory = Inventory()
    inventory.put("r1c1", "红色方块")
    inventory.put("r1c3", "黄色方块")

    rig = open_rig("sim", drawers=True)
    try:
        objects = {obj.name: obj for obj in rig.world.cfg.objects}
        assert set(objects) == {"drawer_item_r1c1", "drawer_item_r1c3"}
        box = DrawerBox()
        red = objects["drawer_item_r1c1"]
        assert red.size == (0.015, 0.015, 0.015)
        assert red.rgba == (0.85, 0.15, 0.15, 1.0)
        np.testing.assert_allclose(red.xy, (box.x_front + box.max_pull - 0.07, box.center_y(1)))
        assert red.z == box.floor_z(1)
        assert rig.world.model.body("drawer_item_r1c1").id >= 0
    finally:
        rig.close()


def test_mode_parsing_and_bad_backend():
    assert _mode("1280x800@30") == (1280, 800, 30)
    with pytest.raises(ValueError):
        open_rig("gazebo")


def test_sim_overhead_is_the_venue_mount_and_configurable(monkeypatch):
    from ddc.geometry import invert, transform_points

    rig = open_rig("sim")
    try:
        T = rig.cameras["overhead"].true_pose()
        assert abs(T[2, 3] - 0.339) < 1e-6  # 33.9 cm above the desk
        axis = T[:3, 2]  # OpenCV +z = optical axis
        assert abs(np.degrees(np.arccos(-axis[2])) - 47.1) < 0.01 and axis[0] < 0  # tilted back toward the arm
        u, v = rig.cameras["overhead"].intrinsics().project(transform_points(invert(T), np.zeros(3)))[0]
        assert abs(u - 639.5) < 1 and v < 360  # arm base at the top centre, people at the bottom edge
        # place(我的…) grids along image right / down (Agent._grid): still base +y / +x, as with the old mount
        assert np.allclose(T[:3, 0], (0, 1, 0), atol=1e-6) and T[0, 1] > 0.5 and abs(T[1, 1]) < 1e-6
    finally:
        rig.close()
    monkeypatch.setenv("DDC_SIM_OVERHEAD", "0.6,0.4,40")
    rig = open_rig("sim")
    try:
        assert np.allclose(rig.cameras["overhead"].true_pose()[:3, 3], (0.6, 0.0, 0.4))
    finally:
        rig.close()


def test_drawer_scene_overhead_sees_the_table(tmp_path, monkeypatch):
    """The venue mount sits behind the cabinet: the drawer demo keeps the high mount so the table stays in view."""
    from ddc.geometry import transform_points

    monkeypatch.chdir(tmp_path)
    rig = open_rig("sim", drawers=True)
    try:
        cam = rig.cameras["overhead"]
        f = cam.read()
        vs, us = np.nonzero(f.depth_m > 0)
        z = transform_points(cam.true_pose(), f.intrinsics.deproject(us, vs, f.depth_m[vs, us]))[:, 2]
        assert (np.abs(z) < 0.01).sum() / f.depth_m.size > 0.3  # table top, not the cabinet front
    finally:
        rig.close()
