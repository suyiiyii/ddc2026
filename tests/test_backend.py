import numpy as np
import pytest

from ddc import calib
from ddc.backend import _mode, open_rig
from ddc.drawers import DrawerBox, Inventory


def test_sim_rig_and_overhead_fallback(tmp_path):
    rig = open_rig("sim")
    try:
        assert set(rig.cameras) == {"overhead", "wrist"}
        missing = tmp_path / "none.json"
        np.testing.assert_allclose(rig.T_base_overhead(missing), rig.cameras["overhead"].true_pose())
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
