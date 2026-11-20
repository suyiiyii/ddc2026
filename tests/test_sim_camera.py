"""Camera geometry must be self-consistent: intrinsics + pose + depth must turn a pixel back into the
right 3D point, or every downstream position will be off."""

import numpy as np
import pytest

from ddc.geometry import invert, transform_points


def object_top_center(world, name):
    T = world.object_pose(name)
    obj = next(o for o in world.cfg.objects if o.name == name)
    return T[:3, 3] + np.array([0.0, 0.0, obj.half_height])


@pytest.mark.parametrize("name", ["red_block", "blue_cylinder", "green_block", "yellow_block"])
def test_overhead_pixel_depth_roundtrip(world, name):
    world.settle(0.2)
    cam = world.cameras["overhead"]
    frame = cam.read()
    T_base_cam = cam.true_pose()
    p_base = object_top_center(world, name)
    p_cam = transform_points(invert(T_base_cam), p_base)
    u, v = frame.intrinsics.project(p_cam)[0]
    ui, vi = int(round(u)), int(round(v))
    assert 0 <= ui < frame.intrinsics.width and 0 <= vi < frame.intrinsics.height

    # The pixel shows the object's colour (dominant channel matches the object's rgba).
    obj = next(o for o in world.cfg.objects if o.name == name)
    patch = frame.rgb[vi - 1 : vi + 2, ui - 1 : ui + 2].reshape(-1, 3).mean(0)
    assert np.argmax(patch) == np.argmax(obj.rgba[:3])

    # Depth at that pixel deprojects back to the object's top face.
    z = float(np.median(frame.depth_m[vi - 1 : vi + 2, ui - 1 : ui + 2]))
    assert abs(z - p_cam[2]) < 3e-3
    back = transform_points(T_base_cam, frame.intrinsics.deproject(u, v, z))
    assert np.linalg.norm(back - p_base) < 4e-3


def test_depth_invalid_outside_range(world):
    frame = world.cameras["overhead"].read()
    assert frame.depth_m.dtype == np.float32
    valid = frame.depth_m[frame.depth_m > 0]
    assert valid.min() >= 0.10 and valid.max() <= 3.0


def test_wrist_camera_sees_object_below_gripper(world):
    from ddc import robot
    from ddc.geometry import make_transform, top_down_rotation

    p = object_top_center(world, "red_block")
    T = make_transform(top_down_rotation(0.0), p + [0, 0, 0.15]) @ invert(robot.T_FLANGE_TCP)
    assert world.arm.move_p(T)
    cam = world.cameras["wrist"]
    frame = cam.read()
    p_cam = transform_points(invert(cam.true_pose()), p)
    assert p_cam[2] > 0  # in front of the camera
    u, v = frame.intrinsics.project(p_cam)[0]
    assert 0 <= u < frame.intrinsics.width and 0 <= v < frame.intrinsics.height
    ui, vi = int(round(u)), int(round(v))
    z = float(np.median(frame.depth_m[vi - 1 : vi + 2, ui - 1 : ui + 2]))
    assert abs(z - p_cam[2]) < 3e-3
