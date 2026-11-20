"""Orbbec wrapper without a device: data conversion, and that every SDK name we call exists in the
pinned pyorbbecsdk2 (installed with --no-deps; skipped when absent)."""

from types import SimpleNamespace

import numpy as np
import pytest

from ddc.real.camera import depth_to_metres, intrinsics_from_ob


def test_depth_to_metres_scales_and_masks():
    raw = np.array([[0, 50, 500], [2999, 3001, 65535]], np.uint16)
    d = depth_to_metres(raw, depth_scale_mm=1.0, min_m=0.1, max_m=3.0)
    assert d.dtype == np.float32
    np.testing.assert_allclose(d, [[0, 0, 0.5], [2.999, 0, 0]], atol=1e-6)
    # Gemini 330 series can report in 0.1 mm units in high-precision mode.
    np.testing.assert_allclose(depth_to_metres(np.array([5000], np.uint16), 0.1, 0.1, 3.0), [0.5], atol=1e-6)


def test_intrinsics_from_ob():
    intr = SimpleNamespace(width=1280, height=720, fx=690.1, fy=690.2, cx=640.5, cy=360.5)
    dist = SimpleNamespace(k1=0.1, k2=-0.05, p1=0.001, p2=0.002, k3=0.01)
    ci = intrinsics_from_ob(intr, dist)
    assert (ci.width, ci.height, ci.fx, ci.cy) == (1280, 720, 690.1, 360.5)
    assert ci.dist == (0.1, -0.05, 0.001, 0.002, 0.01)
    assert intrinsics_from_ob(intr, SimpleNamespace(k1=0, k2=0, p1=0, p2=0, k3=0)).dist == ()


def test_sdk_api_names_exist():
    ob = pytest.importorskip("pyorbbecsdk")
    used = {
        "Context": ["query_devices"],
        "DeviceList": ["get_count", "get_device_by_serial_number", "get_device_by_index"],
        "Pipeline": ["get_stream_profile_list", "start", "stop", "wait_for_frames"],
        "Config": ["enable_stream", "set_frame_aggregate_output_mode"],
        "StreamProfileList": ["get_video_stream_profile", "get_default_video_stream_profile"],
        "VideoStreamProfile": ["get_intrinsic", "get_distortion"],
        "AlignFilter": ["process"],
        "Frame": ["as_frame_set"],
        "FrameSet": ["get_color_frame", "get_depth_frame"],
        "DepthFrame": ["get_depth_scale", "get_data", "get_height", "get_width"],
    }
    missing = [f"{c}.{m}" for c, ms in used.items() for m in ms if not hasattr(getattr(ob, c, None), m)]
    assert not missing
    assert ob.OBSensorType.COLOR_SENSOR and ob.OBFormat.RGB and ob.OBStreamType.COLOR_STREAM
    assert ob.OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE is not None
