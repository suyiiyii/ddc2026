"""Orbbec Gemini 335 / 305 via pyorbbecsdk2, implementing ``ddc.interfaces.Camera``.

Colour in RGB at the requested mode; depth aligned to colour with the SDK's software ``AlignFilter``
(works on both models, no hardware-D2C profile matching), so ``depth_m`` shares the colour
intrinsics. Intrinsics and distortion come from the factory calibration of the active colour profile.

Untested against a device until on site: check with ``python -m ddc.selfcheck`` first.
"""

from __future__ import annotations

import time

import numpy as np

from ..interfaces import CameraIntrinsics, RGBDFrame


def depth_to_metres(raw: np.ndarray, depth_scale_mm: float, min_m: float, max_m: float) -> np.ndarray:
    """uint16 depth units -> float32 metres, out-of-range readings set to 0 (invalid)."""
    d = raw.astype(np.float32) * np.float32(depth_scale_mm / 1000.0)
    d[(d < min_m) | (d > max_m)] = 0.0
    return d


def intrinsics_from_ob(intr, dist=None) -> CameraIntrinsics:
    coeffs = () if dist is None else (dist.k1, dist.k2, dist.p1, dist.p2, dist.k3)
    if coeffs and not any(coeffs):
        coeffs = ()
    return CameraIntrinsics(int(intr.width), int(intr.height), float(intr.fx), float(intr.fy), float(intr.cx), float(intr.cy), tuple(float(c) for c in coeffs))


class OrbbecCamera:
    def __init__(
        self,
        name: str,
        serial: str | None = None,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        min_depth: float = 0.1,
        max_depth: float = 3.0,
    ):
        import pyorbbecsdk as ob

        self._ob = ob
        self.name = name
        self.min_depth, self.max_depth = min_depth, max_depth
        devices = ob.Context().query_devices()
        if devices.get_count() == 0:
            raise RuntimeError("no Orbbec camera found (USB 3 port? udev rules installed?)")
        device = devices.get_device_by_serial_number(serial) if serial else devices.get_device_by_index(0)
        self._pipe = ob.Pipeline(device)
        cfg = ob.Config()
        colour_profiles = self._pipe.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR)
        try:
            colour = colour_profiles.get_video_stream_profile(width, height, ob.OBFormat.RGB, fps)
        except Exception as e:  # noqa: BLE001 - SDK raises a generic OBError
            raise RuntimeError(f"{name}: no RGB {width}x{height}@{fps} colour mode") from e
        cfg.enable_stream(colour)
        cfg.enable_stream(self._pipe.get_stream_profile_list(ob.OBSensorType.DEPTH_SENSOR).get_default_video_stream_profile())
        cfg.set_frame_aggregate_output_mode(ob.OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)
        self._align = ob.AlignFilter(align_to_stream=ob.OBStreamType.COLOR_STREAM)
        self._pipe.start(cfg)
        self._intr = intrinsics_from_ob(colour.get_intrinsic(), colour.get_distortion())

    def intrinsics(self) -> CameraIntrinsics:
        return self._intr

    def read(self, timeout_ms: int = 1000, retries: int = 5) -> RGBDFrame:
        for _ in range(retries):
            frames = self._pipe.wait_for_frames(timeout_ms)
            if not frames:
                continue
            frames = self._align.process(frames)
            if not frames:
                continue
            frames = frames.as_frame_set()
            c, d = frames.get_color_frame(), frames.get_depth_frame()
            if not c or not d:
                continue
            h, w = c.get_height(), c.get_width()
            rgb = np.asanyarray(c.get_data()).reshape(h, w, 3).copy()
            raw = np.frombuffer(d.get_data(), dtype=np.uint16).reshape(d.get_height(), d.get_width())
            depth = depth_to_metres(raw, d.get_depth_scale(), self.min_depth, self.max_depth)
            return RGBDFrame(rgb=rgb, depth_m=depth, intrinsics=self._intr, timestamp=time.time())
        raise RuntimeError(f"{self.name}: no aligned colour+depth frame")

    def close(self) -> None:
        self._pipe.stop()
