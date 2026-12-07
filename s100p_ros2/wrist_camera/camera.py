"""Start the official ROS 2 driver for a USB Gemini 305, pinned to its serial."""
import argparse
import os
from pathlib import Path
import time


def cameras():
    found = []
    for path in Path("/sys/bus/usb/devices").iterdir():
        try:
            vendor = (path / "idVendor").read_text().strip()
            pid = (path / "idProduct").read_text().strip()
            if vendor == "2bc5" and pid in {"0840", "0841"}:
                found.append((path / "serial").read_text().strip())
        except FileNotFoundError:
            continue
    return [serial for serial in found if serial]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", help="Select a specific Gemini 305")
    parser.add_argument("--wait", type=float, default=5, help="Seconds to wait for USB enumeration")
    args = parser.parse_args()
    deadline = time.monotonic() + args.wait
    while True:
        available = cameras()
        matches = [s for s in available if args.serial is None or s == args.serial]
        if len(matches) == 1:
            break
        if len(matches) > 1:
            parser.exit(2, "Multiple Gemini 305 cameras; supply --serial\n")
        if time.monotonic() >= deadline:
            parser.exit(1, "Gemini 305 not enumerated on USB (2bc5:0840/0841)\n")
        time.sleep(0.5)
    print("Gemini 305 serial:", matches[0], flush=True)
    os.execvp("ros2", ["ros2", "launch", "orbbec_camera", "gemini_301_series.launch.py",
                       "camera_name:=wrist", "serial_number:=" + matches[0],
                       "enable_color:=true", "enable_depth:=true", "enable_point_cloud:=false",
                       "enable_frame_sync:=true", "enable_depth_scale:=true",
                       "depth_registration:=true", "align_target_stream:=COLOR",
                       "ae_reference_stream:=color"])  # meter auto-exposure on colour, not depth/IR (owner-approved 2026-12-06: wrist frames were over-exposed)
