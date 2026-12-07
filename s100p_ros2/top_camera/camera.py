"""Start the official ROS 2 driver for a fixed overhead USB Gemini 335, pinned to its serial."""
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
            if vendor == "2bc5" and pid in {"0800", "0801", "0803", "0804", "0805", "080b", "080c"}:
                found.append((path / "serial").read_text().strip())
        except FileNotFoundError:
            continue
    return [serial for serial in found if serial]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", help="Select a specific Gemini 335 (e.g. CP0T9630016G)")
    parser.add_argument("--camera-name", default="top", help="ROS 2 namespace / camera name")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--wait", type=float, default=5, help="Seconds to wait for USB enumeration")
    args = parser.parse_args()
    deadline = time.monotonic() + args.wait
    while True:
        available = cameras()
        matches = [s for s in available if args.serial is None or s == args.serial]
        if len(matches) == 1:
            break
        if len(matches) > 1:
            parser.exit(2, f"Multiple Gemini 33x cameras ({matches}); supply --serial\n")
        if time.monotonic() >= deadline:
            parser.exit(1, "Gemini 335 not enumerated on USB (2bc5:0800)\n")
        time.sleep(0.5)
    print("Gemini 335 serial:", matches[0], flush=True)
    os.execvp("ros2", [
        "ros2", "launch", "orbbec_camera", "gemini_330_series.launch.py",
        f"camera_name:={args.camera_name}",
        f"serial_number:={matches[0]}",
        "enable_color:=true", "enable_depth:=true", "enable_point_cloud:=false",
        "enable_frame_sync:=true", "enable_depth_scale:=true",
        "depth_registration:=true", "align_target_stream:=COLOR",
        f"color_width:={args.width}", f"color_height:={args.height}", f"color_fps:={args.fps}",
    ])
