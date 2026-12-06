"""On-site bring-up check: run first after plugging everything in.

    python -m ddc.selfcheck            # all checks
    python -m ddc.selfcheck --only can,arm

Read-only: never enables or moves the arm. Prints one PASS/FAIL/SKIP line per check with the detail
needed to fix it (camera serials and colour modes for DDC_*_SERIAL / DDC_*_MODE, firmware profile).
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import shutil
import subprocess
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path

from . import calib

Result = tuple[str, str]  # (PASS|FAIL|SKIP, detail)


def check_imports() -> Result:
    missing = []
    for mod in ["numpy", "scipy", "cv2", "can", "pyAgxArm", "pyorbbecsdk", "websockets"]:
        try:
            importlib.import_module(mod)
        except Exception as e:  # noqa: BLE001 - report any import failure
            missing.append(f"{mod} ({type(e).__name__})")
    return ("FAIL", "missing: " + ", ".join(missing)) if missing else ("PASS", "all modules import")


def judge_board(model: str, kernel: str, py: tuple, gs_usb: bool) -> Result:
    """Board identity plus the two things the offline bundle and USB-CAN need (RDK S100P or X5)."""
    detail = f"{model or 'unknown board'}, kernel {kernel}, python {py[0]}.{py[1]}"
    if py[:2] != (3, 10):
        return "FAIL", detail + ": wheels in vendor/ are cp310"
    if not gs_usb:
        return "FAIL", detail + ": no gs_usb kernel module, the PiPER USB-CAN adapter will not show up as can0"
    return "PASS", detail + ", gs_usb available"


def check_board() -> Result:
    import sys

    if platform.system() != "Linux":
        return "SKIP", "board checks are Linux-only"
    try:
        model = Path("/proc/device-tree/model").read_text().strip("\x00\n ")
    except OSError:
        model = ""
    kernel = platform.release()
    builtin = Path(f"/lib/modules/{kernel}/modules.builtin")
    gs_usb = (
        Path("/sys/module/gs_usb").exists()
        or subprocess.run(["modinfo", "-n", "gs_usb"], capture_output=True).returncode == 0
        or (builtin.exists() and "gs_usb" in builtin.read_text())
    )
    return judge_board(model, kernel, sys.version_info, gs_usb)


def parse_can_link(ip_json: str, want_bitrate: int = 1_000_000) -> Result:
    """Judge ``ip -details -json link show <can>`` output."""
    try:
        link = json.loads(ip_json)[0]
    except (ValueError, IndexError):
        return "FAIL", "interface not found"
    if "UP" not in link.get("flags", []):
        return "FAIL", "interface down: bash $(python -c 'import pyAgxArm,os;print(os.path.dirname(pyAgxArm.__file__))')/scripts/linux/can_activate.sh can0 1000000"
    bitrate = link.get("linkinfo", {}).get("info_data", {}).get("bittiming", {}).get("bitrate")
    if bitrate is not None and bitrate != want_bitrate:
        return "FAIL", f"bitrate {bitrate}, need {want_bitrate}"
    return "PASS", f"{link.get('ifname')} up, bitrate {bitrate}"


def check_can(channel: str) -> Result:
    if platform.system() != "Linux" or os.environ.get("DDC_CAN_INTERFACE", "socketcan") != "socketcan":
        return "SKIP", "socketcan checks are Linux-only"
    out = subprocess.run(["ip", "-details", "-json", "link", "show", channel], capture_output=True, text=True)
    return parse_can_link(out.stdout or "[]")


def check_arm(channel: str) -> Result:
    from pyAgxArm import AgxArmFactory, ArmModel, create_agx_arm_config

    from .real.arm import can_config, detect_firmware

    iface = os.environ.get("DDC_CAN_INTERFACE", "socketcan")
    profile = detect_firmware(channel, iface)
    r = AgxArmFactory.create_arm(create_agx_arm_config(robot=ArmModel.PIPER_X, firmeware_version=profile, **can_config(channel, iface)))
    grip = r.init_effector(r.OPTIONS.EFFECTOR.AGX_GRIPPER)
    r.connect()
    try:
        t0 = time.monotonic()
        while (ja := r.get_joint_angles()) is None and time.monotonic() - t0 < 2.0:
            time.sleep(0.02)
        if ja is None:
            return "FAIL", "no joint feedback: arm powered? CAN-H/L swapped? bitrate?"
        time.sleep(0.5)  # let the SDK's receive-rate window fill before reading get_fps()
        st = r.get_arm_status()
        gs = grip.get_gripper_status()
        status = "?" if st is None else f"arm_status={st.msg.arm_status!s} ctrl_mode={st.msg.ctrl_mode!s}"
        gripper = "no gripper feedback" if gs is None else f"gripper {gs.msg.value * 1000:.1f} mm"
        joints = ", ".join(f"{v:+.3f}" for v in ja.msg)
        ok = st is not None and st.msg.arm_status == 0 and gs is not None
        return ("PASS" if ok else "FAIL"), f"firmware profile {profile}; joints [{joints}]; {status}; {gripper}; {r.get_fps():.0f} fps"
    finally:
        r.disconnect()


def check_cameras() -> Result:
    import numpy as np
    import pyorbbecsdk as ob

    devs = ob.Context().query_devices()
    n = devs.get_count()
    if n == 0:
        return "FAIL", "no Orbbec device (USB3 port? udev rules? `lsusb | grep 2bc5`)"
    lines = []
    for i in range(n):
        info = devs.get_device_by_index(i).get_device_info()
        lines.append(f"{info.get_name()} serial={info.get_serial_number()}")
    from .real.camera import OrbbecCamera

    for name, default in [("overhead", "1280x720@30"), ("wrist", "1280x800@30")]:
        serial = os.environ.get(f"DDC_{name.upper()}_SERIAL")
        if not serial and n > 1:
            lines.append(f"{name}: set DDC_{name.upper()}_SERIAL")
            continue
        from .backend import _mode

        w, h, fps = _mode(os.environ.get(f"DDC_{name.upper()}_MODE", default))
        try:
            cam = OrbbecCamera(name, serial, w, h, fps)
        except Exception as e:  # noqa: BLE001
            lines.append(f"{name}: {e}")
            continue
        try:
            f = cam.read()
            valid = float(np.mean(f.depth_m > 0))
            i = f.intrinsics
            lines.append(f"{name}: {w}x{h} ok, depth valid {valid:.0%}, fx={i.fx:.1f} dist={'yes' if i.dist else 'none'}")
        finally:
            cam.close()
    ok = all("ok," in line for line in lines if line.startswith(("overhead", "wrist")))
    return ("PASS" if ok else "FAIL"), "; ".join(lines)


def check_audio() -> Result:
    if shutil.which("arecord") is None:
        return "SKIP", "arecord not available (non-Linux)"
    out = subprocess.run(["arecord", "-l"], capture_output=True, text=True).stdout
    cards = [line for line in out.splitlines() if line.startswith("card")]
    return ("PASS", "; ".join(cards)) if cards else ("FAIL", "no capture device: USB sound card plugged in?")


def check_calibration() -> Result:
    p = calib.DEFAULT_PATH
    if not p.exists():
        return "FAIL", f"{p} missing: python -m ddc.calibrate wrist --backend ros --i-am-at-estop, then overhead --via-wrist (docs/real-arm.md)"
    keys = set(calib.load(p))
    missing = {"T_base_overhead", "T_flange_wrist"} - keys
    return ("FAIL", f"missing {sorted(missing)}") if missing else ("PASS", f"{p}")


def check_llm() -> Result:
    url, key = os.environ.get("DDC_VLM_BASE_URL"), os.environ.get("DDC_VLM_API_KEY")
    if not url or not key:
        return "FAIL", "DDC_VLM_BASE_URL / DDC_VLM_API_KEY not set"
    req = urllib.request.Request(url.rstrip("/") + "/models", headers={"Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            ids = [m.get("id") for m in json.load(resp).get("data", [])]
    except Exception as e:  # noqa: BLE001
        return "FAIL", f"{url}: {e}"
    model = os.environ.get("DDC_VLM_MODEL", "gpt-6-luna")
    return ("PASS" if model in ids else "FAIL"), f"{len(ids)} models, {model} {'available' if model in ids else 'NOT listed'}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", help="comma-separated subset of: board,imports,can,arm,cameras,audio,calib,llm")
    args = ap.parse_args(argv)
    channel = os.environ.get("DDC_CAN_CHANNEL", "can0")
    checks: dict[str, Callable[[], Result]] = {
        "board": check_board,
        "imports": check_imports,
        "can": lambda: check_can(channel),
        "arm": lambda: check_arm(channel),
        "cameras": check_cameras,
        "audio": check_audio,
        "calib": check_calibration,
        "llm": check_llm,
    }
    only = set(args.only.split(",")) if args.only else set(checks)
    failed = 0
    for name, fn in checks.items():
        if name not in only:
            continue
        try:
            status, detail = fn()
        except Exception as e:  # noqa: BLE001 - a crashing check is a failed check
            status, detail = "FAIL", f"{type(e).__name__}: {e}"
        failed += status == "FAIL"
        print(f"[{status}] {name:8s} {detail}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

