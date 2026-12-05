"""On-board check of ddc.ros_backend (read-only: subscribes, never publishes).

    source /root/agx_arm_ws/wrist_camera/env.sh && PYTHONPATH=src python3 scripts/ros_readonly_check.py out/
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np

from ddc.ros_backend import RosArmState, RosCamera

out = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
out.mkdir(parents=True, exist_ok=True)

cam, arm = RosCamera(), RosArmState()
try:
    t = time.monotonic()
    print("intrinsics", cam.intrinsics(), f"first in {time.monotonic() - t:.2f} s")
    for k in range(5):
        t = time.monotonic()
        f = cam.read()
        dt_read = time.monotonic() - t
        valid = f.depth_m > 0
        print(
            f"frame {k}: rgb {f.rgb.shape} {f.rgb.dtype} depth {f.depth_m.shape} {f.depth_m.dtype} "
            f"valid {valid.mean():.1%} median {np.median(f.depth_m[valid]) if valid.any() else float('nan'):.3f} m "
            f"stamp {f.timestamp:.3f} depth-colour {cam.last_pair_dt * 1000:+.1f} ms read {dt_read * 1000:.0f} ms"
        )
    print("joints (rad)", np.round(arm.joint_angles(), 6).tolist())
    np.set_printoptions(precision=6, suppress=True)
    print("T_base_flange\n", arm.flange_pose())
    path = out / "wrist_color.png"
    cv2.imwrite(str(path), cv2.cvtColor(f.rgb, cv2.COLOR_RGB2BGR))
    print("saved", path)
finally:
    cam.close()
    arm.close()
