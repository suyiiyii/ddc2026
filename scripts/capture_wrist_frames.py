"""Read-only capture of real wrist frames for offline replay (tests/data/real-wrist-1206 came from this).

On the board: ``source /root/agx_arm_ws/wrist_camera/env.sh; PYTHONPATH=<repo>/src:$PYTHONPATH python3 capture_wrist_frames.py 8``.
Only subscribes (/wrist colour, depth, camera_info, /feedback/joint_states, /feedback/tcp_pose); never commands the arm.
Saves /tmp/ddc-realseg-<time>.npz: rgb<i>, depth<i> (uint16 mm), joints<i>, flange<i> (T_base_flange), stamp<i>,
moving<i> (max joint change since the previous frame, rad), K (w, h, fx, fy, cx, cy), dist.
"""
import sys, time
import numpy as np
from ddc.ros_backend import RosCamera, RosArmState

N = int(sys.argv[1]) if len(sys.argv) > 1 else 8
cam, st = RosCamera("wrist", "/wrist"), RosArmState()
out = {}
try:
    k = cam.intrinsics(10)
    prev = st.joint_angles(10)
    for i in range(N):
        time.sleep(1.5)
        q0 = st.joint_angles()
        f = cam.read(10)
        q1, F = st.joint_angles(), st.flange_pose()
        moving = float(np.abs(q1 - prev).max())
        prev = q1
        out[f"rgb{i}"] = f.rgb
        out[f"depth{i}"] = np.round(f.depth_m * 1000).astype(np.uint16)
        out[f"joints{i}"] = q1
        out[f"flange{i}"] = F
        out[f"stamp{i}"] = f.timestamp
        out[f"moving{i}"] = moving  # max joint change (rad) since the previous frame
        print(i, f"stamp {f.timestamp:.2f} moving {moving:.4f} rad dq_read {np.abs(q1-q0).max():.4f}", flush=True)
    out["K"] = np.array([k.width, k.height, k.fx, k.fy, k.cx, k.cy], float)
    out["dist"] = np.array(k.dist, float)
    path = f"/tmp/ddc-realseg-{int(time.time())}.npz"
    np.savez_compressed(path, **out)
    print("saved", path)
finally:
    cam.close(); st.close()
