"""Drive PiperArm over real Linux socketcan (vcan) against the fake controller.

    sudo ip link add dev vcan0 type vcan && sudo ip link set vcan0 up
    source scripts/env.sh && PYTHONPATH=$PYTHONPATH:. python3 scripts/vcan_check.py vcan0
"""

import sys

import numpy as np

from ddc import robot, selfcheck
from ddc.geometry import invert, make_transform, top_down_rotation
from ddc.real.arm import PiperArm
from tests.fake_piper import FakePiperX

ch = sys.argv[1] if len(sys.argv) > 1 else "vcan0"
with FakePiperX(ch, interface="socketcan", joint_speed=4.0) as fw:
    print(selfcheck.check_can(ch))
    print(selfcheck.check_arm(ch))
    arm = PiperArm(channel=ch, interface="socketcan", speed_percent=100)
    try:
        print("firmware profile:", arm.firmware)
        assert arm.move_j(robot.READY_JOINTS), "move_j"
        T = make_transform(top_down_rotation(0.3), (0.3, 0.1, 0.05)) @ invert(robot.T_FLANGE_TCP)
        assert arm.move_p(T), "move_p"
        assert np.linalg.norm(arm.flange_pose()[:3, 3] - T[:3, 3]) < 1e-3
        assert arm.set_gripper(0.05) and abs(arm.gripper_width() - 0.05) < 3e-3
        assert fw.move_p_frames == 0
        print("vcan OK: enable, move_j, move_p (own IK), gripper over socketcan")
    finally:
        arm.close()
