"""Enable PiPER-X and command its factory zero pose at 1% speed.

Run only after checking the whole motion path. Does not reset, disable,
start hand following, or change joint calibration.
"""
import subprocess
import time

from pyAgxArm import AgxArmFactory, ArmModel, create_agx_arm_config


def main():
    if subprocess.run(['systemctl', 'is-active', '--quiet', 'ddc-hand-real']).returncode == 0:
        raise RuntimeError('Stop ddc-hand-real before homing')
    arm = AgxArmFactory.create_arm(create_agx_arm_config(
        robot=ArmModel.PIPER_X, interface='socketcan', channel='can0',
        firmeware_version='v189'))
    arm.connect()
    try:
        time.sleep(.4)
        status = arm.get_arm_status()
        if status is None or time.time() - status.timestamp > .2 or int(status.msg.arm_status) != 0:
            raise RuntimeError('Controller must report fresh NORMAL status')
        joints = arm.get_joint_angles()
        if joints is None or time.time() - joints.timestamp > .1:
            raise RuntimeError('Fresh joint feedback is required')
        for _ in range(20):
            if all(arm.get_joints_enable_status_list()):
                break
            arm.enable()
            time.sleep(.1)
        if not all(arm.get_joints_enable_status_list()):
            raise RuntimeError('Six-axis enable failed; no motion command sent')
        arm.set_speed_percent(1)
        arm.move_j([0.0] * 6)
        print('Zero-pose command sent at 1% speed; six axes remain enabled.')
        print('Movement may continue after this command returns. Check feedback before approaching.')
    finally:
        arm.disconnect()


if __name__ == '__main__':
    main()
