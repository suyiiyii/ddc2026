#!/usr/bin/env bash
# Interactive collection for a stationary target and a camera fixed to the flange.
set -e
source /root/agx_arm_ws/wrist_camera/env.sh
exec ros2 run handeye_calibration_ros agx_arm_calibration --ros-args \
    -p mode:=eye_in_hand -p min_num:=12 \
    -p agx_arm_topic:=/wrist_calib/flange_pose -p marker_topic:=/wrist/charuco/pose \
    -p result_save_path:=/root/agx_arm_ws/wrist_camera/calibration_results
