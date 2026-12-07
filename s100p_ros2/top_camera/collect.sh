#!/usr/bin/env bash
# Interactive CLI eye-to-hand collection (camera fixed in base, board fixed on flange).
set -e
source /root/agx_arm_ws/top_camera/env.sh
exec ros2 run handeye_calibration_ros agx_arm_calibration --ros-args \
    -p mode:=eye_to_hand -p min_num:=12 \
    -p agx_arm_topic:=/wrist_calib/flange_pose -p marker_topic:=/top/charuco/pose \
    -p result_save_path:=/root/agx_arm_ws/top_camera/calibration_results
