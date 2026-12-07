#!/usr/bin/env bash
# Start overhead Gemini 335, ChArUco target detector, and shared flange feedback on S100P.
set -e
cd /root/agx_arm_ws/top_camera

start_unit() {
    local unit="$1"
    local workdir="$2"
    shift 2
    if systemctl is-active --quiet "$unit"; then
        return 0
    fi
    systemd-run --unit="$unit" --collect --working-directory="$workdir" \
        --setenv=ROS_LOG_DIR=/root/.ros/log \
        /bin/bash -c 'source /root/agx_arm_ws/top_camera/env.sh && exec python3 -u "$@"' _ "$@"
}

start_unit ddc-top-camera /root/agx_arm_ws/top_camera camera.py --serial "${1:-CP0T9630016G}"
start_unit ddc-top-target /root/agx_arm_ws/top_camera rgbd.py target
start_unit ddc-wrist-flange /root/agx_arm_ws/wrist_camera flange_feedback.py
