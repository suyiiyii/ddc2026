#!/usr/bin/env bash
# Start the three local perception/feedback processes on S100P.
set -e
cd /root/agx_arm_ws/wrist_camera

start_unit() {
    local unit="$1"
    shift
    if systemctl is-active --quiet "$unit"; then
        return 0
    fi
    systemd-run --unit="$unit" --collect --working-directory="$PWD" \
        --setenv=ROS_LOG_DIR=/root/.ros/log \
        /bin/bash -c 'source ./env.sh && exec python3 -u "$@"' _ "$@"
}

start_unit ddc-wrist-camera camera.py --serial "${1:-CV2BA61000PF}"
start_unit ddc-wrist-target rgbd.py target
start_unit ddc-wrist-flange flange_feedback.py
