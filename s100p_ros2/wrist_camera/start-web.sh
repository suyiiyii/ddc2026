#!/usr/bin/env bash
set -e
cd /root/agx_arm_ws/wrist_camera
./start.sh
if ! systemctl is-active --quiet ddc-wrist-web; then
    systemd-run --unit=ddc-wrist-web --collect --working-directory="$PWD" \
        --setenv=ROS_LOG_DIR=/root/.ros/log \
        /bin/bash -c 'source ./env.sh && exec python3 -u window.py'
fi
