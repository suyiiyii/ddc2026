#!/usr/bin/env bash
set -e
cd /root/agx_arm_ws/top_camera
./start.sh "${1:-CP0T9630016G}"
if ! systemctl is-active --quiet ddc-top-web; then
    systemd-run --unit=ddc-top-web --collect --working-directory="$PWD" \
        --setenv=ROS_LOG_DIR=/root/.ros/log \
        /bin/bash -c 'source ./env.sh && exec python3 -u window.py --host 0.0.0.0 --port 8766'
fi
echo "Eye-to-hand calibration web UI: http://<S100P_IP>:8766"
