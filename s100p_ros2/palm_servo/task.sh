#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
folder=$PWD
runtime=/run/ddc-palm-servo
observe=ddc-palm-observe
follow=ddc-palm-follow
common=(--collect --working-directory="$folder" --setenv=ROS_LOG_DIR=/root/.ros/log)

start_observation() {
    install -d -m 750 "$runtime"
    if ! systemctl is-active --quiet "$observe"; then
        systemd-run "${common[@]}" --unit="$observe" /bin/bash -c \
            'source /root/agx_arm_ws/wrist_camera/env.sh && exec python3 -Bu vision.py'
    fi
}

ros_env() {
    ( set +u; source /root/agx_arm_ws/wrist_camera/env.sh >/dev/null 2>&1; "$@" )
}

# Enable the six drives and open the official node's external control gate (trajectory -> /control/joint_states).
arm_on() {
    ros_env ros2 service call /enable_agx_arm std_srvs/srv/SetBool "{data: true}" | tail -1
    ros_env ros2 service call /control_enable std_srvs/srv/SetBool "{data: true}" | tail -1
}

gate_close() {
    ros_env ros2 service call /control_enable std_srvs/srv/SetBool "{data: false}" | tail -1 || true
}

case ${1:-status} in
    start-follow)
        if systemctl is-active --quiet "$follow"; then echo "Six-axis tracking is running"; exit 0; fi
        start_observation
        arm_on
        trap gate_close EXIT
        ros_env python3 -Bu ready.py
        systemd-run "${common[@]}" --unit="$follow" --wait --pipe /bin/bash -c \
            'source /root/agx_arm_ws/wrist_camera/env.sh && exec python3 -Bu plan_palm.py --execute' ;;
    arm-on)
        arm_on ;;
    ready)
        arm_on
        trap gate_close EXIT
        ros_env python3 -Bu ready.py ;;
    stop-follow)
        if systemctl is-active --quiet "$follow"; then systemctl stop "$follow"; fi
        gate_close ;;
    status)
        for unit in "$observe" "$follow"; do systemctl show "$unit" -p Id -p ActiveState; done
        for file in observation palm-execution; do
            if [[ -f "$runtime/$file.json" ]]; then cat "$runtime/$file.json"; echo; fi
        done
        /bin/bash -c 'source /root/agx_arm_ws/wrist_camera/env.sh && exec python3 -B hardware_state.py' ;;
    stop)
        for unit in "$follow" "$observe"; do
            if systemctl is-active --quiet "$unit"; then systemctl stop "$unit"; fi
        done
        gate_close ;;
    *) echo "Usage: $0 {start-follow|stop-follow|arm-on|ready|status|stop}" >&2; exit 2 ;;
esac
