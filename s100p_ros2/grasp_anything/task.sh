#!/usr/bin/env bash
# Grasp-Anything + Bi-directional RRT (RRTConnect) + Depth Point-Cloud Obstacle Avoidance
set -euo pipefail
cd -- "$(dirname -- "$0")"

ros_env() {
    set +u
    source /root/agx_arm_ws/wrist_camera/env.sh >/dev/null 2>&1
    if [[ -f /root/ddc-wt/console/ddc.env ]]; then
        set -a
        source /root/ddc-wt/console/ddc.env
        set +a
    fi
    export FASTRTPS_DEFAULT_PROFILES_FILE=/root/agx_arm_ws/grasp_anything/fastdds_udp.xml
    export PYTHONPATH="/root/ddc-wt/console/src:/root/agx_arm_ws/grasp_anything:${PYTHONPATH:-}"
    set -u
}

# Separate positional args (query, [box]) from --flag [val] in any order
parse_pos_and_flags() {
    POS_ARGS=()
    FLAG_ARGS=()
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --skip-scan|--no-closeup|--no-return-scan|-h|--help)
                FLAG_ARGS+=("$1")
                shift ;;
            --*=*)
                FLAG_ARGS+=("$1")
                shift ;;
            --*)
                FLAG_ARGS+=("$1")
                shift
                if [[ $# -gt 0 ]]; then
                    FLAG_ARGS+=("$1")
                    shift
                fi ;;
            *)
                POS_ARGS+=("$1")
                shift ;;
        esac
    done
}

cmd=${1:-help}
shift || true

case "$cmd" in
    scan)
        ros_env
        exec python3 -Bu rrt_grasp.py scan "$@" ;;
    plan|pick)
        parse_pos_and_flags "$@"
        query="${POS_ARGS[0]:-耳机盒}"
        ros_env
        exec python3 -Bu rrt_grasp.py "$cmd" --query "$query" "${FLAG_ARGS[@]}" ;;
    plan-place|pick-place)
        parse_pos_and_flags "$@"
        query="${POS_ARGS[0]:-耳机盒}"
        box="${POS_ARGS[1]:-旁边用来装东西的敞口盒子或小纸盒}"
        ros_env
        exec python3 -Bu rrt_grasp.py "$cmd" --query "$query" --box "$box" "${FLAG_ARGS[@]}" ;;
    open-gripper)
        ros_env
        exec python3 -Bu rrt_grasp.py open-gripper "$@" ;;
    clear-scene)
        ros_env
        exec python3 -Bu rrt_grasp.py clear-scene ;;
    record-work-zone|clear-work-zone)
        ros_env
        exec python3 -Bu rrt_grasp.py "$cmd" "$@" ;;
    plan-tidy)
        ros_env
        exec python3 -Bu tidy_desk.py plan "$@" ;;
    tidy)
        ros_env
        exec python3 -Bu tidy_desk.py tidy "$@" ;;
    status)
        for f in scan.json plan.json; do
            if [[ -f "/run/ddc-grasp-anything/$f" ]]; then
                echo "=== $f ==="
                cat "/run/ddc-grasp-anything/$f"
            fi
        done ;;
    *)
        cat <<USAGE
Usage: $0 <command> [args]
  scan [args]                       双向RRT移到上方俯视位姿并建立深度点云避障场景
  plan [目标名, 默认"耳机盒"] [args]  远距建图 -> 双向RRT靠近 -> Grasp-Anything规划 -> 验证三段双向RRT(不抓取)
  pick [目标名, 默认"耳机盒"] [args]              全流程抓取并抬起（默认0.8N，上限1.2N）
  plan-place [抓取目标] [放置盒子] [args]         动态识别目标与盒子并规划全部双向RRT路径（不执行）
  pick-place [抓取目标] [放置盒子] [args]         动态识别目标与盒子 -> Grasp-Anything抓取 -> 避障放入盒子并撤离
  open-gripper                      松开夹爪至 90 mm
  clear-scene                       清空 MoveIt 碰撞场景
  status                            查看最近一次 scan/plan/pick JSON 结果
USAGE
        exit 2 ;;
esac
