#!/usr/bin/env bash
# Parallel straight-line drawer pulling, inspection, closing & put-object-in-drawer on PiPER-X
set -euo pipefail
cd -- "$(dirname -- "$0")"

ros_env() {
    set +u
    source /root/agx_arm_ws/top_camera/env.sh >/dev/null 2>&1
    if [[ -f /root/ddc-wt/console/ddc.env ]]; then
        set -a
        source /root/ddc-wt/console/ddc.env
        set +a
    fi
    export PYTHONPATH="/root/ddc-wt/console/src:/root/agx_arm_ws/grasp_anything:/root/agx_arm_ws/drawer_pull:${PYTHONPATH:-}"
    set -u
}

parse_pos_and_flags() {
    POS_ARGS=()
    FLAG_ARGS=()
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --skip-scan|--inspect|--close|--no-return-scan|--no-closeup|--use-memory|--no-closeup-handle|--no-inspect|-h|--help)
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
    plan|pull|push)
        parse_pos_and_flags "$@"
        drawer="${POS_ARGS[0]:-左上}"
        ros_env
        exec python3 -Bu drawer_pull.py "$cmd" --drawer "$drawer" "${FLAG_ARGS[@]}" ;;
    inspect)
        parse_pos_and_flags "$@"
        drawer="${POS_ARGS[0]:-左上}"
        ros_env
        exec python3 -Bu drawer_pull.py pull --drawer "$drawer" --inspect "${FLAG_ARGS[@]}" ;;
    put)
        parse_pos_and_flags "$@"
        query="${POS_ARGS[0]:-耳机盒}"
        drawer="${POS_ARGS[1]:-左上}"
        if [[ "$drawer" == *"工作区"* || "$drawer" == *"放置区"* || "$drawer" == "work_zone" || "$drawer" == "workzone" || "$drawer" == "workspace" ]]; then
            exec /root/agx_arm_ws/grasp_anything/task.sh pick-place "$query" "工作区" "${FLAG_ARGS[@]}"
        fi
        ros_env
        exec python3 -Bu put_in_drawer.py --query "$query" --drawer "$drawer" "${FLAG_ARGS[@]}" ;;
    record-work-zone|clear-work-zone|plan-tidy|tidy)
        exec /root/agx_arm_ws/grasp_anything/task.sh "$cmd" "$@" ;;
    memory)
        if [[ -f /root/agx_arm_ws/drawer_pull/drawers_state.json ]]; then
            cat /root/agx_arm_ws/drawer_pull/drawers_state.json
        else
            echo "{}"
        fi ;;
    clear-memory)
        rm -f /root/agx_arm_ws/drawer_pull/drawers_state.json
        echo "Cleared drawer memory." ;;
    status)
        for f in /root/agx_arm_ws/drawer_pull/drawers_state.json /run/ddc-drawer-pull/plan.json /run/ddc-put-in-drawer/result.json; do
            if [[ -f "$f" ]]; then
                echo "=== $f ==="
                cat "$f"
            fi
        done ;;
    *)
        cat <<USAGE
Usage: $0 <command> [args]
  plan [左上] [args]            识别拉手 + 拟合拉出法向 + 记录抽屉位姿（不执行）
  pull [左上] [args]            平行拉出抽屉并记录状态（可选 --inspect 观察内部，--close 完成后关上）
  inspect [左上] [args]         等价于 pull [左上] --inspect（同时记录抽屉位置、开关状态与内部物品）
  push [左上] [args]            平行推回关闭抽屉并记录闭合状态
  put [物体] [抽屉] [args]      默认每次重新扫描抽屉并更新记忆，加 --use-memory 才复用上次记忆 -> 抓桌上物体放入抽屉（可加 --close）
  memory                        查看当前记录的所有抽屉状态、3D位置与内部物品记忆
  clear-memory                  清空抽屉记忆（柜子挪动位置后使用）
  status                        查看抽屉记忆及最近一次执行 JSON
USAGE
        exit 2 ;;
esac
