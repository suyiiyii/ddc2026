# Grasp-Anything + 双向 RRT + 深度点云避障（S100P 真机）

基于 ICRA 2024 *Grasp-Anything* (`model/grasp_anything.onnx`, GR-ConvNet3) + 本地 BPU `YOLOE-11s-seg` + `qwen4-max` VLM + MoveIt OMPL `RRTConnect`（双向 RRT）+ 腕部 Gemini 305 点云避障。

## 前置服务
确保以下服务在运行（`systemctl list-units --type=service "ddc*"`）：
- `ddc-piper-x-control`（PiPER-X + `agx_gripper`）
- `ddc-s100p-trajectory`（MoveIt `move_group` + `arm_controller`）
- `ddc-wrist-camera`（若未启动运行 `/root/agx_arm_ws/wrist_camera/start.sh`）

## 常用指令
```bash
cd /root/agx_arm_ws/grasp_anything

./task.sh pick-place 耳机盒                       # 全自动：扫描 -> 动态识别耳机盒和旁边盒子 -> 靠近18cm Grasp-Anything -> 避障抓放
./task.sh plan-place 耳机盒                       # 仅规划预览，不执行抓放
./task.sh pick 耳机盒                             # 仅抓起并抬起（默认夹持力 0.8 N，硬上限 1.2 N）
./task.sh plan 耳机盒                             # 仅抓取规划预览
./task.sh open-gripper                           # 松开夹爪至 90 mm
./task.sh clear-scene                            # 清空 MoveIt 碰撞场景
./task.sh status                                 # 查看最近一次 scan/plan/pick JSON
```

## 关键参数
- `--grip-force 0.8`：闭合力（硬限制 `0.5–1.2 N`）
- `--vel 0.15`：关节速度缩放
- `--closeup-dist 0.18`：靠近俯拍距离（米）
- `--place-z-offset 0.0`：盒口释放高度微调（米）

## 可视化与日志产出（`/run/ddc-grasp-anything/`）
- `scan_overlay.jpg`：远景双目标（抓取物 + 放置盒）识别叠加图
- `overlay.jpg`：近景 Grasp-Anything 热力图与抓取矩形叠加图
- `plan.json`：识别框、3D 位姿、障碍物体素数、规划与执行统计
