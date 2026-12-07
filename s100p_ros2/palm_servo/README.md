# 腕部相机人手跟踪（S100P 真机）

S100P 上的 Gemini 305 采集彩色图和对齐深度。单手检测通过后，程序取掌心区域的深度中位数，用彩色相机内参去畸变并反投影到相机坐标系，再结合曝光时刻附近的法兰反馈与手眼标定外参（`/root/ddc2026/calib/handeye.json`），得到真实基座系下的掌心 3D 坐标：

```text
p_base = T_base_flange(image_time) · T_flange_wrist · p_wrist
```

## 常用命令

```bash
cd /root/agx_arm_ws/palm_servo
./task.sh start-follow   # 启动掌心观测 → 使能并开控制门 → 移至就绪姿态 → 六轴真机跟踪
./task.sh stop-follow    # 停止跟踪并关闭外部控制门（保留使能）
./task.sh ready          # 仅移至就绪姿态
./task.sh arm-on         # 使能六轴并开启外部控制门
./task.sh status         # 查看观测、跟踪与真机六轴状态
./task.sh stop           # 停止跟踪与观测服务并关控制门
```

执行状态记录在 `/run/ddc-palm-servo/palm-execution.json`；慢速回零与规划探针脚本位于 `tools/`。
手掌检测模型（`model/palm.onnx`）来自 OpenCV Zoo MediaPipe Palm Detection，许可证见 `model/LICENSE`。
