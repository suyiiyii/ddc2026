# 真机 L1：经 agx_arm_ros 驱动动臂（`--backend ros`）

更新：2026-12-06。代码在 `src/ddc/ros_backend.py` 的 `RosArm`，接口和 `SimArm` / `ReadOnlyArm` 一样。到这一版为止**只用假 ROS 对象测过**（`tests/test_ros_arm.py`），没在真臂上跑过；第一次上真机按第 3 节逐步来。

## 1. 怎么动

| 动作 | 做法 |
|---|---|
| `move_j(q)` | 从当前测得关节到 `q` 的五次插值路径，50 Hz 逐点发 `/control/move_j`（六个关节名都带，缺的驱动会补 0）。最快那个关节的峰值速度 = `DDC_ROS_SPEED_SCALE`（默认 0.15）× 3 rad/s ≈ 0.45 rad/s。发之前用 MDH FK 检查路径上每一点的指尖都在安全盒里。发完后等到各关节误差 < 0.02 rad，超过 `timeout` 报 `TIMEOUT`。 |
| `move_p(T)` | `kinematics.solve_ik`（多种子、取离当前最近的解）→ `move_j`。 |
| `move_l(T)` | 只用当前关节做种子的 DLS IK → `move_j`（关节插值，不是笛卡尔直线）；解离当前 > 0.5 rad（范数）报 `SEED_TOO_FAR`，不动。 |
| `set_gripper(w, f)` | `/control/move_j` 只带 `gripper` 一个名字（position = 总开口 m，effort = 力 N），不会动臂关节。力夹到 0.5–`DDC_ROS_GRIP_FORCE_MAX`（默认 1.5）N，张开时至少 1 N（队友经验：夹住的东西才松得开）。到位（±4 mm）或合爪时停转 0.22 s 返回 True，实际开口读 `gripper_width()` / `status()["gripper_width"]`。 |
| `status()` | 驱动的 arm_status / motion_status，`/feedback/joint_states` 里 `gripper` 的开口和力；我们拒绝时 arm_status 换成拒绝原因（见下表）。joints、tcp_pose 由 `Skills.state()` 补上。 |
| `stop()` | 停止推流，调 `/emergency_stop`（这个驱动版本的实现是「在当前位置保持」，不是断电急停）；服务 1 s 没回就自己发一次当前位置。之后一切动作拒绝，直到 `resume()`。 |

为什么走驱动原生的 `/control/move_j`，不走 MoveIt `ExecuteTrajectory`：不依赖 move_group 和 ros2_control 的 `arm_controller`；手掌跟随（`follow.py`，50 Hz）和队友的夹爪指令已经在这条路上跑通。驱动本身没有按次的速度参数（`speed_percent` 是启动参数，现在是 0），所以限速靠我们自己按速度上限切点。

每个动作前检查（不满足就拒绝，什么都不发）：

| `arm_status` 显示 | 原因 |
|---|---|
| `EMERGENCY_STOP` | 我们 `stop()` 过，还没 `resume()` |
| `ARM_BUSY` | 别的节点在发 `/control/move_*`，或 `arm_controller` 在推 `/control/joint_states`（MoveIt 轨迹） |
| `NO_FEEDBACK` | 0.5 s 没收到 `/feedback/joint_states` |
| 驱动的故障名 | arm_status 不是 NORMAL（碰撞、超限……） |
| `TEACH_MODE` | ctrl_mode = 2（拖动示教），先退出示教 |
| `NOT_ENABLED` | `/feedback/motor_status` 有关节没使能 |
| `TARGET_POS_EXCEEDS_LIMIT` / `NO_SOLUTION` / `SEED_TOO_FAR` / `OUTSIDE_SAFETY_BOX` | 目标本身不行 |

运动中途：急停、反馈断、arm_status 变坏、实测关节偏离指令 > 0.25 rad（`TRACKING_ERROR`，被挡住或控制闸门被别人关了）→ 停止推流，发当前位置保持，返回 False。

**安全盒**：指尖（法兰 +z 0.1425 m）必须在盒内。默认 x 0.05–0.50、y ±0.42、z −0.005–0.40 m（底座坐标系；队友 12-05 测的桌面 z ≈ −0.008）。要改就写 `calib/ros_box.json`：`{"min": [x, y, z], "max": [x, y, z]}`（calib/ 不进 git，每台机器自己一份）。当前位置在盒外时任何 `move_j` 都会被拒，只能手动或示教器挪回来。

**谁在用臂**：构造 `RosArm` 时先看 `ddc-su-follow` / `ddc-palm-follow` 是否 active、有没有 `rrt_grasp.py` 进程、ROS 图里有没有别的节点发 `/control/move_*`、0.5 s 内 `/control/joint_states` 有没有消息；有任何一个就抛 `ArmBusy`，不使能、不开闸门。之后每个动作前再查 ROS 图那两项。

**使能与闸门**：驱动以 `auto_enable:=false control_enabled:=false` 启动。`RosArm` 构造时：电机没使能就调 `/enable_agx_arm(true)`，再调 `/control_enable(true)`；`close()` 调 `/control_enable(false)`（不断使能，断使能臂会掉）。

## 2. 启动

```bash
# S100P，仓库根目录
source /root/agx_arm_ws/wrist_camera/env.sh
DDC_ROS_SPEED_SCALE=0.05 python3 -m ddc.assistant --backend ros --i-am-at-estop --perception hybrid --text
DDC_CONSOLE_TOKEN_REAL=... python3 -m ddc.console --backend ros --i-am-at-estop --perception hybrid --host 0.0.0.0 --port 8090
```

不带 `--i-am-at-estop` 直接报错退出。不要用 `--perception world`：它启动时会先 `go_pose("park")` 动臂。

## 3. 第一次上真机（主人守急停）

每一步都有人手放在急停上。任一步不符合预期：先拍急停，再 `arm.stop()`、`arm.close()`，记下 `arm.detail` 和 `arm.status()`，不要现场改代码重试。

0. **只读确认**（不动臂）：
   ```bash
   systemctl is-active ddc-su-follow ddc-palm-follow; pgrep -af rrt_grasp.py     # 都应为空 / inactive
   ros2 topic info -v /control/move_j | grep -A1 "Node name"                       # 只有驱动和 rosbag2_recorder 订阅，没有别的发布者
   timeout 3 ros2 topic echo --once /control/joint_states                          # 没输出 = arm_controller 没在推
   ros2 topic echo --once /feedback/arm_status | grep -A1 "ctrl_mode\|arm_status"  # arm_status 0；ctrl_mode 不是 2
   ```
   2026-12-06 只读看到 ctrl_mode = 2、teach_status = 1（拖动示教中）：这时 `RosArm` 会报 `TEACH_MODE` 拒绝，先由主人退出示教。臂附近清空，夹爪空载。
1. **进入可动模式**（会使能、开闸门，不动臂）：
   ```python
   from ddc.ros_backend import RosArm, RosArmState
   import numpy as np
   arm = RosArm(RosArmState(), speed_scale=0.05)   # 0.15 rad/s
   arm.status(), arm.joint_angles()
   ```
   预期：电机若没使能会听到使能声，臂不动。回滚：`arm.close()`。
2. **空载小幅 move_j**：
   ```python
   q0 = arm.joint_angles()
   arm.move_j(q0 + [0.05, 0, 0, 0, 0, 0])   # 关节 1 转约 3°，约 0.6 s
   arm.move_j(q0)
   ```
   预期：慢慢转过去再回来，都返回 True，`arm.detail` 为空。再试一次中断：`arm.move_j(q0 + [0.3, 0, 0, 0, 0, 0])` 走到一半按 Ctrl-C，推流停止、臂停在最后一个点；接着 `arm.stop()`（应原地保持）、`arm.resume()`、`arm.move_j(q0)`。然后 `from ddc import robot; arm.move_j(robot.READY_JOINTS)` 到 ready（约 20 s，0.05 档）。
3. **夹爪开合**（空夹）：
   ```python
   arm.set_gripper(0.08); arm.gripper_width()            # ≈ 0.08
   arm.set_gripper(0.0, force=0.5); arm.gripper_width()  # ≈ 0
   arm.set_gripper(0.08)
   ```
   回滚：`arm.set_gripper(0.08)` 张开；不响应就 `arm.close()`。
4. **单次抓放**：放一件轻、好夹的东西在 ready 前方约 0.25 m，速度回到默认 0.15：
   `DDC_ROS_SPEED_SCALE=0.15 python3 -m ddc.assistant --backend ros --i-am-at-estop --perception hybrid -c "把<东西>拿起来放到右边"`。
   预期：看 → 到物体上方 → 下降 → 合爪（停在物体宽度）→ 抬起 → 放下 → 张开。回滚：急停；夹着东西时先 `set_gripper(0.08)` 再挪臂。
5. 用完 `arm.close()`（关闸门）。手掌跟随或队友要用臂之前，必须先退出我们的进程。
