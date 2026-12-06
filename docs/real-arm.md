# 真机 L1：经 agx_arm_ros 驱动动臂（`--backend ros`）

更新：2026-12-06。代码在 `src/ddc/ros_backend.py` 的 `RosArm`，接口和 `SimArm` / `ReadOnlyArm` 一样。到这一版为止**只用假 ROS 对象测过**（`tests/test_ros_arm.py`），没在真臂上跑过；第一次上真机按第 4 节逐步来。

## 1. 接管：什么时候开始能动

- **构造 `RosArm` 不碰任何服务、不发任何指令**，只检查有没有别人在用臂（第 3 节），有就抛 `ArmBusy`。
- **接管 `take_over()` 是单独的一步**，`resume()` 就是它（控制台的「恢复」按钮、Agent 的恢复都走这里）。没接管之前一切动作拒绝（`NOT_TAKEN_OVER`）。接管做的事：
  1. 先检查：没人在用臂、关节反馈新鲜、arm_status 是 NORMAL、teach_status 不是 1（没人在拖）。不满足就报错，什么都不改。
  2. 调 `/enable_agx_arm(true)`（每次都调：驱动自己的使能标志为假时会丢弃指令），再调 `/control_enable(true)` 开控制闸门。
  3. 把实测关节角当指令发 5 次（每 0.1 s，学 su-palm `hold.py`）：队友 12-05 发现，从拖动示教切回后 ctrl_mode 一直停在 2，直到收到一条 CAN 运动指令，而且可能跳到上一次的 CAN 目标；先发当前位置就不会跳。
  4. 等 ctrl_mode 变成 1（CAN 控制），3 s 内没变就报错。
- **只在 ctrl_mode = 1 时才动**（和 `follow.py` 一样）；运动中 ctrl_mode 变了也立刻停（有人按了示教，我们最后发的指令会成为它退出示教时跳去的目标）。
- `stop()` 之后要重新接管。`close()` 关闸门（我们开过才关），不断使能。

## 2. 怎么动

| 动作 | 做法 |
|---|---|
| `move_j(q)` | 从当前测得关节到 `q` 的五次插值路径，逐点发 `/control/move_j`（六个关节名都带，缺的驱动会补 0；`header.frame_id = ddc_ros_arm` 用来认出自己的消息）。最快那个关节的峰值速度 = `DDC_ROS_SPEED_SCALE`（默认 0.25，必须在 (0, 0.3]，否则直接报错）× 3 rad/s。两点之间至少隔 1/50 s：某一拍晚了只会变慢，不会连发几个点追进度。发之前对路径上每一点做安全区检查（下面）。发完等各关节误差 < 0.02 rad，超过 `timeout` 报 `TIMEOUT`。 |
| `move_p(T)` | `kinematics.solve_ik`（多种子、取离当前最近的解）；解离当前 > 1.5 rad（范数）报 `IK_TOO_FAR`；否则 `move_j`。 |
| `move_l(T)` | 只用当前关节做种子的 DLS IK → `move_j`（关节插值，不是笛卡尔直线）；解离当前 > 0.5 rad 报 `SEED_TOO_FAR`。 |
| `set_gripper(w, f)` | `/control/move_j` 只带 `gripper` 一个名字（position = 总开口 m，effort = 力 N），不动臂关节。非有限值拒绝。力夹到 0.5–`DDC_ROS_GRIP_FORCE_MAX`（默认 1.5）N，张开至少 1 N（队友经验）。到位（±4 mm）或合爪时停转 0.22 s 返回 True，实际开口读 `gripper_width()` / `status()["gripper_width"]`。张开前也做安全区检查（指尖变宽）。 |
| `status()` | 驱动的 arm_status / motion_status、`/feedback/joint_states` 里 `gripper` 的开口和力；我们拒绝时 arm_status 换成拒绝原因，细节在 `arm.detail`。 |
| `stop()` | 停止推流，调 `/emergency_stop`。**这个驱动版本的实现只是「在当前位置保持」**，不是断电急停；服务 1 s 没回就自己发一次当前位置。 |

为什么走驱动原生的 `/control/move_j`，不走 MoveIt `ExecuteTrajectory`：不依赖 move_group 和 ros2_control 的 `arm_controller`；手掌跟随（`follow.py`，50 Hz）和队友的夹爪指令已经在这条路上跑通。驱动没有按次的速度参数（`speed_percent` 是启动参数，现在是 0），所以限速靠我们自己切点。

拒绝原因（不满足就什么都不发；运动中出现就停止推流、发当前位置保持）：

| `arm_status` 显示 | 原因 |
|---|---|
| `NOT_TAKEN_OVER` / `EMERGENCY_STOP` | 还没接管 / `stop()` 过 |
| `ARM_BUSY` | 别的节点在发 `/control/move_*`（ROS 图），或 0.5 s 内 `/control/joint_states`（`arm_controller`）或 `/control/move_j` 上收到不是我们的指令 |
| `NO_FEEDBACK` | 0.5 s 没收到 `/feedback/joint_states` |
| 驱动的故障名 | arm_status 不是 NORMAL |
| `NOT_CAN_CONTROL` | ctrl_mode 不是 1：重新接管 |
| `NOT_ENABLED` | `/feedback/motor_status` 有关节没使能 |
| `TRACKING_ERROR` | 运动中实测关节偏离指令 > 0.12 rad（被挡住、闸门被别人关了） |
| `TARGET_POS_EXCEEDS_LIMIT` / `NO_SOLUTION` / `SEED_TOO_FAR` / `IK_TOO_FAR` / `OUTSIDE_SAFETY_BOX` | 目标本身不行 |

## 3. 安全区与占用

**安全区 = 三者的交集**，只会收紧，不会放宽，所以不需要额外拍板：

1. **盒子**：两根指尖（开合方向 ±(开口/2 + 1 cm)，开口取当前和目标的较大者，按实际腕部朝向和倾斜算，深 0.1425 m）、法兰原点、腕部相机原点（`T_flange_wrist`），每个流出的点都要在盒内。默认盒（T14 起按主人 12-06「放宽后的标准」）：x 0.05–0.58、y ±0.45、z −0.005 到 0.55 m（12-06 断电重启后静止位的腕部相机在 z 0.457）；底面是指尖的（桌面 z ≈ −0.008，队友 12-05 测；规划保证指尖不低于 0.005，`grasp_heights`），法兰和腕部相机要比底面再高 `BODY_MARGIN` 2.3 cm（= 桌面 + 2 cm）。12-06 之前所有点都是桌面 + 2 cm，矮物体（1.8 cm 高，指尖到 ≈ 0.005）一律被拒。改就写 `calib/ros_box.json`：`{"min": [x, y, z], "max": [x, y, z]}`（calib/ 不进 git）。
2. **水平半径**：上面四个点离底座轴 ≤ `DDC_MAX_RADIUS`（默认 0.58 m）。

可调范围的环境变量（启动时日志打一行 `reach: ...`，含 `DDC_FINGER_EXT_M`，越界直接报错退出）：`DDC_REACH_M`（规划的常用半径 `Workspace.r_max`，默认 0.50，0.30–0.60）、`DDC_TRANSIT_Z`（移动高度，默认 0.10，0.06–0.25）、`DDC_MAX_RADIUS`（上面的水平半径，默认 0.58，不得小于 `DDC_REACH_M`）。「放我这边」的用户区和桌面 3×3 格子中心固定在 x 0.285 m，感知只看离轴 0.62 m 以内，都不随 `DDC_REACH_M` 变。主人 12-06 要求放大安全区，板子上一直用 `DDC_REACH_M=0.50 DDC_TRANSIT_Z=0.10 DDC_MAX_RADIUS=0.58`，T14 起这就是默认值；盒子仍可由 `calib/ros_box.json` 覆盖。

| 设置 | 默认 | 性质 |
|---|---|---|
| 安全区盒 `DEFAULT_BOX` | `[0.05, -0.45, -0.005]..[0.58, 0.45, 0.55]`，法兰 / 相机另加 `BODY_MARGIN` 2.3 cm | 硬拦（`calib/ros_box.json` 覆盖） |
| `DDC_MAX_RADIUS` | 0.58 | 硬拦 |
| `DDC_ROS_SPEED_SCALE` | 0.25（上限 0.3） | 硬拦 |
| 跟踪误差、超时、急停、接管 | 不变 | 硬拦 |
| `DDC_REACH_M`（`Workspace.r_max`） | 0.50 | 规划建议：超出时工具返回 `risk` + `can_override`，带 `override` 可到 0.60，IK 和上面的硬拦照旧 |
| `DDC_TRANSIT_Z` | 0.10 | 移动高度 |
| `DDC_FINGER_EXT_M` | 0（0–0.08） | 指尖加长套的长度：指尖 `FINGERTIP_Z` 和抓取点 `T_FLANGE_TCP` 一起往外移这么多（抓取点仍在新指尖往回 2 cm），安全盒按新指尖算；仿真给两指加同长的方块。套子装上之前就要设，否则真指尖比代码以为的低这么多。代价：俯视够得着的 TCP 高度整体低同样多 |

规划器的经验规则（常用半径、放下离周围 1 cm 和手指扫过区、`next_to:X:方位` 那一侧放不下时不换地方、中层工具单步 10 cm / 45°）都是建议（主人 12-06：「规划器只提供个参考，允许大模型控制超过规划器允许的范围」「不用限制越过的次数」）：不满足时返回 `ok:false` + `risk` + `can_override:true`（放下的有 `options`），工具带 `override=true` 和 `reason` 就照做，每次在 run log 记 `override` 事件、机器人操作记录记一条 `override:<工具>`。IK 无解、关节限位和这里的硬拦带 `override` 也照样拒绝。
3. **主人的手掌跟随安全区**（可选）：主人 12-05 拖臂画的 `/root/su-palm/zone.json`，按 10° 方位扇区限制外半径和 z 范围，没拖过的扇区禁止，离底座轴 < 0.15 m 禁止；和 `follow.py` 一样只管法兰和相机。文件在 `calib/zone.json`（或 `DDC_ROS_ZONE` 指的路径）存在时才用。**注意**：12-06 用现在那份算过，桌面高度的俯视抓取（法兰约 0.16 m）在前方扇区里相机会低于 zmin、静止位法兰离轴只有 0.10 m，都会被拒；所以只在需要限制范围时才复制它，抓放那一步先不用。

当前位置本身在安全区外时，任何 `move_j` 都被拒，只能手动或示教挪回来。

**谁在用臂**：构造时看 `ddc-su-follow` / `ddc-palm-follow` 是否 active，有没有 `rrt_grasp.py`、`follow.py`、`palm.sh` 进程，ROS 图里有没有别的节点发 `/control/move_*`，2.5 s 内（DDS 发现时间）有没有别人的指令；有任何一个就 `ArmBusy`。之后每个动作前、运动中每一拍都再查 ROS 图和别人的指令。

## 4. 第一次上真机（主人守急停）

上机前后**口头告诉队友**（xushenglin、手掌跟随）臂被我们占用 / 已释放。

注意：
- `stop()` 只是让驱动原地保持；**物理急停可能让臂在重力下掉落**：低位运行，下面别放东西、别放手。
- **松开物理急停之前先退出我们的进程**（`arm.close()` 或结束 assistant / console）：驱动会重新使能，我们的进程还在的话可能接着发指令。
- 从静止位到 READY 时 joint4 会转约 100°（腕部翻过来），第一次走 READY 前确认腕部周围没东西。
- 任一步不符合预期：先拍急停，记下 `arm.detail` 和 `arm.status()`，不要现场改代码重试。

0. **只读确认 + 接管**：
   ```bash
   systemctl is-active ddc-su-follow ddc-palm-follow; pgrep -af "rrt_grasp.py|follow.py|palm.sh"  # 都应 inactive / 为空
   ros2 topic info -v /control/move_j | grep -A1 "Node name"                       # 没有别的发布者
   timeout 3 ros2 topic echo --once /control/joint_states                          # 没输出 = arm_controller 没在推
   ros2 topic echo --once /feedback/arm_status | grep -A1 "ctrl_mode\|arm_status\|teach_status"
   ```
   arm_status 应为 0，teach_status 不能是 1。12-06 先看到 ctrl_mode 2 / teach_status 1（拖动示教中），之后复查是 ctrl_mode 1；不是 1 也没关系，接管会把它切到 1，但 teach_status 是 1 时接管会拒绝。臂附近清空，夹爪空载。
   **臂必须先在安全区内**（第 3 节最后一句）：12-06 复查时臂向前伸着（关节 `[0.03, 1.53, -0.70, -0.39, 0.07, -1.55]`，指尖 x ≈ 0.49 m），超出首次默认盒的 x 0.40，此时任何动作（包括回 READY）都会被拒。先由主人在示教模式下把臂拖到 READY 附近（指尖 x < 0.40、离桌面 > 2 cm），松手后再接管——接管会处理示教切回的 ctrl_mode。
   也可以接管后点控制台的「回到 READY」（`/api/ready`，代码 `Skills.recover("ready")` → `RosArm.recover`，主人 12-06 批准）：先照常 `go_pose`；只有因 `OUTSIDE_SAFETY_BOX` 被拒、且臂当前确实在安全区外时，才沿关节直线退到**第一个回到区内的点**，再照常 `go_pose`（先升到过渡高度，不贴桌面横扫）。退回那段每个下发点：每个检查点的每一项越界量（盒子 x/y/z、半径、主人区域）都不许变大（区内的点必须留在区内），总越界量必须严格变小，任何检查点都不许低于桌面 `TABLE_Z`；做不到就整段拒绝、一步不动。关节限位、接管、他人占用、跟踪误差照常检查。只能回 ready / park；Agent 每句话后的自动回 park 不走这条路，被安全区拒绝时只会回复「请点『回到 READY』」。Agent 或别的指令正在执行时按钮返回 409，不排队。
   ```python
   from ddc.ros_backend import RosArm, RosArmState
   import numpy as np
   arm = RosArm(RosArmState(), speed_scale=0.05)   # 只做占用检查；0.15 rad/s
   arm.take_over()                                 # 使能、开闸门、原地保持 5 次、等 ctrl_mode 1
   arm.status(), arm.joint_angles()
   ```
   预期：可能听到使能声，臂不动（不跳）。回滚：`arm.close()`；跳了就拍急停。
1. **空载小幅 move_j**：
   ```python
   q0 = arm.joint_angles()
   arm.move_j(q0 + [0.05, 0, 0, 0, 0, 0])   # 关节 1 转约 3°，约 0.6 s
   arm.move_j(q0)
   ```
   预期：慢慢转过去再回来，都返回 True，`arm.detail` 为空。再试中断：`arm.move_j(q0 + [0.3, 0, 0, 0, 0, 0])` 走到一半按 Ctrl-C，推流停止、臂停在最后一个点；接着 `arm.stop()`（应原地保持）、`arm.take_over()`、`arm.move_j(q0)`。然后 `from ddc import robot; arm.move_j(robot.READY_JOINTS)` 到 ready（约 20 s，0.05 档；joint4 转约 100°）。
2. **夹爪开合**（空夹）：
   ```python
   arm.set_gripper(0.08); arm.gripper_width()            # ≈ 0.08
   arm.set_gripper(0.0, force=0.5); arm.gripper_width()  # ≈ 0
   arm.set_gripper(0.08)
   ```
   回滚：`arm.set_gripper(0.08)` 张开；不响应就 `arm.close()`。
3. **单次抓放**：放一件轻、好夹的东西在 ready 前方约 0.25 m，`arm.close()` 后启动：
   ```bash
   source /root/agx_arm_ws/wrist_camera/env.sh
   DDC_ROS_SPEED_SCALE=0.15 python3 -m ddc.assistant --backend ros --i-am-at-estop --perception hybrid --text
   DDC_CONSOLE_TOKEN_REAL=... DDC_ROS_SPEED_SCALE=0.15 python3 -m ddc.console --backend ros --i-am-at-estop --perception hybrid --host 0.0.0.0 --port 8092
   ```
   （8090 是 `ddc-l2-console` 只读控制台，别撞。）启动后先在控制台点「恢复」（= 接管），再说「把<东西>拿起来放到右边」。`--backend ros` 不会在启动时 park。预期：看 → 到物体上方 → 下降 → 合爪（停在物体宽度）→ 抬起 → 放下 → 张开。回滚：急停；夹着东西时先 `set_gripper(0.08)` 再挪臂。
4. 用完退出进程（关闸门），再告诉队友臂已释放。

## 5. 重标腕部手眼（换了相机支架之后）

板子上只有 agx_arm_ros 驱动碰 CAN，所以用 `--backend ros`，不要用 `--backend real`（直连 CAN）。

1. 先备份旧结果：`cp calib/handeye.json calib/handeye.$(date +%Y%m%d-%H%M).json`。标定只覆盖 `T_flange_wrist` 这一项，`T_base_overhead` 保持不变。
2. 标定板平放在桌面上，规格写在 `calib/board.json`（见第 6 节）。
3. 主人在示教模式下把臂拖到腕部相机能看到整块板的位置，退出示教，守在急停旁。这个位姿就是名义位姿，脚本会在它附近随机走。
4. 运行：
   ```bash
   source /root/agx_arm_ws/wrist_camera/env.sh
   DDC_ROS_SPEED_SCALE=0.15 python3 -m ddc.calibrate wrist --backend ros --i-am-at-estop -n 20
   ```
   脚本先 `take_over()`（失败会打印原因和 `arm.detail` 后退出），再取当前关节为名义位姿，看不到板子就直接退出。每次 `move_j` 后停 0.6 s 再拍（臂还在晃；12-06 实测角度残差 0.64° → 0.32°），`--settle` 可改。
5. 验收：残差 < 约 3 mm / 0.5°，且保留样本 ≥ 12（不满足时退出码为 1，但仍会写 `calib/handeye.json`，要回滚就拷回备份）。不达标就把名义位姿调得让板子在图里更大再重来。
6. 注意：`RosArm` 的安全盒用的是旧 `T_flange_wrist` 里的相机位置，装了新支架后这个位置差几厘米，所以名义位姿要离盒边留足余量；重标完成后再用新的 `T_flange_wrist` 重启其他进程。
7. 耗时：`DDC_ROS_SPEED_SCALE=0.15` 时每次随机位姿的 `move_j` 约 3 s（均值，最长约 6.5 s），20 个样本通常 2 到 4 分钟。
8. 腕部重标后 `T_base_overhead` 不会自动跟着变；俯拍是经腕部串联标的（第 7 节），腕部换了就把第 7 节也重做一遍。

## 6. 标定板规格（`calib/board.json`）

现场的板子和仿真的不一样。`ddc.calibrate` 在真机后端上读 `calib/board.json`，或环境变量 `DDC_CALIB_BOARD` 指向的文件；**没有就直接退出**（规格错了，标出来的平移会整体按比例缩放），不会退回默认板。仿真始终用默认的 7×5 / 30 mm（它渲染的就是这块）；`calibrate board` 生成打印图时没有配置文件也用默认板。S100P 上 12-06 用的板子：

```json
{"squares": [12, 9], "square": 0.015, "marker": 0.01125, "dictionary": "DICT_5X5_100"}
```

`squares` 是列 × 行的格数，长度单位米（会检查 marker < square < 0.1 m，防止写成毫米），`dictionary` 是 `cv2.aruco` 里的名字。板子在图里很小时（335 在 0.45 m 外看 15 mm 格，marker 只有约 13 px），`detect_board` 会自动在 2 倍放大图上用放宽的 ArUco 参数重找，角点缩回原图再用真实内参做 PnP + LM 精修（12-06：88/88 角点、重投影 0.3 px；默认参数只认出 8–16 个）。

## 7. 俯拍 335：标定与接入

**接入**：`--backend ros` / `ros-readonly` 启动时，`calib/handeye.json` 里有 `T_base_overhead` 就加上俯拍相机（ROS 话题前缀 `/top`：`/top/color/image_raw`、`/top/depth/image_raw`、`/top/color/camera_info`，深度已对齐到彩色），没有就只有腕部相机并在日志里打 warning。**有 `T_base_overhead` 时 335 的驱动必须在跑**（`/top` 话题在发），否则进程能起来，但每次读 335（全局视角看桌面、控制台预览）都会等 5 s 后报 `overhead camera_info` 超时，什么也做不了；335 暂时不用就先把 `T_base_overhead` 从 `handeye.json` 里挪走（先备份），或者启动时设 `DDC_OVERVIEW=wrist`（全局视角改用腕部，rig 仍会订阅 `/top` 但不读它）。全局视角（`--overview` / `DDC_OVERVIEW`）默认：rig 有俯拍就用俯拍（臂停在视野外），没有才用腕部相机从示教点 `scan` 扫桌面；显式传参或设环境变量总是优先。

**标定（只读，不动臂）**：`T_base_overhead = T_base_flange · T_flange_wrist · T_wrist_board · inv(T_overhead_board)`，板子不用夹在爪上，前提是腕部已标好（第 5 节）。

1. 备份：`cp calib/handeye.json calib/handeye.before-overhead-$(date +%Y%m%d-%H%M).json`（命令只合并写 `T_base_overhead`）。
2. 板子固定在桌上、两台相机都能看到的地方，整个过程不能动。主人示教把臂拖到腕部相机能看清整块板的位置（板在图里越大越好）。
3. 运行：
   ```bash
   source /root/agx_arm_ws/wrist_camera/env.sh
   export PYTHONPATH=src:$PYTHONPATH   # 别写成 PYTHONPATH=src，会丢 env.sh 设的 ROS 路径（diagnostic_msgs）
   python3 -m ddc.calibrate overhead --via-wrist
   ```
   先用腕部相机测 12 帧板子在底座系里的位姿（法兰位姿取关节角的 FK，和 `calibrate wrist` 解 `T_flange_wrist` 用的同一个模型，不用驱动的 `tcp_pose`），打印散布；然后提示把臂拖出俯拍视野，拖好回车，再用 335 测 20 帧。两步都要求至少一半帧看到板子（角点 ≥ 1/3、重投影 < 1 px），任一步散布超过 2 mm / 0.3° 就拒绝写入（说明板、臂或相机动了；确认无误可加 `--force`），否则退出码 1、不写文件。
4. 验收：看命令输出的两行散布，都应在 1 mm / 0.1° 量级（12-06：腕部 0.16 mm / 0.07°，335 0.20 mm / 0.07°）；有旧值时会打印新旧差。最后一行 `check: ... base z p10/p25/p50` 是用新外参把 335 自己的深度换到底座系，底座 (0.25, 0) 周围 25 cm 内的点：中位数应接近 TABLE_Z（−0.008 m，12-06 实测 −0.0077），差出 1 cm 以上就别用这次结果。
5. 重启读 `calib/handeye.json` 的进程（控制台等），它们启动时才加上俯拍。

`overhead --backend ros --i-am-at-estop`（夹着板子动臂的手眼标定）只有在 rig 已有俯拍、即已有 `T_base_overhead` 时才能跑；S100P 首次标定用 `--via-wrist`。

### 7.1 335 不固定：用底座板上的两块红胶带实时配准

主人 12-06：「335 的那个东西现在没有固定的位置，只有一个大概的方位，并且是会变动的」「那两个红胶带会一直粘在那里不动」。所以 335 的外参不再只靠一次标定，而是每次读帧（最多每秒一次）重新解（`src/ddc/tapes.py`）：

- 335 深度 RANSAC 拟合桌面 → 横滚、俯仰、高度；底座黑板上的两块红胶带（离桌面约 9–10 mm）→ x、y、偏航。
- 别的红东西靠门槛排除：大小（边长 6–40 mm）和形状；高度（离桌面 5–20 mm 且和周围板面齐平：桌边红条约 2 mm、粉色键帽 26 mm、红胶带卷是环形）；两块的间距必须和量好的一致（±15 mm）、高度一致（±5 mm）。两块的左右由「画面中心看的是臂前方的桌面（底座 +x）」决定。
- **桌面胶带（主人 12-06 又在桌上贴了一块）**：`overhead_tapes` 从 2 行推广到 N 行，顺序是 `base_left`（+y）、`base_right`、`table_1`、`table_2`……；旧的 2 行文件就是底座那一对，照常可用。桌面胶带按桌面高度认（离桌面 −2～5 mm），只在底座那一对算出的位置（底座胶带被挡时用上一次的位姿）附近 5 cm 内找；看得见的锚点（至少 2 块）一起用二维最小二乘（桌面上的 Kabsch）解 x、y、偏航，3 块时报残差 `residual_mm`。桌布可能被碰，桌面胶带不和臂刚性相连：它离底座胶带算出的位置在桌面上偏了 5 mm 以上，这一帧就不用它，`dropped` 里记下，日志打一次「桌面胶带被挪了」；底座胶带始终说了算。底座胶带被臂挡住一块时，剩下那块加桌面胶带也能解（要有上一次的位姿）。12-06 20:4x 实测 20 帧，三块每帧都认出，残差最大 0.68 mm；单帧位姿最大跳动 2 块 3.4 mm / 0.37°（工作点 1.7–3.0 mm）→ 3 块 2.8 mm / 0.32°（工作点 0.7–1.4 mm）；平滑后 2 块 1.85 mm / 0.14° → 3 块 0.90 mm / 0.11°（工作点 0.8 mm）。
- 输出取最近 5 次成功解的中位数；臂挡住胶带时保持上一次的结果；中位数一次跳动超过 2 cm / 2° 打 warning「335 挪了」。每次看桌面的 `perceive` 事件带 `overhead_reg`（找到几块红、几块在板上、桌面内点比例和 RMS、间距误差、胶带高度、是否在保持、距上次成功几秒），`run.log` 里有「335 挪了」和「配准不上」。
- 启动时（`build_agent`）先读最多 10 帧配准；配不上（胶带被挡、335 转到看不见底座）就自动改用腕部相机当全局视角（打 warning）。运行中配不上只保持上一次结果，不会中途切换；抓取前的腕部近看照旧是最终依据。

**一次性量胶带**（存进 `calib/handeye.json` 的 `overhead_tapes`，N×3：底座两块（+y 在前，z 是板面高度），再是桌面上的；有它时 ros rig 就加上 335 并实时配准，优先于固定的 `T_base_overhead`）。腕部要先标好（第 5 节）。先备份 `calib/handeye.json`。

```bash
source /root/agx_arm_ws/wrist_camera/env.sh
export PYTHONPATH=src:$PYTHONPATH
# 只读（推荐）：示教模式把臂拖到腕部相机能看见胶带的位置，停稳回车；看几次都行（问「another look?」时 q 回车结束），三块都要看到
python3 -m ddc.calibrate tapes
# 或者让臂自己去：有人守着急停，臂经 move_tcp 的安全检查到 --look 的 TCP 点（俯视）看，量完回到起始关节角
python3 -m ddc.calibrate tapes --backend ros --i-am-at-estop --look "0.22,0.10,0.15;0.22,-0.10,0.15;0.26,0.0,0.15"
# 桌面胶带不用腕部量：底座两块量好后，让 335 用底座胶带配准、在桌面平面上定出桌面胶带（只读，臂别挡住底座板）
python3 -m ddc.calibrate tapes --add-table-from-overhead
# 或者手填（底座系，米）：base_left;base_right[;table_1...]
python3 -m ddc.calibrate tapes --set "x,y,z;x,y,z;x,y,z"
```

每次看 10 帧，取在一半以上帧里出现的红块（离桌面 5–20 mm 算底座板上的，−2～5 mm 算桌面上的；和周围齐平、离底座 35 cm 内）的中位数；底座上要正好两块、间距 0.1–0.5 m，桌面上的有几块存几块。`--add-table-from-overhead` 读 10 帧 335，只用底座那一对配准，把离桌面 −2～5 mm、离底座 35 cm 内、80 % 以上帧都出现的红块放到桌面平面上取中位数，接在底座两行后面写回（替换以前的桌面行；12-06 20:4x 实测 20 帧得到 table_1 ≈ (0.203, 0.042, −0.0096)，基于假设的底座坐标）。两种方式都会逐块打印（桌边别的红条若也在 35 cm 内会被一起量进来，看打印结果，不对就重来或用 `--set`）（12-06 335 量的间距约 200 mm），否则不写。`--look` 默认点 12-06 真机核过：俯视的 (0.16, ±0.10, 0.20)、(0.20, ±0.10, 0.22)、(0.24, 0, 0.22) 都无解（NO_SOLUTION），(0.22, ±0.10, 0.15)、(0.26, 0, 0.15) 能到；看不到就用只读的拖臂方式。底座胶带在 335 里是红的，在腕部 305 里（蓝光下的底座板上）是粉紫色（OpenCV H≈132、S≈92、V≈244），所以底座胶带另认 H 125–165、S≥70、V≥120 的粉紫色（蓝色的板 H≈108、钳子 H≈119 不进来）；桌面胶带只认红色。量完重启控制台。全局视角仍是 `DDC_OVERVIEW=overhead`（有 `overhead_tapes` 时默认就是它），想强制用腕部设 `DDC_OVERVIEW=wrist`。
