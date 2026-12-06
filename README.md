# ddc2026

DDC 2026 地瓜机器人黑客松：工作台机械臂助手（PiPER-X + Gemini 335/305 + RDK S100P 主控，RDK X5 第二块）。

- 计划与任务清单：[docs/plan.md](docs/plan.md)
- 抽屉零件箱：[配置、仿真验收与真机闸门](docs/drawers.md)
- 厂商 SDK 离线包：`vendor/`（不进 git，见 `vendor/README.md`）

## 控制台（M1）

浏览器里看俯拍 / 腕部画面、Agent 每一步（想法 → 调用的技能 → 结果），输入指令，急停 / 恢复。只用标准库。

```bash
# 板子上（X5 仿真）：先 set -a; . ~/ddc.env; set +a; source scripts/env.sh
python3 -m ddc.console --backend sim                                  # 只本机：http://127.0.0.1:8080/（--perception world）
python3 -m ddc.console --backend sim --perception vlm                 # 旧路径对照：每次 look 整图问视觉大模型
DDC_CONSOLE_TOKEN_SIM=... python3 -m ddc.console --host 0.0.0.0       # 局域网：http://<板子IP>:8080/?token=...
# S100P 只读真机（腕部相机 + 机械臂状态，只订阅 ROS 话题、不发布）：
DDC_CONSOLE_TOKEN_REAL=... python3 -m ddc.console --backend ros-readonly --perception hybrid --host 0.0.0.0 --port 8090
```

页面顶部横幅和标签页标题按 `--backend` 标明在操作哪套：仿真「仿真 · MBA」（蓝）、只读真机「真机 · S100P · 只读」（红）、真机「真机 · S100P」（红色条纹，更醒目）。仿真和真机的 token 分开（`DDC_CONSOLE_TOKEN_SIM` / `DDC_CONSOLE_TOKEN_REAL`），仿真链接打不开真机；两个都没设时暂时回退旧的 `DDC_CONSOLE_TOKEN` 并打一行警告，ddc-ops 的 `secrets.env` 加上新 key 后删掉这个回退。真机 ROS 相机只在有网页开着视频流或正在处理一句话时订阅，空闲 `DDC_CONSOLE_IDLE_S`（默认 10）秒后退订省 CPU（`/api/state` 的 `cameras_paused` 可看）。空闲时（没人说话）预览只在有网页开着视频流时渲染，打开页面立即刷新；快层（YOLOE + 世界模型更新）降到每 `DDC_CONSOLE_IDLE_FAST_S`（默认 5）秒一次，说话和动作时照旧立即更新。

Agent 工具：`look`（编号 A、B、C… 跨轮不变）、`pick`（认不准先 `inspect` 或问人）、`place(where)`（`user` 放到桌上靠近人的一侧、九宫格方位按俯拍画面、`back`、`slot_N`、`next_to:编号`、`x,y`）、`point`、`inspect`、`go_home`、`recall`。L1 接口 v2（`grasp` / `release_at` / `move_to` / `stop` / `state`）见 `src/ddc/manipulator.py`；仿真里由 `Skills` 实现，真机（M2）改为调用队友的 ROS 2 技能。

## 世界模型（World Model）

世界模型是机器人对当前工作台的共享状态：有哪些物体、各在哪、多大、叫什么、手里拿着什么。它由感知持续更新，是识别、Agent、控制台、日志共用的唯一真源，**只描述现在，不做预测**（状态估计意义上的世界模型，不是 Cosmos 那种预测型）。代码：`src/ddc/world.py` 的 `WorldModel`。

- **物体**：一条带稳定编号（A、B…）的记录（`Track`）：位置、尺寸、名字、类别、属性、名字置信度、最后看到的时间和来源帧。
- **快层**（`YoloeFastPerception`）：分割 + 跟踪，只出几何。真机和仿真是同一个类、同一个模型：YOLOE-11s-seg-pf（无提示词版），板子上跑 S100P BPU 的 `.hbm`，仿真在笔记本上跑导出的 ONNX（onnxruntime，Mac 上走 CoreML，一帧约 50 ms），只用掩码、不用它的名字；去掉背景、重复掩码、桌面范围外的和机械臂自身（按机械臂报告的位姿）。按 3D 位置（远距离移动再看外观）关联已有物体；新出现、被别人挪远的物体标为待命名；被机械臂挡住的不算消失。
- **慢层**（`Namer`）：后台把待命名物体的特写拼成一张带编号的图，调一次 qwen4-max（`DDC_NAMER_MODEL` 可换），写回名字。
- **版本**：世界模型每变一次加 1。

**仿真只模拟硬件**：应用代码只拿真机也给得出的东西——相机帧（彩色 + 对齐深度 + 内参）、机械臂状态、夹爪反馈。仿真相机按现场全览 335 的机位放（离桌 33.9 cm、光轴偏竖直 47.1°，从人这一侧斜看机械臂；`DDC_SIM_OVERHEAD="x,高度,倾角"` 可调，x=0.59 m 是按照片估的），深度加了真机那样的噪声和空洞（有效率约 86% / 腕部 91%）；俯拍外参在仿真里也走和真机一样的手眼标定（夹爪拿标定板，`sim.world.calibrated_overhead`）。MuJoCo 分割渲染、物体真实位姿、相机真值位姿只给测试和评测（`scripts/eval_perception.py`），`tests/test_sim_boundary.py` 守住这条线。

YOLOE 的 ONNX 不进 git，自己导出：`scripts/fetch_yoloe_onnx.sh` 打印步骤——在一台装得了 PyTorch 的 Linux 机器上下载 Ultralytics 官方 `yoloe-11s-seg-pf.pt`，用 `scripts/export_yoloe_onnx.py` 导出（输出布局和板子 `.hbm` 一致），放到 `models/`。队内捷径：`scripts/fetch_yoloe_onnx.sh --fetch` 从队里的构建机直接拷（带 sha256 校验）。YOLOE 权重和导出脚本里改写自 Ultralytics 的部分是 AGPL-3.0，见 `THIRD_PARTY.md`。

**全局视角**（`--overview` / `DDC_OVERVIEW`；没设时 rig 有俯拍相机就默认 `overhead`（仿真、`real`；`ros` / `ros-readonly` 在 `calib/handeye.json` 有 `T_base_overhead` 时才接上 335，见 `docs/real-arm.md` 第 7 节），没有才默认 `wrist`，显式设置优先）：`wrist` 用腕部相机当全局——每句话开头机械臂走到示教的扫描位 `scan`（真机必须先示教 `python -m ddc.poses record scan`，没有就拒绝启动；仿真默认关节 `[0,40,-60,80,0,-165]°`：相机在夹爪前方、离桌约 36 cm、偏竖直 18°）。句子里有「停」、旁听到的闲聊、急停、机械臂报错、手里拿着东西时都不去扫描位，拍一帧进快层，相机位姿 = 当前法兰位姿 × 手眼标定的 `T_flange_wrist`（仿真也走标定，`sim.world.calibrated_wrist`），拍完直接去抓，句末照旧回 park；耗时记在 run log 的 `perceive.scan_s`。**抓前近景复检**（`DDC_CLOSEUP=on|off`，默认 on）：每次抓取前腕部相机移到目标上方约 19 cm 只跑 YOLOE 看一帧，按全局视角里该物体的点投影找回同一物体，用近景的点和几何规划这次抓取；找不回、只认出一部分就用全局的，记 `close_up`。搬运时手腕锁定抓起时的朝向，下降最后 3 cm 单独一段慢速。**开发档开关**（默认值即现行行为）：`DDC_PICK_CONFIDENT`（0–1，默认 0.5）名字置信度低于它时 pick 先让人确认或 inspect，调低就少问；`DDC_AUTO_PARK=on|off`（默认 on）设 off 后每句回复结束时仍放下手里的东西，但不再回 park、也不再为此重新看一遍桌面。

Agent 每轮把世界模型清单放进系统提示，`look` 直接读它，不再每次问视觉大模型；描述对不上名字时 `resolve` 让视觉大模型在当前编号图上挑一次。`--perception` 选项：`world`（仿真默认）、`color`、`vlm`（按需整图识别，留作对照）、`yoloe`、`hybrid`（板子）。

每句话结束时手里不留东西：模型没放下的，Agent 自己放（先放到用户要的位置，再放到用户面前，最后放回原处），回复里说放哪了；然后机械臂回 park 让出俯拍视野，快层再看一眼（指给人看的 `point` 之后、只读和抽屉模式除外）。`user`、「我的…」是一片区域：选中的点够不着时，在用户区域里换最近的空位再试；精确的 `x,y` 够不着照旧失败。

每次启动写 `runs/<时间>/`：`events.jsonl`（每步）、`llm.jsonl`（每次模型调用，图片存 `frames/`，不记密钥）、`world.jsonl`（世界模型每次变化）、`frames/`、`run.log`。每句话结束有一条耗时汇总。回放一句话：

```bash
python -m ddc.trace runs/20261205-203956          # 每句话和耗时汇总
python -m ddc.trace runs/20261205-203956 u002     # 这句话的完整时间线
```

## 量子算力（数耀量生 metis）

用在跨对话声纹归并，说明见 [docs/quantum-usage.md](docs/quantum-usage.md)。客户端在 `ddc.qubo`：`metis()` 只用 SA（`qubo.solve(..., "metis")` 和对照表走这里，不扣额度）；CIM 会扣团队额度，只能显式调用 `submit(M, "cim")`，例如下面的 `--submit cim`。凭据只从环境变量读，仓库里没有：

| 变量 | 含义 |
|---|---|
| `METIS_API_KEY` | 必填。metis 控制台「API 密钥」页新建的团队密钥；不设时 `qubo.solve(..., "metis")` 自动改用经典解，原因写「metis 未接入」 |
| `METIS_BASE_URL` | 可选，默认 `https://metis.quantsparkle.cn` |

```bash
uv run python scripts/metis_voice.py               # 离线复现：核对已记录的 CIM 任务，不联网
export METIS_API_KEY=...                           # 下面两条会真的调用平台
uv run python scripts/metis_voice.py --submit sa   # 同一道题交给 metis SA
uv run python scripts/metis_voice.py --submit cim  # 交给 CIM Fast，扣 10 次采样
```

测试不会碰真平台：`tests/conftest.py` 在每个测试前清掉 `METIS_API_KEY` 和 `METIS_BASE_URL`。

## 许可证

AGPL-3.0-only，见 `LICENSE`（选它是因为快层用的 YOLOE 权重和导出代码来自 Ultralytics，是 AGPL-3.0）。第三方组件和素材各自的许可证见 `THIRD_PARTY.md`：模型权重不随仓库分发，由脚本从官方来源获取。
