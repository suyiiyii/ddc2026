# 有求臂应 · 会听会动手的工作台机械臂

DDC 2026 地瓜机器人黑客松作品（队伍：有求臂应）。

一个**长了真手的语音 Agent**。它一直在工作台边旁听大家说话（alldayrec 录音转写 + 记忆），叫到它时，它从刚才的对话里推断大家接下来要做什么、要用到桌上哪些东西，再用 PiPER-X 机械臂把东西拿过来。

> A：明天初赛前得把这块扩展板焊好
> B：嗯，排针还没焊，焊完再把多出来的脚剪掉
> A：我去拿烙铁，桌上的东西先准备一下
> B：**小B，帮我们准备一下**
>
> 机械臂：「要焊排针，我把焊锡丝和斜口钳拿过来。」然后去拿。

没有人对它说「拿焊锡丝」，物品是它从对话里推出来的。做到一半有人改主意（「等等，先理线，把胶带和剪刀拿过来」），它做完当前这一步就按新意思继续。

## 架构

```
 麦克风（USB 免提）──► 语音识别（百炼流式 ASR）──► 旁听缓冲 / 唤醒词「小B」
                                                        │
 alldayrec 对话记忆（recall：最近 30 分钟 + 关键词搜以前几天）──┤
                                                        ▼
                Agent（OpenAI Agents SDK 引擎，或原生工具调用循环；OpenAI 兼容大模型）
                  工具：look / view / pick / place / point / inspect / recall / history …
                                                        │
        世界模型 WorldModel（桌上有什么、各在哪、多大、手里拿着什么；唯一真源）
          ├ 语义：预定义物品清单 + 视觉大模型找框（DDC_FAST=catalog）或 YOLOE 分割 + 后台命名
          └ 几何：深度高度图做占用、避障、变化检测（occupancy）
                                                        │
        规划层 planning：从哪夹、放到哪能放下（含放下间距、手指扫过区）；IK / 可达性检查
                                                        │
        技能层 Skills（只依赖 ddc.interfaces，仿真和真机同一份代码）
                                                        │
        后端：RosArm（真机，经 agx_arm_ros 驱动，带安全区 / 限速 / 跟踪误差 / 接管）
              或 MuJoCo 仿真（SimArm + 仿真 RGB-D 相机）
                                                        │
                       语音合成（百炼流式 TTS）──► 喇叭
```

| 层 | 代码 | 说明 |
|---|---|---|
| 语音 | `src/ddc/voice.py`、`src/ddc/console.py` | 旁听模式下一直收音，叫到「小B」（ASR 常写成 小臂 / 小毕 / 小度…，表在 `voice.WAKE_WORDS`）才开一轮，带上这段时间的对话；含「停」立即急停 |
| 记忆 | `src/ddc/memory.py` | 接 alldayrec（`ALLDAYREC_URL`），给 Agent 的 `recall` 工具用；不设就不接 |
| Agent | `src/ddc/agent.py`、`src/ddc/sdk_engine.py` | `DDC_AGENT_ENGINE=sdk` 用 OpenAI Agents SDK（流式开口、中途插话）；`native`（默认）是自写的工具调用循环。回复按「当面说话」写，坐标和编号只显示不念 |
| 感知 | `src/ddc/world.py`、`catalog.py`、`occupancy.py`、`yoloe.py`、`geomperception.py` | 世界模型由感知持续更新，只描述现在、不做预测。清单模式下语义只回答「清单里的东西各在哪」，几何高度图只管占用和变化；抓前腕部相机凑近复检 |
| 规划 | `src/ddc/planning.py`、`feasibility.py`、`kinematics.py` | 规划器的经验规则是建议：不满足时返回风险，模型可以带理由越过；IK 无解、关节限位和硬件安全层不能越过 |
| 技能 / 接口 | `src/ddc/skills.py`、`interfaces.py`、`manipulator.py` | L1 接口 `grasp` / `release_at` / `move_to` / `stop` / `state` |
| 后端 | `src/ddc/ros_backend.py`、`src/ddc/real/`、`src/ddc/sim/` | `--backend sim | real | ros-readonly | ros`；真机安全区和接管流程见 [docs/real-arm.md](docs/real-arm.md) |
| 控制台 | `src/ddc/console.py` | 浏览器看相机画面、Agent 每一步、字幕，文字 / 语音输入，急停 / 恢复；只用标准库 |
| 运行日志 | `src/ddc/runlog.py`、`trace.py` | 每次启动写 `runs/<时间>/`，可逐句回放 |

**仿真只模拟硬件**：应用代码只拿真机也给得出的东西（彩色 + 对齐深度 + 内参、机械臂状态、夹爪反馈）。仿真相机按现场机位放，深度加了真机那样的噪声和空洞，外参在仿真里也走手眼标定。MuJoCo 的分割和物体真值只给测试和评测用，`tests/test_sim_boundary.py` 守住这条线。

## 硬件

| 设备 | 用途 |
|---|---|
| RDK S100P | 主控：跑 Agent、控制台、感知、ROS 2 驱动和 alldayrec 记忆服务 |
| 松灵 PiPER-X 六轴臂 + 两指夹爪 | 执行；经队友的 ROS 2 栈（`agx_arm_ros`）驱动，CAN 直连路径（`--backend real`，pyAgxArm）也保留 |
| Orbbec Gemini 305（腕部） | 主要的全局视角（每句话开头到示教的扫描位看一眼）和抓前近景复检 |
| Orbbec Gemini 335（俯拍） | 固定全局视角；需要 `calib/handeye.json` 里有 `T_base_overhead` 才接入，现场没做自动外参 |
| USB 免提（杰理方案） | 收音和播放；播放时固件会压麦，结尾补一段静音避免卡死 |
| RDK X5 | 备用板，跑过仿真和测试 |

**BPU 上跑什么**：

- YOLOE-11s-seg-pf（无提示词版，S100P 预装的 `.hbm`）：快层的分割和抓前近景复检（`src/ddc/yoloe.py`，板上用 `hbm_runtime`，仿真用同一模型导出的 ONNX）。
- 工具词表版 YOLOE（65 类，我们用 OpenExplorer 3.7.0 编译成 nash-m 的 `.hbm`）：比预装版快、名字更贴近工位物品，但名字还不能直接信，见 [docs/bpu-vocab.md](docs/bpu-vocab.md)。
- 队友抓取 / 跟随栈里的 Grasp-Anything、手掌检测、Depth-Anything-V2-Small 也编译成了 `.hbm` 放到板上（板上测速约 1.4 / 1.1 / 6.6 ms 一帧）；这些模型在队友的代码里加载，不在本仓库。
- 大模型（对话、视觉找框、命名）和语音识别 / 合成走云端 API，不在板上。

## 快速开始

### 仿真（笔记本即可，Python 3.10）

```bash
uv sync --extra sim --extra sdk
scripts/fetch_yoloe_onnx.sh          # 打印怎么从 Ultralytics 官方权重导出 models/yoloe-11s-seg-pf.onnx（需要一台能装 PyTorch 的机器）

export DDC_LLM_BASE_URL=https://<openai-compatible-gateway>/v1 DDC_LLM_API_KEY=... DDC_LLM_MODEL=...   # 对话模型，要支持工具调用
export DDC_VLM_BASE_URL=$DDC_LLM_BASE_URL DDC_VLM_API_KEY=$DDC_LLM_API_KEY DDC_VLM_MODEL=...          # 视觉模型
export DASHSCOPE_API_KEY=...         # 可选：语音识别 / 合成（不设就只能打字）

DDC_AGENT_ENGINE=sdk DDC_FAST=catalog uv run python -m ddc.console --backend sim --scene real
# 打开 http://127.0.0.1:8080/ ，在输入框打字，或勾「旁听」后说话
```

`--scene real` 是按现场物品建的仿真桌面（焊锡丝、镊子、斜口钳、剪刀、胶带…）。不联网的检查：`uv run pytest -q`（测试不调用任何真实服务）。

### 真机（RDK S100P）

照 [docs/real-arm.md](docs/real-arm.md) 做，**必须有人守着急停**。概要：先只读确认没有别的进程在用臂，示教 `scan` / `park` / `hand_over` 点位，source 好 ROS 2 环境（第 4 节），然后

```bash
DDC_CONSOLE_TOKEN_REAL=... python3 -m ddc.console --backend ros --i-am-at-estop --host 0.0.0.0 --port 8092
```

在控制台点「恢复」接管后才会动。不加 `--i-am-at-estop` 不会启动。现场上手顺序、标定和降级方案见 [docs/demo.md](docs/demo.md)。离线安装（板子没网时）：`bash scripts/install_rdk.sh`；接线后先跑 `python3 -m ddc.selfcheck`。

## 关键开关

| 变量 | 取值（默认） | 作用 |
|---|---|---|
| `DDC_AGENT_ENGINE` | `native` / `sdk` | 对话引擎；`sdk` = OpenAI Agents SDK，流式开口、中途插话 |
| `DDC_FAST` | `yoloe` / `geometry` / `catalog` | 世界模型快层：YOLOE 分割 / 深度占用优先 / 预定义物品清单（`calib/catalog.json`，`DDC_CATALOG` 可换） |
| `DDC_CATALOG_MODEL`、`DDC_NAMER_MODEL` | `qwen4-max` | 清单找框 / 后台命名用的视觉模型 |
| `DDC_OVERVIEW` | `overhead` / `wrist` | 全局视角来自俯拍 335 还是腕部 305（有俯拍外参或 `overhead_tapes` 时默认 overhead；有胶带时 335 位姿按底座板两块红胶带实时解，启动配不上自动改 wrist，见 docs/real-arm.md 7.1） |
| `DDC_CLOSEUP` | `on` / `off` | 抓前腕部相机凑近复检 |
| `DDC_AGENT_IMAGE` | `on` / `off` | 对话模型每轮是否看一张带编号的全局图 |
| `DDC_LISTEN` | `off` / `on` | 控制台启动即开旁听 |
| `DDC_PICK_CONFIDENT` | `0.5` | 名字置信度低于它时先确认或凑近看 |
| `DDC_AUTO_PARK` | `on` / `off` | 每句话结束是否回 park 让出俯拍视野 |
| `DDC_GRASP_NET` | `off` | 抓空后用 GR-ConvNet 给备选抓取点（目前只在仿真验证） |
| `DDC_ROS_SPEED_SCALE` | `0.25`（上限 0.3） | 真机关节速度系数 |
| `DDC_REACH_M`、`DDC_TRANSIT_Z`、`DDC_MAX_RADIUS` | `0.50`、`0.10`、`0.58` | 规划常用半径、移动高度、真机硬限半径（米） |
| `DDC_FINGER_EXT_M` | `0` | 指尖加长套长度，装套之前必须先设 |
| `DDC_LLM_*`、`DDC_VLM_*` | — | 对话 / 视觉模型的 OpenAI 兼容接口 |
| `DASHSCOPE_API_KEY`、`DDC_TTS_*`、`DDC_AUDIO_IN/OUT` | — | 语音识别 / 合成、ALSA 设备 |
| `ALLDAYREC_URL`、`ALLDAYREC_TOKEN` | — | 对话记忆服务 |
| `DDC_CONSOLE_TOKEN_SIM` / `_REAL` | — | 控制台监听非本机地址时必填 |

完整列表见 [docs/demo.md](docs/demo.md) 第 4 节和 `src/ddc/backend.py`。密钥只从环境变量读，仓库里没有。

## 演示台本与回放

台本 [docs/demo-script-solder.txt](docs/demo-script-solder.txt)：焊板子 → 叫小B准备 → 改主意理线。不想现场说话时，把台本当「旁听到的对话」逐句送进控制台：

```bash
DDC_AGENT_ENGINE=sdk uv run python -m ddc.console --backend sim --scene real --port 8098
uv run python -m ddc.script docs/demo-script-solder.txt --url http://127.0.0.1:8098   # 走 POST /api/hear，和真麦克风同一路
```

事后回放某次运行：

```bash
uv run python -m ddc.trace runs/<时间>          # 每句话和耗时汇总
uv run python -m ddc.trace runs/<时间> u002     # 某一句的完整时间线（模型调用、工具、世界模型变化）
```

记忆演示用的 alldayrec 历史是**全部虚构**的一周对话，在 [mock/alldayrec/](mock/alldayrec/README.md)。

## 赛前已有和现场新增

黑客松 12-05 13:00 开赛。本仓库 11-21 建立：开赛前有 69 个提交，开赛后到提交时又有 230 多个提交（`git log --before / --after '2026-12-05 13:00 +0800'`）。

**赛前已有**（11-21 → 12-05，只在仿真和笔记本上，没碰过真机）：

- PiPER-X 的 MuJoCo 模型、工作台场景、仿真 RGB-D 相机；仿真抽屉取物和示教回放。
- 按键说话的语音助手原型（ASR / TTS，云服务挂了就降级）、语音急停。
- ChArUco 手眼标定脚本（俯拍 eye-to-hand、腕部 eye-in-hand）、RDK X5 离线安装和自检。
- 跨对话声纹归并的 QUBO 写法和 metis 客户端（`src/ddc/qubo/`）。
- alldayrec 是更早的个人项目（录音、转写、声纹、摘要），这次硬分叉进 `vendor/alldayrec/`。

**现场新增**（12-05 13:00 之后，都在 RDK S100P 和真机上做）：

- **接上真机**：通过队友的 ROS 2 栈（`agx_arm_ros`）驱动 PiPER-X，加上安全区、限速、跟踪误差检查和接管；腕部 Gemini 305 接入感知；俯拍 335 靠底座两块红胶带实时配准。
- **看懂桌面**：预定义物品清单 + 视觉大模型找框（`DDC_FAST=catalog`），清单按现场桌上的实物逐样补；BPU 上跑 YOLOE 分割，另用 OpenExplorer 编了 65 类工具词表版 YOLOE；世界模型改成快照模式（见下面「测试结果」和 [AI 开发记录](docs/ai-native.md)）。
- **听和说**：一直旁听、叫「小B / 小臂」开一轮（把 ASR 常见的错字也收进唤醒词表），流式 TTS 边合成边播，「别说了」打断播报；播报换成豆包复刻的队伍音色（双向流式，常开连接）。
- **记忆上板**：alldayrec 服务端搬到 S100P，现场录音实时上传；Agent 的 `recall` 工具接进来；演示历史库换成本队三人（只用昵称）。
- **队友流程当工具**：把队友的抓放、抽屉开关、整理桌面脚本包成 Agent 工具（`DDC_PROFILE=xsl`），原脚本一行不改。
- **控制台和表情屏**：浏览器里看相机、深度图、识别框、Agent 每一步和字幕；HDMI 表情页跟着控制台状态切换。
- **量子算力**：用 metis CIM 在 50 个真实声纹窗口上跑了对照（见 [docs/quantum-usage.md](docs/quantum-usage.md)）。

## 成员贡献

| 成员 | 负责 | 做了什么 |
|---|---|---|
| suyiiyii | L2 软件 | Agent、世界模型和感知、规划、语音、控制台、记忆接入、仿真；本仓库绝大部分代码 |
| xushenglin | L0 / L1 机械臂 | S100P 上的 ROS 2 底层：PiPER-X 驱动、腕部 305 节点和手眼标定、Grasp-Anything 抓取、抽屉和整理桌面流程脚本 |
| toby（队长） | L0 视觉与结构、展示 | 俯拍 335、量子算力方案 A、现场工具识别实验、夹爪加长件、HDMI 表情素材、路演 PPT 和演示视频 |

## 测试结果

成功和失败都写上，数字都来自现场运行记录。

| 测什么 | 条件 | 结果 |
|---|---|---|
| 单元 / 回归测试 | `uv run pytest`，笔记本上跑，仿真后端 | 12-07 05:1x 在 main `078116b` 上跑：655 通过、2 失败（`test_agent_midlevel::test_shadows_are_bounded_by_what_the_camera_saw_through`、`test_selfcheck::test_main_reports_failures`，原因还没查）、12 跳过、1 个预期失败（xfail），用时 6 分 24 秒 |
| 视频剧本全流程（仿真） | `--scene real`，按剧本四句话依次说 | 3 句通过：改计划后备料 117 s、「再拿一卷焊锡」38 s、「今天做到哪一步」9 s；「帮我收一下」太开放，4 分钟没做完 |
| 记忆检索 | S100P 上的 alldayrec，`recall` 三个问题 | 每次 0.06–0.18 s，答对「新焊锡丝放哪」「今天做到哪一步」 |
| 播报首包 | S100P，豆包双向流式，连接已建好 | 0.24–0.29 s（百炼 0.38–0.45 s） |
| 清单识别 | 真实帧，视觉大模型一次找全清单 | 每次 4–9 s |
| 真机抓放（我们自己的抓取栈） | 12-06 19:00–21:00 | pick 2/12、place 2/5；14 次失败中有 7 次来自世界模型的跨时记忆，于是改成快照模式，真机抓放改走队友流程 |
| 真机抓放（队友流程） | 同一时段 | 19:27、19:32、20:09、20:48 四次成功；唯一一次失败是 CPU 满载导致转发停了 |
| 真机端到端 | 12-06 下午，「把胶带拿上来」 | 一句话约 1–2 分钟，慢在动作限速和每次 5–15 s 的视觉大模型 |
| 量子声纹归并 | 49 个有效的真实声纹窗口 | CIM Ultra 平均 ARI 0.822，平台 SA 0.757；7 次 Ultra 运行都比 SA 慢，其中 6 次慢 2–6 倍 |

## AI 原生开发记录

整个仓库都是和 AI 编码 Agent 一起写的：suyiiyii 用语音或文字提需求、在真机上看效果、拍板取舍，Agent 写代码和测试、在板上部署、记录结果。不少提交信息直接引了 suyiiyii当时的原话。三条从需求一直走到实机验证的完整链路，见 [docs/ai-native.md](docs/ai-native.md)。

## 局限和已知问题

说实话：

- **真机验证范围小**。真机上做过的是少量物品（焊锡丝等）的抓放，不能外推到任意物品；抽屉柜整套动作主要在仿真里验证。清单感知（`DDC_FAST=catalog`）是比赛第二天才加的，真机上还在调。
- **慢**。12-06 下午真机实测一句「把胶带拿上来」端到端约 1–2 分钟：动作限速（0.25）、视觉大模型每次 5–15 s、动作被拒后模型反复重试、回复长挡住下一句。
- **薄的东西夹不住**。指尖最低停在桌面上方 5 mm，识别和安全检查用的桌面高度还没统一，1–2 cm 高的胶带卷、钳子会抓空。
- **细小工具认不准**。预装 YOLOE 是通用词表，镊子、焊锡丝这类没有对应类别；名字靠清单和视觉大模型。镊子在清单里标成不可抓。
- **依赖网络**。对话、视觉、语音都走云端 API，断网时 Agent 不能工作，板上只剩 YOLOE 分割和机械臂本身。
- **唤醒词靠 ASR 文本匹配**，会把「小B」听成别的字（已把常见错字加进表），也可能误触发。
- **真机 `stop()` 是驱动层的原地保持**，不是断电急停；物理急停是硬件按钮。
- 俯拍 335 的外参要手工标定，现场没做自动外参，真机演示主要用腕部相机当全局视角。
- 量子算力（metis）只用在**离线**的跨对话声纹归并原型，没接进实时流程，见 [docs/quantum-usage.md](docs/quantum-usage.md)。

## 量子算力（数耀量生 metis）

跨对话声纹归并写成带约束的 QUBO，交给 metis 的 SA / CIM 求解，与 alldayrec 现有贪心对比。客户端在 `src/ddc/qubo/`，凭据只从 `METIS_API_KEY` 读：

```bash
uv run python scripts/metis_voice.py               # 离线复现：核对已记录的 CIM 任务，不联网
uv run python scripts/metis_voice.py --submit sa   # 需要 METIS_API_KEY；CIM 会扣团队额度，只能显式 --submit cim
```

数据（`data/metis/`）只有脱敏后的两两相似度，没有声纹和人名。结果和方法见 [docs/quantum-usage.md](docs/quantum-usage.md)、[docs/quantum.md](docs/quantum.md)。

## 更多文档

[docs/real-arm.md](docs/real-arm.md) 真机接管与安全区 · [docs/demo.md](docs/demo.md) 演示与现场手册 · [docs/drawers.md](docs/drawers.md) 抽屉零件箱 · [docs/bench.md](docs/bench.md) 回归基准 · [docs/grasp-net.md](docs/grasp-net.md) 抓取网络对照 · [docs/bpu-vocab.md](docs/bpu-vocab.md) BPU 工具词表 · [docs/plan.md](docs/plan.md) 赛前计划

## 致谢与第三方

- **队友**：xushenglin 搭了 S100P 上的 ROS 2 底层（PiPER-X 驱动、腕部相机节点、手眼标定、Grasp-Anything 抓取和抽屉流程脚本），本仓库的真机后端读写的就是他的话题和服务；toby 做了量子算力方案 A（`src/ddc/arrange.py` 的出发点）、现场工具识别实验、夹爪加长件和路演材料。
- **alldayrec**（`vendor/alldayrec/`，MIT）：对话录音、转写和记忆服务，硬分叉自 <https://github.com/suyiiyii/alldayrec>。
- **模型**（权重都不随仓库分发，由脚本从官方来源获取或导出）：
  - YOLOE-11s-seg-pf，Ultralytics，AGPL-3.0；
  - GR-ConvNet Jacquard 权重，skumra/robotic-grasping，BSD-3-Clause（可选的抓空重试）；
  - Grasp-Anything（andvg3/Grasp-Anything，代码 MIT，权重未声明许可）、Depth-Anything-V2-Small（Apache-2.0）：只在队友的板上栈里用，本仓库不含、不分发；
  - 对话、视觉、语音模型通过云端 API 调用。
- **厂商代码与素材**：PiPER-X 的 MuJoCo 模型由 agilexrobotics/agx_arm_urdf（MIT）转换；D-Robotics YOLOE 示例的前后处理（Apache-2.0）；pyAgxArm、pyorbbecsdk2 作为依赖安装、不在仓库里；仿真物品网格来自 YCB / Google Scanned Objects / Sketchfab（CC BY 4.0，每件的 `SOURCE.md` 写明作者和改动）。

逐项许可见 [THIRD_PARTY.md](THIRD_PARTY.md)。

## 许可证

AGPL-3.0-only，见 `LICENSE`（因为快层用的 YOLOE 权重和导出代码来自 Ultralytics，是 AGPL-3.0）。

---

## English

**有求臂应** (a pun on "ask and it answers", with 臂 = arm) is a voice agent with a real hand, built for the DDC 2026 D-Robotics hackathon. It overhears the team at the workbench (speech recognition plus [alldayrec](https://github.com/suyiiyii/alldayrec) conversation memory). When someone says "小B, get things ready for us", it infers from the conversation what the team is about to do and which tools that needs, then fetches them with a PiPER-X arm. Nobody names the items.

Stack: voice (cloud ASR / TTS, wake word) → agent (OpenAI Agents SDK or a native tool-calling loop, any OpenAI-compatible LLM) → world model (a predefined item catalog found by a vision LLM, plus a depth height map for occupancy; YOLOE-11s-seg on the RDK S100P BPU) → planning and IK → skills → `RosArm` on the real arm, or a MuJoCo sim that only simulates the hardware. Hardware: RDK S100P, PiPER-X, Orbbec Gemini 305 (wrist) and 335 (overhead), a USB speakerphone.

Quick start (sim, Python 3.10): `uv sync --extra sim --extra sdk`, export `models/yoloe-11s-seg-pf.onnx` as `scripts/fetch_yoloe_onnx.sh` describes, set `DDC_LLM_*` / `DDC_VLM_*`, then `DDC_AGENT_ENGINE=sdk DDC_FAST=catalog uv run python -m ddc.console --backend sim --scene real` and open http://127.0.0.1:8080/. Replay the demo conversation with `uv run python -m ddc.script docs/demo-script-solder.txt --url http://127.0.0.1:8080`. Real arm: [docs/real-arm.md](docs/real-arm.md), with someone at the e-stop.

Limits: tested on the real arm with a handful of objects only; one request takes 1–2 minutes end to end; thin objects (under ~2 cm) are often missed; everything except YOLOE runs on cloud APIs. Licence: AGPL-3.0-only; third-party licences in [THIRD_PARTY.md](THIRD_PARTY.md).
