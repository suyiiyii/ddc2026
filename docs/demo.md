# 演示脚本与现场手册

更新：2026-11-26。抽屉为主演示；桌面「找、指、拍」保留作备选。命令在仓库根目录执行；板子（S100P 或 X5）上先加载部署环境。

## 1. 主演示：底排三格（约 3 分钟）

箱口距底座中心 400 mm，三格各放一件轻、冷态、易夹的道具；例子用三块不同颜色的 30 mm 方块。保持观众在运动区外，物品放到现场验证过的交接区后再取。先按 [抽屉实机验收条件](drawers.md#真机放行条件) 逐格低速验收；未验收不执行该格。

| # | 说的话 | 预期动作 |
|---|---|---|
| 1 | 「小臂，红色方块在哪？取出来放到交接区。」 | 查清单 → 打开底排左格 `r1c1` → 取物 → 放到交接区 → 关回。 |
| 2 | 「把蓝色方块也拿出来。」 | 底排中格 `r1c2` 完整走一轮；上一格确认合上才开始。 |
| 3 | 「再拿黄色方块。」 | 底排右格 `r1c3` 完整走一轮。三格都关回，主演示结束。 |

**可选加分项：只试第二排右格 `r2c3`，且永远放在上述三格之后。** 额外道具是一块 30 mm 方块，按[右格验证条件](drawers.md#可选加分第二排右格-r2c3)摆放。「再把第二排右边的白色方块拿出来」→ 单独开、取、交接、关。仅在右格真机上以独立示教轨迹通过空载和带件验收后才做；未通过、峰值超过 122 mm 或时间不足，直接跳过。第二排不替代任何底排格。

现场建议用文字输入，减少展区误唤醒。实机已固定、三格闭合、夹爪空、臂在 `ready` 后才启动抽屉模式：

```bash
set -a; . ~/ddc.env; set +a
python3 -m ddc.assistant --backend real --drawers --confirm-drawer-start --perception color --text
```

抽屉模式不运行桌面识别和 `park`。若抽屉卡住、夹空或急停，不转去下一格；停下并由操作者检查，故障后人工复位再重启。**备选桌面模式只在移走箱子并重新检查工作区后启用**；不方便移动时，直接讲解仿真。

### 备选：桌面找、指、拍

台面：机械臂底座居中靠后，Gemini 335 架在台面正上方，工具盒放在右前方。被找的东西放在离底座 15–42 cm 的半圆环内，高度不超过 6 cm（这是 PiPER-X 竖直向下够得到的范围，仿真实测）。

| # | 说的话 | 预期动作 | 看点 |
|---|---|---|---|
| 1 | "小臂，螺丝刀在哪？指给我看" | 臂先让开俯拍视野，再把夹爪悬停在螺丝刀正上方 | 自然语言 → 视觉大模型 → 3D 定位 |
| 2 | "给这块板子拍张特写" | 腕部相机下降到 6–12 cm 处拍照，照片存到 `recordings/photos/` | 双相机分工 |
| 3 | "把镊子递给我" | 抓起镊子 → 移到交接位 → 松开 | 抓取（加分项） |
| 4 | "刚才镊子去哪了？" | 回答"递给你了"，不动 | 机械臂操作日志 |
| 5 | "我们刚才说焊接进度到哪了？" | 引用最近 30 分钟的对话录音回答 | alldayrec 记忆 |
| 6 | "把红色的放回工具盒一号格" | 抓起 → 放进示教好的 `slot_1` | 示教格位 |

启动：

```bash
set -a; . ~/ddc.env; set +a        # 密钥文件放在仓库外，见第 4 节
python3 -m ddc.assistant --backend real --voice --tts
```

持续收音，不用唤醒词：每句话由大模型判断是不是对小臂说的，闲聊会被忽略（终端打印"不是对我说的"）。终端会打印听到的文字、每次工具调用及其结果、各步耗时和回复内容。

- **急停**：机械臂动作时说"**停下**"（单个"停"字太短，语音识别可能不出字），或在终端按 **Ctrl+C**，或按机械臂上的急停按钮。急停后其他指令一律忽略，说或输入"**恢复**"才会再动。真机恢复时机械臂可能下坠，第一次恢复请扶住。
- 现场太吵、闲聊误触发：改用 `--voice --wake 小臂`，只处理带"小臂"的句子（同音的"小B""小比"等也算）；再不行用 `--ptt`（按回车开始说话，再按回车结束）。
- 大模型第一次调用工具时顺带写一句开口说的话（如"好的，我把红胶带拿给你。"），边播边动；没写就播"好，我看一下"之类的固定短句。最后的回复等这句播完再播。实测一句指令从说完到回复 7–9 秒（仿真，大模型调用 3 次，每次约 1.5 秒）。

### 详细工具桌面场景（仿真）

默认桌面仍是原来的四色基本体。只有显式传 `--scene tools` 才加载 2026-11-27 视频里的黄柄尖嘴钳、蓝柄斜口剪钳、红／黑电工胶带、白轴焊锡丝、镊子和绿边洞洞板；估计尺寸、误差和现场优先测量项见[尺寸表](sim-dimensions.md)。

```bash
python -m ddc.assistant --backend sim --scene tools --perception vlm --record recordings/tools.mp4 \
  -c "找一下黄色尖嘴钳、红色胶带和焊锡丝分别在哪" \
  -c "指一下红色胶带" \
  -c "拿起黄色尖嘴钳递给我" \
  -c "拿起焊锡丝卷递给我"
```

工具仍走 `Skills.pick` 的原有安全路径：从正上方夹短边，检测宽度超过 80 mm 直接拒绝；不为录像改工作区、宽度、速度或夹持判据。`scripts/tool_physics_check.py --json <path>` 可把视觉识别之外的几何／接触结果逐件导出。

### 旁听 + 唤醒词「小B」（控制台）

控制台勾「旁听」（或启动时 `DDC_LISTEN=on`）后一直收音，每句定稿进对话缓冲（最近 3 分钟 / 40 句），页面左下滚动显示字幕，叫到「小B」的句子高亮。只有叫到「小B」（ASR 常写成 小毕、小B、小臂，表在 `voice.WAKE_WORDS`）才开一轮，带上上一轮之后的对话；Agent 正在做时再叫一次就插话（`DDC_AGENT_ENGINE=sdk`：当前一步做完按新意思继续）。含「停」照旧急停。录屏不想现场说话时用台本：

```bash
DDC_AGENT_ENGINE=sdk python -m ddc.console --backend sim --scene real --port 8098
python -m ddc.script docs/demo-script-solder.txt --url http://127.0.0.1:8098   # 焊板子 -> 改主意理线；POST /api/hear 同一路
```

## 2. 每一步失败后的降级

| 故障 | 现象 | 降级（按顺序试） |
|---|---|---|
| 声卡、麦克风 | `(收音中断…no audio from arecord …)`，每 2 秒重试 | ① `arecord -l` 找到设备，设 `DDC_AUDIO_IN=plughw:N,0`；② 改用 `--text` 打字输入 |
| 语音识别（ASR）断网 | `(收音中断，2 秒后重连 …)`，自动重连 | 改用 `--text`；或用 `-w cmd.wav` 播放事先录好的指令 |
| 闲聊被当成指令 | 没叫它也动 | 改用 `--wake 小臂`；再不行 `--ptt` |
| 语音合成（TTS） | 回复只打印、没有声音 | 不影响流程；Mac 上会自动改用 `say` |
| 大模型（LLM） | 说出"我的大脑暂时连不上网络" | ① 换 `DDC_LLM_BASE_URL` 或模型；② 用 `python -m ddc.demo "红色" --detector color` 跑固定流程 |
| 视觉大模型（VLM） | `(视觉大模型不可用，改用颜色识别)` | 已自动降级。演示时说颜色词（"红色的那个"），道具也贴上色块 |
| 识别到了但够不到 | 回复"超出工作范围" | 把东西挪进 15–42 cm 半圆环 |
| 抓取失败 | 回复"没抓住" | 只演示"找 + 指 + 拍"（主线本来就不含抓取）；抓取只挑方块类道具 |
| 标定偏了（指偏 > 1 cm） | 夹爪悬停点明显偏离物体 | 重新标定（第 3 节第 3 步），约 5 分钟 |
| 机械臂报错或乱动 | — | 说"停下"或按 Ctrl+C，或按急停按钮；说"恢复"继续。还不行就重新上电，再跑 `selfcheck` |
| CAN 不通 | selfcheck 里 `can` 或 `arm` 一项 FAIL | `sudo bash vendor/pyAgxArm/pyAgxArm/scripts/linux/can_activate.sh can0 1000000`（需要 ethtool 和 can-utils），再检查 USB-CAN 线和 24V 电源 |
| 全部不行 | — | 播放现场离线仿真备份 `drawer-bottom-manual.mp4`，或用 `drawer-bottom-manual.html` 交互回放。两者均为同场三格；中格开、取及交接由机械臂完成，标注的关合段是模拟人工推关。历史录像 `recordings/agent/run.mp4` 为旧场景。 |

## 3. 现场上手顺序（12-05，对应计划 C15–C17）

比赛箱现有 [SU-355 底排仿真与选点表](drawers.md#底排三格连续整链su-355)：名义 54° 下 r1c1、r1c3 分别通过，r1c2 默认机械臂推关有碰撞，三格备份用模拟人工关中格。仿真位姿不能给真机直接回放；当天必须逐格重教、低速验证后再用。

1. **验设备（C15）**：`python3 -m ddc.selfcheck`。全部 PASS 后再往下走；它只读，不会让机械臂上使能。
   - 确认两台相机的序列号，按序列号设 `DDC_OVERHEAD_SERIAL`、`DDC_WRIST_SERIAL`
   - 确认声卡编号，设 `DDC_AUDIO_IN`、`DDC_AUDIO_OUT`
2. **固定底座**。底座位置一旦变了，以下标定和示教都要重做。
3. **手眼标定（C16）**。标定板为 ChArUco 7×5 格、格边 3 cm：`python3 -m ddc.calibrate board` 生成 `calib/board_a4.png`，按 100%（实际大小）打印，**用尺子量一格必须是 30 mm**（打印缩放会让标定的平移量按比例出错），然后贴在硬板上。
   - 俯拍相机：把板子用夹爪夹住（夹长边），手动把臂摆到相机视野中央，然后运行 `python3 -m ddc.calibrate overhead --backend real -n 20`。程序会在当前姿态附近自动换 20 个姿态拍板子。
   - 腕部相机：把板子平放在台面上，把臂摆到能看到板子的位置，然后运行 `python3 -m ddc.calibrate wrist --backend real -n 20`。
   - 验收：残差 < 3 mm / 1°（仿真为 0.6 mm）。结果写入 `calib/handeye.json`。
4. **示教点位**。用机械臂上的按钮进入拖动示教，把臂拖到位后录制：
   - 交接必录：`python3 -m ddc.poses record hand_over --backend real`（人伸手方便接的位置）。`calib/poses.json` 缺少该点时，真机助手和 `poses goto hand_over --backend real` 都会拒绝交接，不使用仿真默认值；带 `--drawers` 且配置了 `pick` 时，助手会在连机械臂前拒绝启动。
   - 工具盒：`record slot_1`、`slot_2` …，格位上方约 3 cm、夹爪朝下
   - 可选：`ready`（待命）、`park`（让开俯拍视野；默认是全零姿态）
   - 可选动作：`record-path wave --seconds 8`，用 `play wave` 回放
   - 检查：`python3 -m ddc.poses list --backend real`，用 `goto <点位> --backend real` 逐个确认安全
5. **真机联调（C17）**：先跑 `python3 -m ddc.assistant --backend real --perception color -c "红色的方块在哪？指一下"`（不依赖网络），再换成 VLM 和语音。

## 4. 环境变量

密钥不进仓库。在板子上建 `~/ddc.env`，执行 `chmod 600`，从 Mac 上用 `sops -d` 取值后手工填入。

| 变量 | 用途 | 默认 |
|---|---|---|
| `DDC_LLM_BASE_URL` / `DDC_LLM_API_KEY` / `DDC_LLM_MODEL` | Agent 用的大模型（OpenAI 兼容接口，需要支持工具调用） | 不设时用 `DDC_VLM_*`；模型默认 `gpt-6-luna` |
| `DDC_VLM_BASE_URL` / `DDC_VLM_API_KEY` / `DDC_VLM_MODEL` | 识别物体用的视觉大模型 | 模型默认 `gpt-6-luna` |
| `DASHSCOPE_API_KEY` | 语音识别（百炼 `qwen-audio-3.1-asr-flash-streaming`） | — |
| `DDC_TTS_API_KEY`、`DDC_TTS_VOICE` | 语音合成（`qwen-audio-3.1-tts-flash`） | 不设时用 `DASHSCOPE_API_KEY`；音色 `longanhuan_v3.1` |
| `ALLDAYREC_URL` / `ALLDAYREC_TOKEN`、`ALLDAYREC_WINDOW_MIN` | 对话记忆 | 最近 30 分钟转写，加上按 Agent 给的关键词搜以前几天的对话、问待办时的到期待办、问「我不在时」的留言、问「总结昨天」时那天的对话列表；不设则不接记忆 |
| `DDC_CAN_CHANNEL`、`DDC_FIRMWARE`、`DDC_SPEED_PERCENT` | 机械臂 | `can0`、`auto`、`30` |
| `DDC_OVERHEAD_SERIAL`、`DDC_WRIST_SERIAL`、`DDC_OVERHEAD_MODE`、`DDC_WRIST_MODE` | 相机 | 不设序列号时按枚举顺序；模式 `1280x720@30`、`1280x800@30` |
| `DDC_AUDIO_IN`、`DDC_AUDIO_OUT` | ALSA 录音、放音设备 | 系统默认设备 |
| `DDC_LISTEN` | 控制台启动即开旁听（页面也能开关） | `off` |

## 5. 现场之前已验证的内容

在仿真里，用真实的大模型、视觉大模型和语音服务验证过：

- 点、抓取并递出、回忆、抓取后放回、拍照这 5 句指令全部成功；语音合成 → 语音识别 → Agent → 机械臂整条链路跑通。
- 手眼标定误差 < 1 mm。

真机驱动在虚拟 CAN 上跑通：dev54 的 vcan，以及 arm64 jammy 虚拟机里的 socketcan，固件自动识别为 v188；急停和恢复对着假控制器测过。离线安装脚本在 arm64 jammy 虚拟机里验证过（S100 和 X5 都是 Ubuntu 22.04 aarch64，同一套安装包）。

持续收音用真实语音识别测过（把合成语音按实时速度当麦克风输入）：闲聊被忽略；抓取途中说"停下"在句子没说完时就急停；"恢复"后正常抓取递出。

**还没在真机上验证**：抓取时的摩擦力和夹持手感、真实深度噪声对定位的影响、真实光照下视觉大模型的识别效果、声卡兼容性、急停后恢复时机械臂的表现、展会噪音下持续收音的误触发率。
