# 作品提交材料

## 一句话

听懂桌边的对话，伸手把要用的工具递过来。

## 作品说明

「有求臂应」是一个长了真手的语音 Agent。它守在电子制作工作台边，一直旁听队友说话：录音由 alldayrec 转写，并记住刚才和前几天的对话。大家叫一声「小B，帮我们准备一下」，没人告诉它拿什么，它从刚才的对话里推断接下来要做的事（比如焊排针）和要用的工具（焊锡丝、斜口钳），再用 PiPER-X 机械臂从桌上拿过来；中途有人改主意，它做完当前一步就按新的意思继续。

系统跑在 RDK S100P 上。基于 OpenAI Agents SDK 的大模型 Agent 负责推理和调用工具；世界模型用预定义物品清单加视觉大模型认出桌上的东西，用腕部 Gemini 305 的深度高度图管占用和避障，BPU 上的 YOLOE-11s-seg 做分割和抓前近景复检；规划层决定从哪夹、放到哪，再经 ROS 2 驱动执行，安全区、限速、跟踪误差和急停接管都在执行层把关。同一套代码在只模拟硬件的 MuJoCo 仿真里做回归测试。我们还把跨对话的声纹归并写成 QUBO，交给数耀量生 metis 的 CIM / SA 求解，作为记忆的离线增强。

## 复现

见仓库 README「快速开始」：仿真 `uv sync --extra sim --extra sdk` 后 `uv run python -m ddc.console --backend sim --scene real`；演示对话用 `uv run python -m ddc.script docs/demo-script-solder.txt` 回放；真机步骤见 `docs/real-arm.md`。

## 工作台草稿核对（12-07 05:10，草稿 revision 3）

队长 Toby 04:57 已在工作台建了草稿。下面逐个字段给出核对结果和建议，由队长决定改不改。

| 字段 | 现状 | 建议 |
|---|---|---|
| `source` | `https://github.com/suyiiyii/ddc2026`，平台显示 `sourcePublic: true` | 不用改。仓库 05:0x 已改公开，`project check-source` 返回 valid |
| `video` | 空 | 小红书笔记发出后填链接。笔记要带 `#DDC2026` `#地瓜机器人` |
| `caseConsent` | false | 正式提交时队长阅读授权协议后勾选。只授权展示和宣传，不包括商业使用 |
| `platforms` | RDK S100、RDK X5 | 如果选项里有 S100P 就改成 S100P，没有就保持 |
| `priorWork` | 写了 alldayrec 和仿真准备 | 可以补一句：仓库 11-21 建立，开赛前有 69 个提交，只在仿真里，没碰过真机。和 README「赛前已有和现场新增」对齐 |
| `onsiteWork` | 写了联调、标定、清单定位、工具接入和分工 | 「焊锡丝 3 次取放」出处在哪要确认（我没找到这条记录）；建议补上 README「测试结果」里的失败数据，手册要求成功失败都如实写 |
| `aiNativePlan` | 只写了 YOLOE 工具词表一条链路 | 建议换成下面这段，并链到 `docs/ai-native.md` |

### `aiNativePlan` 建议文本

> 运行时：喊「小B」触发 Agent，它带上刚才旁听到的对话，用 recall 查 alldayrec 的工作记忆，看一眼桌面确认物品位置，再调用 ROS 2 后端的取放流程，最后用队伍复刻的音色回话。开发上：代码由 AI 编码 Agent（Claude Code 等）编写和测试，经 SSH 部署到 S100P。人在现场提需求、看真机效果、拍板取舍；提交信息里直接引了当时的原话。三条完整链路见仓库 docs/ai-native.md：① 真机 recall 报 KeyError → AI 定位修复并补测试 → 板上复测三问 0.06–0.18 s；② 真机抓取 2/12 → AI 分析日志，发现一半失败来自世界模型的跨时记忆 → suyiiyii 决定去掉 → 改成快照模式，真机改走队友流程；③ 接豆包复刻音色，AI 实测首包 0.24–0.29 s → suyiiyii 听完比对选 omni 模型和语速 +30。此外，AI 修改了 YOLOE 工具词表的导出和量化代码，人工复核 nash-m 目标和模型输入输出，编译成 HBM 后上板检查耗时和分割效果。
