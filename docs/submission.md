# 作品提交材料

## 一句话

听懂桌边的对话，伸手把要用的工具递过来。

## 作品说明

「有求臂应」是一个长了真手的语音 Agent。它守在电子制作工作台边，一直旁听队友说话：录音由 alldayrec 转写，并记住刚才和前几天的对话。大家叫一声「小B，帮我们准备一下」，没人告诉它拿什么，它从刚才的对话里推断接下来要做的事（比如焊排针）和要用的工具（焊锡丝、斜口钳），再用 PiPER-X 机械臂从桌上拿过来；中途有人改主意，它做完当前一步就按新的意思继续。

系统跑在 RDK S100P 上。基于 OpenAI Agents SDK 的大模型 Agent 负责推理和调用工具；世界模型用预定义物品清单加视觉大模型认出桌上的东西，用腕部 Gemini 305 的深度高度图管占用和避障，BPU 上的 YOLOE-11s-seg 做分割和抓前近景复检；规划层决定从哪夹、放到哪，再经 ROS 2 驱动执行，安全区、限速、跟踪误差和急停接管都在执行层把关。同一套代码在只模拟硬件的 MuJoCo 仿真里做回归测试。我们还把跨对话的声纹归并写成 QUBO，交给数耀量生 metis 的 CIM / SA 求解，作为记忆的离线增强。

## 复现

见仓库 README「快速开始」：仿真 `uv sync --extra sim --extra sdk` 后 `uv run python -m ddc.console --backend sim --scene real`；演示对话用 `uv run python -m ddc.script docs/demo-script-solder.txt` 回放；真机步骤见 `docs/real-arm.md`。
