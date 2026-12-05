# ddc2026

DDC 2026 地瓜机器人黑客松：工作台机械臂助手（PiPER-X + Gemini 335/305 + RDK S100P 主控，RDK X5 第二块）。

- 计划与任务清单：[docs/plan.md](docs/plan.md)
- 抽屉零件箱：[配置、仿真验收与真机闸门](docs/drawers.md)
- 厂商 SDK 离线包：`vendor/`（不进 git，见 `vendor/README.md`）

## 控制台（M1）

浏览器里看俯拍 / 腕部画面、Agent 每一步（想法 → 调用的技能 → 结果），输入指令，急停 / 恢复。只用标准库。

```bash
# 板子上（X5 仿真）：先 set -a; . ~/ddc.env; set +a; source scripts/env.sh
python3 -m ddc.console --backend sim --detector vlm                    # 只本机：http://127.0.0.1:8080/
DDC_CONSOLE_TOKEN=... python3 -m ddc.console --host 0.0.0.0           # 局域网：http://<板子IP>:8080/?token=...
```

Agent 先用 `look` 列出物品清单（编号 A、B、C…），再按编号抓 / 指 / 递。抓、放这一层（L1）的接口见 `src/ddc/manipulator.py`；仿真里由 `Skills` 实现，真机（M2）改为调用队友的 ROS 2 技能。
