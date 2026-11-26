# PiPER-X 抽屉零件箱：配置与验收

**演示范围：底排三格。** 第 1 行是最下面一行，第 1 列是从机械臂看过去的左边。箱子居中，箱口离底座中心 400 mm；每格只放一件轻、冷态、易夹物体，仿真用 30 mm 方块。抽屉打开后，方块位于箱口向机械臂方向约 70 mm 处的已示教点。第二排不承诺取物；高层不加入比赛主线。

## 仿真复现

```bash
REPO="$HOME/code/ddc2026-drawer"
uv run --project "$REPO" python "$REPO/scripts/drawer_physics_check.py" \
  r1c1 r1c2 r1c3 r2c1 r2c2 r2c3 --json /tmp/ddc-drawer-physics.json
uv run --project "$REPO" python -m ddc.sim.drawer_plan scan \
  --x-front 0.40 --rows 1 2 3 4 --tab-rows 1 2 3 4 --json /tmp/ddc-drawer-scan.json
```

几何检查按「关节移动 → 夹爪改宽」的执行顺序采样；关节步长不超过 0.05 rad，抽屉位移与夹爪宽度步长不超过 2 mm。机械臂／相机代理相对场景穿入至少 1 mm 才报告，开关时允许手指接触目标拉片。开、关、取都显式从 `ready` 出发并返回 `ready`。物理检查另读抽屉位移和方块位置；底排门槛为拉开 108–122 mm、方块抬过抽屉墙并到达交接区、关合余量 ≤2 mm。高于底排只记录空抽屉开关证据，不计入取物验收。

**限制**：箱体和拉片用目录尺寸，腕部相机是代理几何；未模拟真实线束、卡扣、止挡强度或箱体松脱。滑轨起动摩擦设为 1 N；仿真关合末端试探补行程最多 8 mm，**不能当成真机补推量**。采样通过不等于连续空间或实物安全认证。

### 复测结果（MuJoCo 3.17.0）

| 抽屉 | 拉出（mm） | 方块离开抽屉墙的高度（mm） | 关合余量（mm） | 判定 |
|---|---:|---:|---:|---|
| r1c1 | 118.07 | 34.98 | <0.01 | 开、取、交接、关通过 |
| r1c2 | 117.98 | 34.62 | <0.01 | 开、取、交接、关通过 |
| r1c3 | 117.99 | 34.97 | <0.01 | 开、取、交接、关通过 |
| r2c1 | 118.11 | — | <0.01 | 空抽屉开关通过 |
| r2c2 | 118.07 | — | <0.01 | 空抽屉开关通过 |
| r2c3 | 125.79 | — | <0.01 | 关得到底，但开超过 122 mm 门槛，不列入演示 |

底排三个方块的落点距交接点 9.01–9.18 mm（水平距离）。`r2c3` 补推解决了旧版关合残留约 7.8 mm，没有解决拉开时越过名义行程。

0.40 m、前四排均装拉片时，几何扫描记录：`r3c1/r3c3/r4c1` 找到开关轨迹但没有取物轨迹；`r3c2/r4c2/r4c3` 的夹爪或腕部碰前壁／唇边。第 3、4 行未做物理回放。第 2 行在这轮加装上排拉片的配置下也未找到取物轨迹。

软件验收：`pytest -q tests/test_drawers.py tests/test_agent.py tests/test_assistant.py` 共 **23 passed**。`r1c2 cycle` 报告拉出 118.0 mm、关后 0.0 mm。另用本机 HTTP 回环端点跑通 `assistant --drawers` 的查、开、关工具协议（不是云端语言模型验收）；未测试真机。

## 软件入口

在独立工作目录运行，避免覆盖已有 `calib/`：

```bash
cd "$(mktemp -d "${TMPDIR:-/tmp}/ddc-drawer-demo.XXXXXXXX")"
uv run --project "$REPO" python -m ddc.sim.drawer_plan write --x-front 0.40 --rows 1
uv run --project "$REPO" python -m ddc.drawers put r1c2 红色方块
uv run --project "$REPO" python -m ddc.drawers run r1c2 cycle --backend sim
uv run --project "$REPO" python -m ddc.assistant --backend sim --detector color --drawers --text
```

- `cycle` 在同一仿真进程依次开和关，会打印由 MuJoCo 测得的毫米数。`assistant --drawers` 建的是**空抽屉场景**；`put` 仅登记清单，不生成物体。要复现取物与交接，用上面的物理检查脚本。
- 助手仍需配置 `DDC_LLM_*`。抽屉模式只提供查清单、开、抓取、交接、关、记忆，不提供会自动回 `park` 的桌面动作。只允许一个抽屉处于打开状态；拒绝关错格、夹取与清单不符的物品，或从未经示教的姿态启动。关节或夹爪动作中断后锁定本次会话，不接受语音恢复；需人工确认抽屉／夹爪状态、复位至待命再重启。
- 仿真写 `calib/drawers.json`；真机只读单独的 `calib/drawers-taught.json`。到货后在拖动示教模式下用 `python -m ddc.drawers add-key r1c2 open --grip 0.03 --backend real` 记录单帧；首尾都必须是 `ready`，返回后才保存成可回放动作。真机助手还需 `--confirm-drawer-start`；未实际示教的交接位不会使用仿真默认值。开关工具返回的是**轨迹回放完成**，不是抽屉位置已由传感器确认。

## 真机放行条件

1. 按 [CAD 尺寸表](../cad/README.md) 实量 4×M5 安装孔、箱体、把手唇边、隔板间隙，以及 305、支架和线束；先校验底板不会滑、箱体不会横移或掀起。限位先在不接机械臂时试拉，验证不会脱胶或卡死。
2. 确认滑轨拉力、夹爪实际开口和 effort；只从底排单格空载、低速、隔离观众、可立即急停开始。从 `ready` 重教开关，确认抽屉确实拉到位／合到底后，才加方块、交接和剩余格。仿真点位不复制到真机。
3. 现场是否可加工、如何固定、能否对观众开放，请队长按 [主办方询问清单](organizer-questions.md) 确认。实体交接未放行前，不让观众伸手进入机械臂工作区。
