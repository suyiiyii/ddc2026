# MuJoCo 全链路实测（2026-11-27）

本记录对应 [Issue #1](https://github.com/suyiiyii/ddc2026/issues/1)。所有仿真和测试都在 dev54、Python 3.10.20、MuJoCo 3.17.0 下运行；每个重进程由 `systemd-run --scope -p MemoryMax=6G` 限制内存，渲染使用 `MUJOCO_GL=egl PYOPENGL_PLATFORM=egl`。

## 单元测试与历史偶发失败

首次按文件运行时，除 `test_selfcheck.py` 外均通过。该文件的失败不是产品行为：`selfcheck` 正确报告 `.venv` 缺少 `pyorbbecsdk`，而测试预期 imports 检查通过。按 `pyproject.toml` 的硬件 SDK 安装说明在本 worktree 的 `.venv` 安装 `pyorbbecsdk2==2.1.3 --no-deps` 后，完整测试通过。

最终代码按文件串行运行（每个文件一个独立 pytest 进程），共 **115 passed、0 failed、1 skipped**：

| 文件 | 通过 | 失败 | 跳过 | pytest 耗时 |
|---|---:|---:|---:|---:|
| `test_agent.py` | 11 | 0 | 0 | 26.87 s |
| `test_assistant.py` | 7 | 0 | 0 | 0.06 s |
| `test_backend.py` | 3 | 0 | 0 | 2.82 s |
| `test_calib.py` | 6 | 0 | 0 | 15.70 s |
| `test_drawers.py` | 5 | 0 | 0 | 27.04 s |
| `test_kinematics.py` | 8 | 0 | 0 | 8.08 s |
| `test_memory.py` | 3 | 0 | 0 | 0.02 s |
| `test_pipeline.py` | 11 | 0 | 0 | 29.20 s |
| `test_poses.py` | 2 | 0 | 0 | 0.04 s |
| `test_real_arm.py` | 11 | 0 | 0 | 7.81 s |
| `test_real_camera.py` | 3 | 0 | 0 | 0.08 s |
| `test_selfcheck.py` | 4 | 0 | 0 | 0.92 s |
| `test_sim_arm.py` | 10 | 0 | 0 | 19.25 s |
| `test_sim_camera.py` | 6 | 0 | 0 | 11.10 s |
| `test_skills.py` | 8 | 0 | 0 | 26.03 s |
| `test_vlm.py` | 13 | 0 | 0 | 7.50 s |
| `test_voice.py` | 4 | 0 | 1 | 0.03 s |

完整逐文件日志和机器可读汇总为 `/root/dev/ddc-sim-artifacts/2026-11-27/tests/*-final.log` 与 `per-file-final-summary.tsv`。

为复现交接文档记录的两个偶发失败，连续运行完整测试 5 次：

| 轮次 | 结果 | pytest 耗时 |
|---:|---|---:|
| 1 | 114 passed, 1 skipped | 171.29 s |
| 2 | 114 passed, 1 skipped | 173.58 s |
| 3 | 114 passed, 1 skipped | 172.21 s |
| 4 | 114 passed, 1 skipped | 171.31 s |
| 5 | 114 passed, 1 skipped | 169.93 s |

结论：`tests/test_real_arm.py` 段错误和 `test_find_localises_object[red_block]` 均为 **0/5 次复现**。这 5 轮不能证明问题不存在，也没有足够证据定位根因；本次不为不可复现的问题加入猜测性修复。原始日志在 `/root/dev/ddc-sim-artifacts/2026-11-27/tests/`。

## 让抽屉仿真按清单装入实物

原来的 `open_rig("sim", drawers=True)` 始终传入 `objects=[]`，所以 Agent 即使按清单执行了取物轨迹，夹爪也只能夹空。

改动：

- `src/ddc/backend.py` 从 `calib/inventory.json` 读取每格物品，为每个非空抽屉生成一个 30 mm 方块；
- 方块在抽屉关闭时位于箱口内 50 mm，抽屉拉出 120 mm 后正好位于箱口前 70 mm，与 `drawer_plan` 的主演示抓取点一致；
- 红、蓝、黄、绿物品使用对应颜色，其他名称使用灰色；一格多件会明确报错，因为现有抓取技能和演示约束都只允许一格一件；
- `tests/test_backend.py::test_drawer_sim_populates_inventory_with_pickable_blocks` 覆盖清单到 MuJoCo body 的生成、尺寸、颜色和位置。

窄回归：`tests/test_backend.py tests/test_drawers.py`，8 passed（30.09 s）。

## 抽屉主演示实测

准备命令（在独立产物目录执行，未写入仓库的 `calib/`）：

```bash
python -m ddc.sim.drawer_plan write --x-front 0.40 --rows 1
python -m ddc.drawers put r1c1 红色方块
python -m ddc.drawers put r1c2 蓝色方块
python -m ddc.drawers put r1c3 黄色方块
```

运行命令（凭据仅由进程环境载入，未进入命令、日志或文件）：

```bash
python -m ddc.assistant --backend sim --drawers --perception color \
  --record drawer-demo.mp4 \
  -c '小臂，红色方块在哪？取出来放到交接区。' \
  -c '把蓝色方块也拿出来。' \
  -c '再拿黄色方块。'
```

第一次真实模型运行三句全部成功：每句都依次调用 `drawer_lookup → open_drawer → pick → hand_over → close_drawer`，共 18 次 LLM 调用、15 次工具调用。

| 指令 | 从输入到动作和回复完成 | 结果 |
|---|---:|---|
| 红色方块 | 300.2 s | r1c1 取出、交接、关回成功 |
| 蓝色方块 | 235.7 s | r1c2 取出、交接、关回成功 |
| 黄色方块 | 260.0 s | r1c3 取出、交接、关回成功 |

视频为 640×480、30 fps、137.967 s、4139 帧，路径 `/root/dev/ddc-sim-artifacts/2026-11-27/drawer/drawer-demo.mp4`。终端完整日志为同目录的 `drawer-demo.log`。

功能链路虽然成功，但回看关键帧发现默认 215° 第三人称镜头被箱体挡住，不能清楚证明机械臂在夹取。为满足“看得到机械臂在抓”的验收要求，`Recorder` 增加可选方位角，抽屉模式改用 315°；桌面模式仍保持原来的 215°。这不是动作或物理逻辑修改，只修正录像观察面。

调整镜头后用相同三句和同一个真实模型重新运行，动作链再次全部成功：

| 指令 | 从输入到动作和回复完成 | 结果 |
|---|---:|---|
| 红色方块 | 303.1 s | r1c1 取出、交接、关回成功 |
| 蓝色方块 | 253.6 s | r1c2 取出、交接、关回成功 |
| 黄色方块 | 291.4 s | r1c3 取出、交接、关回成功 |

最终视频仍为 640×480、30 fps、137.967 s、4139 帧，共 18 次 LLM 调用和 15 次工具调用。315° 镜头能连续看到机械臂拉开底排三格、夹住三个方块、送到交接区并关回抽屉；三块方块最终叠在交接点。产物：

- 视频：`/root/dev/ddc-sim-artifacts/2026-11-27/drawer/drawer-demo-visible.mp4`
- 完整终端日志：同目录 `drawer-demo-visible.log`
- 关键帧：同目录 `drawer-visible-keyframe-1.jpg` 至 `drawer-visible-keyframe-3.jpg`
- 12 帧回看表：同目录 `drawer-visible-contact-sheet.jpg`

## 桌面 VLM 备选实测

备选表中的螺丝刀和镊子不在默认 MuJoCo 场景中，因此保持“找、指、递”的动作合同，改用场景已有的红色方块和蓝色圆柱。检测器为真实 `gpt-6.2-sol` VLM，没有触发颜色检测降级。

```bash
python -m ddc.assistant --backend sim --perception vlm \
  --record desktop-vlm.mp4 \
  -c '小臂，红色方块在哪？' \
  -c '指给我看红色方块。' \
  -c '把蓝色圆柱递给我。'
```

| 指令 | 从输入到动作和回复完成 | 工具结果 |
|---|---:|---|
| 找红色方块 | 21.6 s | `find` 成功，VLM + 深度定位为 `[0.302, 0.099, 0.040]` m |
| 指红色方块 | 25.6 s | `point` 成功，夹爪停在方块正上方 |
| 递蓝色圆柱 | 62.3 s | `pick`、`hand_over` 均成功 |

本次共 7 次 LLM 调用、3 次 VLM 调用、4 次工具调用。视频为 640×480、30 fps、15.333 s、460 帧；回看表能看到指向红色方块、夹起蓝色圆柱和移到交接位。产物：

- 视频：`/root/dev/ddc-sim-artifacts/2026-11-27/desktop/desktop-vlm.mp4`
- 完整终端日志：同目录 `desktop-vlm.log`
- 关键帧：同目录 `desktop-keyframe-1.jpg` 至 `desktop-keyframe-3.jpg`
- 8 帧回看表：同目录 `desktop-contact-sheet.jpg`

本任务合计调用 `gpt-6.2-sol` 46 次：两轮抽屉录像各 18 次 LLM，桌面备选 7 次 LLM + 3 次 VLM，低于批准的 150 次上限。

## 踩坑

1. `uv sync --extra sim` 不安装真实相机 SDK，导致 `selfcheck` 的 imports 项按设计失败。要跑包含 selfcheck 的完整测试，应遵循 `pyproject.toml` 注释，在当前 `.venv` 单独执行 `uv pip install --no-deps pyorbbecsdk2==2.1.3`。
2. dev54 的 EGL 会打印 VMware / DRI2 warning，但实际离屏渲染、相机帧和 MP4 编码均正常；不要仅凭 warning 改用另一套渲染后端。
3. MuJoCo 每个物理步都同步录像 hook，137.967 s 的模拟视频实际运行约 13 分钟。判断超时要看日志是否持续完成动作，不能拿视频时长当墙钟耗时。
4. 抽屉箱位于机械臂正前方，桌面模式的 215° 镜头会被箱体完全遮挡。抽屉录像应从 315° 侧前方拍，录完必须抽关键帧人工回看，不能只检查 MP4 文件存在。
