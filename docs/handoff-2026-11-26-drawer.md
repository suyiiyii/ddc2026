# 交接：抽屉零件箱取物（2026-11-26）

分支 `feat/drawer-box`（worktree `~/code/ddc2026-drawer`），WIP，**没有合并 main**。下一个 worker 从这份文档接着做。

**本轮接续后的入口：** [配置、复现实测与真机闸门](drawers.md)。下文保留 `4ecc3b7` 接手时的历史记录，旧失败、命令和待办不代表当前状态。现有物理回放确认底排三格开、取、交接、关；第二排最右补推后可关到底，但开到 125.79 mm，仍不放行。CAD 已复验四个 STEP/STL，底板为 710 × 460 × 12 mm；[主办方清单](organizer-questions.md)已更新，未发送。

## 1. 主人的需求和可行性结论

需求原话见 11-26 09:51 总管转达。主人想在地瓜黑客松上让 PiPER-X 机械臂操作一个抽屉零件箱，从抽屉里取东西。商品图在 `~/.local/share/chief-pi/files/20261126095155-1350-file_26.jpg`。

箱子规格：

- 绿林 GREENER 18 格，3 列 × 6 行。
- 整体高 470、宽 380、深 160 mm。
- 单个抽屉 112 × 152 × 60 mm，透明塑料，正面下沿有一道把手唇边。

当时给主人的结论：**能做，但只有最下面一两行稳，最多再加第三行。** 做法如下：

- 箱子和机械臂的相对位置用底板固定死。
- 开抽屉、关抽屉都回放提前示教好的动作。
- 抽屉里每格只放一件东西，物体宽度不超过约 4 cm。
- "东西在哪个抽屉"由清单来回答，不靠视觉去认。

**仿真做完以后，结论更具体了**（数字见第 4 节）：

- **能完整走通"拉开 → 夹出 → 推回"的只有第 1 行（最下面一行）**，3 个抽屉都可以。
- **第 2 行能拉开、能推回，但夹不出来。** 在抽屉上方，夹爪到不了避开抽屉墙所需要的高度。
- 第 3、4 行只有部分格子能拉开。

主人随后要求做 4 项准备工作（11-26 10:04）：

1. 仿真碰撞检查；
2. 3D 模型；
3. 软件骨架；
4. 要问主办方的问题清单。

## 2. 11-24 重读杨振昕飞书文档 v0.2 的结论（背景）

- **文档**：「工作台智能搭档：团队同步主文档」v0.2，token `UhigdDSxco0zxBxkiGmcOlnrnje`，最后修改 11-24 15:41。
- **v0.2 新增内容**：
  - 视觉记忆：记录当前可见、最后见到、未知三种状态；
  - 本地跟踪：335 和 305 两个相机之间交接，用 CSRT 或 SAM2；
  - 情绪动作库；
  - 公开数据集调研，结论是没有镊子这类细分工具，先不训练模型；
  - P0–P2 无硬件开发清单，文档里全部标着"待开发"；
  - 5 项交付物：实物 Demo、3 分钟视频、项目说明、代码和复现说明、AI 开发记录。截止时间 12-07 12:00。
- **硬件主线没变**：S100P、PiPER-X 加原厂夹爪、335 固定、305 装在腕部、USB 声卡已买、不用 SSD。
- **主要问题**：他把本仓库已经实现的模块写成了"待开发"（模拟替身、找物、急停、标定、安装脚本），说明他没看过仓库，有重复开发的风险。11-21 问过他的 GitHub 用户名，他没回。
- **行动项**（主人自己做，agent 不代办）：
  1. 告诉他仓库的现状，拿到他的 GitHub 用户名，拉他进仓库；
  2. 告诉他 X5 和 Insta360 的申请状态；
  3. 按四条线分工：建议主人负责 Agent、音频、记忆和机械臂执行；他负责结构、视觉数据和部署；
  4. 新增的三项按成本排序：情绪动作最便宜 < 视觉记忆 < 跟踪（等真机之后再做）；
  5. 从现在开始留 AI 开发记录。

## 3. 四项准备工作各做到哪一步

| 项目 | 状态 | 产物 |
|---|---|---|
| 仿真碰撞 | **基本完成。** 18 格箱子和可以滑动的抽屉已经建进 MuJoCo 场景。规划器会搜索夹拉片的姿态和抽屉里的抓取姿态，并对每个关键帧以及关键帧之间的关节插值做碰撞检查。第 1 行和第 2 行已经在物理仿真里实际跑过 | `src/ddc/sim/drawer_plan.py`、`src/ddc/sim/scene.py`（`_add_drawer_box`）、`docs/img/drawer-sim.png` |
| 3D 模型 | **完成第一版。** 共 4 个零件：拉片、限位块、底板、定位块。每个都有 STEP、STL 和预览图，底板另有一张孔位图。没量过的尺寸都做成了参数，标注"待实测" | `cad/parts.py`、`cad/preview.py`、`cad/out/*`、`cad/README.md` |
| 软件骨架 | **在仿真里跑通了。** 工具和清单接口都已接入 Agent，端到端测试通过：查清单 → 开抽屉 → 夹出 → 递出 → 关抽屉 | `src/ddc/drawers.py`、`src/ddc/agent.py`（`DRAWER_TOOLS`）、`tests/test_drawers.py` |
| 问主办方的清单 | **草稿完成，没有发出** | `docs/organizer-questions.md` |

### 软件骨架要点

- **抽屉编号** `r<行>c<列>`：第 1 行是最下面一行，第 1 列是从机械臂看过去的左边（+y 方向）。
- **关键帧** `[j1..j6, 夹爪宽度]` 存在 `calib/drawers.json` 里，每个抽屉有 `open`、`close`、`pick` 三段。
  - 真机上用 `python -m ddc.drawers add-key r1c1 open --grip 0.03 --backend real` 一帧一帧地示教。
  - 仿真里用 `drawer_plan write` 自动生成。
- **`DrawerSkills`**：
  - `open` / `close` / `pick` 三个动作都从 `ready` 姿态出发，最后回到 `ready`；
  - 同一时间只允许开一个抽屉；
  - 抽屉开着的时候，会把机械臂的移动高度抬到抽屉墙之上；
  - `pick` 成功后，自动把这件东西从清单里划掉。
- **清单** `calib/inventory.json` 的格式是 `{抽屉: [物品]}`，查询用双向子串匹配，比如问"那个红色方块"能匹配到"红色方块"。
- **Agent 新增 3 个工具**：`drawer_lookup`、`open_drawer`、`close_drawer`。只有设置了 `Agent.drawers` 时才会提供给大模型。抽屉开着的时候，`pick` 会改用抽屉的示教动作去夹。
- **`assistant --drawers`** 会加载 `calib/drawers.json` 和 `calib/inventory.json`。在 sim 后端下，这个参数会把箱子放进场景。

### 仿真里发现的、需要真机注意的事

都是 sim 实测，碰撞形状用的是凸包，比真实的连杆偏胖：

1. **手指只能往 −y 方向张开去夹拉片。** 往 +y 张开需要 6 号关节转到 −π，刚好超出限位。
2. **箱子在机械臂前面时，不要回 `park`（全零姿态）。** 从 park 关节插值到 ready 的路上，小臂会扫进箱子的上面几行。所以抽屉相关的动作都从 `ready` 出发、回到 `ready`。也正因为这样，在抽屉里取物时不用俯拍相机，靠清单加示教的位置。
3. **在抽屉里取物不能竖直往下夹。** 竖直往下时，小臂会撞到箱子正面。要让手指横跨抽屉（yaw 为 ±90°），工具向箱子方向倾斜 15°；物体要放在离箱子正面 6–8 cm 的位置。
4. **重放动作前要先把夹爪宽度设成第一帧的值。** 不然夹爪还保持着上一个动作留下的开口（比如 10 cm），接近的时候会把抽屉勾出来。这个问题已经在 `play_keys` 里修好了。
5. **sim 里的夹持力**：夹爪是位置伺服，原来的 kp=200 在 6 mm 厚的拉片上只能产生约 1 N 的力，一拉就滑脱。加了箱子的场景里改成了 kp=2000，力上限是 10 N。同时把手指和物体的接触 solref 调成 0.004，不然手指会陷进 50 g 的物体里。这只是仿真参数；真机夹爪要用 effort 设置夹持力。
6. **拉片只装在用得到的行上。** 拉片向外伸出 3.5 cm，会挡住其他动作。默认装第 1、2 行；第 1–4 行全装时，第 1 行取物在 sim 里也还能做。

## 4. 扫描结果和数字

扫描在 sim 里做，场景为：箱子居中（y=0），抽屉拉出 12 cm，拉片尺寸 35 × 30 × 6 mm，物体是 3 cm 的方块。

**第 1 行**：这一行的拉开、取物、推回在运动学和碰撞检查里全部通过，x_front 从 0.36 到 0.50 m 都行（步长 2 cm）。

- x_front 在 0.36–0.40 时，3 格都能用 yaw 0 去夹拉片：r1c1 和 r1c3 用俯角 30°，r1c2 用俯角 45°。
- x_front ≥ 0.42 时，r1c2 要把 yaw 转到 15° 斜着夹，鳍片受力不正，不够稳。
- **推荐 x_front = 0.40 m**，也就是箱子正面到机械臂底座中心 40 cm。

**物理仿真**（x_front = 0.40，脚本 `scripts/drawer_physics_check.py`）：

| 抽屉 | 夹拉片姿态 | 拉开 | 取物 | 推回 |
|---|---|---|---|---|
| r1c1 | 俯角 30°，yaw 0 | 11.8 cm ✅ | ✅ | 剩 0 mm ✅ |
| r1c2 | 俯角 45°，yaw 0 | 11.8 cm ✅ | ✅ | 剩 0 mm ✅ |
| r1c3 | 俯角 30°，yaw 0 | 11.8 cm ✅ | ✅ | 剩 0 mm ✅ |
| r2c1 | 俯角 15°，yaw 0 | 11.8 cm ✅ | ❌ 运动学找到了 1 条路径，物理上没夹住 | 不取物时剩 0.1 mm ✅ |
| r2c2 | 俯角 30°，yaw 0 | 11.8 cm ✅ | 没有解："够不到抽屉里" | 剩 0.1 mm ✅ |
| r2c3 | 俯角 15°，yaw 0 | 12.6 cm ✅ | 没有解 | 剩 7.8 mm ⚠️ |

**第 3、4 行**（只查运动学和碰撞，没跑物理仿真，拉片装在第 1–4 行）：

- x_front = 0.40：r3c1、r3c3、r4c1 能开关；r3c2、r4c2、r4c3 会碰撞。
- x_front = 0.44：r3c1、r3c3、r4c1、r4c3 能开关；r3c2、r4c2 会碰撞。
- 更早一轮（规划器版本较旧）在 x_front = 0.46 时，第 3 行 3 格全部能开关。
- 第 3、4 行都没法在抽屉里取物，因为抽屉上方需要的高度达到 27–34 cm。

## 5. 还没做完的事和下一步

1. **全量测试有两个 flaky 问题，需要排查**：
   - `pytest` 全量跑的时候，有一次在 `tests/test_real_arm.py` 里段错误（pyAgxArm 的线程）；
   - 另一次 `tests/test_pipeline.py::test_find_localises_object[red_block]` 失败了。
   - 这两个文件单独跑都能通过，main 上单独跑也能通过。
   - 另外 `test_selfcheck::test_main_reports_failures` 在这个 worktree 里失败，原因是 worktree 的 venv 没装 `pyorbbecsdk`，属于环境问题。
   - 建议：在 main 上全量跑几次，确认是不是本来就有的问题；如果不是，再二分查找是哪次改动引入的。
2. **`assistant --drawers` 和 `ddc.drawers run --backend sim` 还没有手动跑过**（11-26 10:43 被打断）。可以这样跑：
   ```bash
   cd /tmp/x && uv run --project ~/code/ddc2026-drawer python -m ddc.sim.drawer_plan write --x-front 0.40 --rows 1 2
   uv run --project ~/code/ddc2026-drawer python -m ddc.drawers put r1c2 红色方块
   uv run --project ~/code/ddc2026-drawer python -m ddc.drawers run r1c2 open --backend sim
   ```
   `calib/` 被 `.gitignore` 忽略了，所以要在一个临时目录里跑。注意：在 sim 里用 `--drawers` 时，场景里没有物体，取物会夹空。
3. **r2c3 推回剩 7.8 mm**：可以把推回的终点多推几毫米，或者在 `close` 最后补一段沿 +x 的小推。
4. **rows 3/4 的物理仿真**还没跑。只有主人想展示"拉开给人看"的时候才需要。
5. **把 `drawer_plan` 的扫描结果固化成测试或文档表格**：现在的结果只在本文档里，原始日志在 mini 的 scratchpad 里，没有提交。
6. **等实物和设备到手后要验证的事**：
   - 量箱子、唇边、间隙、底座孔位，把数字填进 `cad/parts.py` 和 `DrawerBox` 再重新生成；
   - 打印拉片，试卡在唇边上，试真实的拉力；
   - 抽屉滑轨的摩擦力（sim 里设的是 1 N）；
   - 真机夹爪的开口（70 还是 100 mm）和 effort；
   - 305 相机加支架的真实外形（sim 里的代理是 6 × 2.5 × 3 cm）；
   - 在真机上重新示教全部关键帧，不能直接用 sim 生成的关节角；
   - 物体放的位置（离箱子正面 6–8 cm）要配一个定位隔片。
7. **跟主人确认**：问主办方清单里的问题，要不要发、谁来发。
8. **主分支**：这个分支只合并到 main，要等主人同意。

## 6. 关键文件和运行方法

```bash
cd ~/code/ddc2026-drawer
uv run pytest -q tests/test_drawers.py                    # 约 5 秒，包括物理仿真端到端测试
uv run python -m ddc.sim.drawer_plan scan --x-front 0.38 0.40 --rows 1 2 --json out.json   # 每个 x_front 约 1–3 分钟
uv run python -m ddc.sim.drawer_plan write --x-front 0.40 --rows 1 2 --out calib/drawers.json
uv run python scripts/render_drawer_sim.py docs/img/drawer-sim.png
# CAD：在单独的 venv 里装 build123d 和 matplotlib，不进项目依赖
uv venv /tmp/cadenv && VIRTUAL_ENV=/tmp/cadenv uv pip install build123d matplotlib
/tmp/cadenv/bin/python cad/parts.py && /tmp/cadenv/bin/python cad/preview.py
```

| 文件 | 内容 |
|---|---|
| `src/ddc/drawers.py` | `DrawerBox` 几何、关键帧存取、`play_keys`、`Inventory`、`DrawerSkills`，以及命令行 |
| `src/ddc/sim/drawer_plan.py` | 规划器和碰撞检查，`scan` / `write` |
| `src/ddc/sim/scene.py` | `_add_drawer_box`，`SceneConfig.drawer_box` / `wrist_camera_geom` |
| `src/ddc/agent.py` | `DRAWER_TOOLS`，以及 `_t_drawer_lookup` / `_t_open_drawer` / `_t_close_drawer` / `_t_pick` 里的抽屉分支 |
| `src/ddc/assistant.py`、`src/ddc/backend.py` | `--drawers`、`open_rig(drawers=True)` |
| `tests/test_drawers.py` | 清单、关键帧校验、几何、端到端 |
| `cad/` | 零件源码、产物和说明（尺寸来源和待实测项见 `cad/README.md`） |
| `docs/organizer-questions.md` | 要问主办方的问题（草稿） |
| `docs/img/drawer-sim.png` | 仿真四步截图：夹住拉片、拉开、在抽屉里取物、抬起 |
| `scripts/drawer_physics_check.py` | 第 1、2 行物理仿真检查，第 4 节表格就是它跑出来的 |

另外，主人 ops 仓库里的赛事总表是 `~/ops/docs/ddc-2026-hackathon.md`（这次没有改）。PiPER-X 手册里的事实：底座 4 个 M5 螺纹通孔，"孔位间距均为 70mm"；负载 1.5 kg。

## 7. 边界

- 不采购、不打印、不对外发消息。不替主人回复杨振昕或主办方，不订阅飞书文档，不改飞书文档。
- 不合并 main，不 push 到 main。改动都留在 `feat/drawer-box` 分支上。
- 不往项目依赖里加 CAD 库。build123d 只装在单独的 venv 里。
- 密钥不进仓库。
