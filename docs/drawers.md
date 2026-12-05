# PiPER-X 抽屉零件箱：配置与验收

> **比赛实物箱与下方旧基线不同。** 实物箱用视频估计尺寸，仿真箱口距 380 mm、目标拉出量 100 mm；不要把下文 400 mm／120 mm 的旧拉片结果当作实物箱验收。

比赛箱结果按试验区分：[原把手与前板推关对照](#比赛箱-r1c1上沿斜片把手与仿真夹法su-110--su-112)、[拉片空载开关与贴位偏差](#su-117可移除拉片仅-r1c1-仿真)、[视觉定位拉片与带物推关](#su-119用-rgb-d-对齐拉片绕开交接区再推关)。[工具夹取结果](tool-grasp-evaluation.md)另列，不沿用方块的通过结论。

## 比赛箱 r1c1：上沿斜片把手与仿真夹法（SU-110 / SU-112）

视频 00:05.0、00:52.2、00:54.2 能看见上沿接缝、接近满宽的透明斜片和中央标记。SU-104 当作「下沿凸唇」的横线是斜片的自由边，不再保留下沿凸唇。图集 01 拉出近景、02 闭合侧视只作形状和比例参考，不认定同款、不套商品规格。

模型用宽 104 mm、沿斜面长 29 mm、厚 3 mm 的斜片（相对竖直前板 54°），根部在上沿下方 1 mm。前板和斜片都参与碰撞；中央标记和浅色 28 × 14 mm 自贴标签区只用于渲染，不添加穿孔、卡齿或垫片。标签区避开中心夹持通道。尺寸误差见 [尺寸记录](sim-dimensions.md)。

`r1c1` 从正面以 35° 俯角、0° 偏航、18 mm 夹前张口上下夹持；名义指尖目标在从根部到自由边 65% 处再向下偏 2 mm。未改变滑轨摩擦、夹力、关节速度、限位或验收门槛。现场先量斜片、上下相邻板和台面的净空，再示教，不能凭视频估值直接上机。

MuJoCo 3.17.0 记录两指夹到斜片；首段抽屉移动到 6.34 mm，开程结束 25.13 mm（SU-104 为 7.57 mm，门槛 90–102 mm）。关程中断，滑轨绝对余量 1.79 mm，不能算关合成功。未达到开程门槛，验收没有执行取物或交接。

旧版记录使用 SU-110 `dfe40f0` 的脚本：

```bash
uv run python scripts/drawer_physics_check.py r1c1 --trace-grasp --json /tmp/drawer-r1c1.json
uv run python scripts/render_drawer_sim.py --geometry /tmp/drawer-r1c1.png
```

`grasp_contacts` 记录接触对、法向、穿入量和指间距。四宫格是几何静态视图，不是开抽屉演示；运动渲染不会在实际拉距未达标时继续到取物。

SU-112 只对 `r1c1` 试浅勾和推前板。浅勾用固定张口：下探进入、抬高下指尝试托住斜片、上指限位，沿滑轨拉，随后降低卸载、后撤。`pinch` 对照仍闭合两指，改变沿斜面咬入比例和开程闭合力上限；上限只能低于或等于原模型额定值。关程接触对象只允许目标抽屉的前板，不再夹回斜片。台面、腕部、柜壳和邻格仍做避障检查。没有安全轨迹时记录失败，不跳过避障检查。

推关从柜体外侧下降，再沿斜线路径靠近前板外侧（名义接触点距中线 49 mm、距底边 12 mm，工具俯角 50°／偏航 −60°／滚转 15°）。18 mm 固定张口，单指侧面沿 +X 推，再外撤并抬回。仿真用实际滑轨位移重算进给起点，部分拉出不会直接沿用 100 mm 轨迹；实体没有这份仿真读数。1 mm 末端补推仅用于本模型，不是可直接示教的真机参数。

```bash
uv run python scripts/drawer_physics_check.py r1c1 --opening hook --trace-grasp --json /tmp/r1c1-hook.json
uv run python scripts/drawer_physics_check.py r1c1 --opening pinch --depth .55 --force-n 6 --trace-grasp --json /tmp/r1c1-pinch.json
```

敏感性一次只改 `r1c1` 的一个尺寸并按给定尺寸重新规划：`--thickness-mm 1/5`、`--angle-deg 39/69`、`--length-mm 19/39`（每次传一个数）。相邻抽屉保留名义几何。`motion_trace.samples` 是回放的实际拉距、夹爪位置和手指接触；`pull_contact` 显示离开把手前后两个轨迹读数。`close_replayed` 只代表关程控制命令完成；`close_verified` 还要求余量 ≤2 mm、接触前板且未碰斜片或标签，未授权障碍接触不得达到 1 mm。

SU-112 名义几何：浅勾只拉出 0.65 mm，未形成持续朝外的下指支撑；六组上下夹里最好的是 55%／6 N，开程结束 50.24 mm（峰值 50.44 mm），仍早于卸载失去把手接触。两种方法均未达到 90–102 mm，不继续取物或交接。最佳组改推前板后余量 0.81 mm；从仿真中独立预置 100 mm 开度起推的余量是 0.93 mm，不等于开程通过。现场先量斜片自由边截面及上下净空，不要加力绕过门槛。

### SU-117：可移除拉片（仅 r1c1 仿真）

现场规则在已查公开资料中未写明，不能把仿真通过当作现场可贴。采用贴在前板中部偏下的带竖鳍折片：28 × 16 mm 座面、50 mm 总前伸、24 × 2 mm 悬臂截面、14 × 20 × 3 mm 竖鳍。夹爪从左右夹住竖鳍，不再沿原斜面找夹点；关程仍沿用前板外侧推点。紫色件按牢固粘接的刚体建模，沿用斜片接触参数，不模拟纸板屈曲、胶带剥离或表面污染。

同一套场景只在 r1c1 加件；其余格子保留原几何。报告记录两指接触、朝抽屉外的峰值合力、禁碰接触、夹爪至保留贴标区的净空，以及拉片对原斜片、贴标区和上一格的净空。`--tab-y-mm`／`--tab-z-mm` 分别改变粘贴的横向／垂直位置，夹取目标保持名义位置。`--open-close-only` 单独验收空抽屉开关；去掉它可另测取物与交接后的关程。

```bash
uv run python scripts/drawer_physics_check.py r1c1 --opening tab --open-close-only --trace-grasp --json /tmp/r1c1-tab.json
```

名义空载实测：拉到 97.80 mm、卸载前没有滑脱、关合余量 0.94 mm；原斜片上下夹最佳 50.24 mm。拉片距上一格下界至少 14.43 mm，离贴标区 16.70 mm；开程峰值向外合力 1.34 N，仅说明仿真胶接的轴向载荷量级。

单轴敏感性：斜片 39°／54°／69°、厚 1／3／5 mm、长 19／29／39 mm，各档都拉到 97.80 mm；但 39° 和 39 mm 的推关规划撞原斜片，69° 和 5 mm 虽关合余量 ≤2 mm，回放也碰原斜片，不算关合通过。夹取目标不重新定位时，贴位横偏 ±3 mm 只拉出 8.52／8.82 mm 就中断；竖偏 −3 mm 开关通过，+3 mm 计划碰悬臂、未执行。先量实物并对中，不把这组单轴仿真当装配公差。

打印件（SU-117 建模，`cad/out/su117_tab.*`，说明见 [cad/README.md](../cad/README.md)）：座面和竖鳍与上述尺寸一致；悬臂截面从 24 × 2 mm 改为向下填到座面下沿的 24 × 10 mm，顶面不变，可无支撑直立打印。`scene.py` 的 `_tab_shelf` 已同步。同一台机器（MuJoCo 3.17.0）新旧悬臂对照：

| 命令 | 旧悬臂 2 mm | 新悬臂 10 mm |
|---|---|---|
| `r1c1 --opening tab --open-close-only` | 拉出 97.80、余量 0.94 | 拉出 97.80、余量 0.94；距上一格 14.43、距原斜片 9.74、距贴标区 16.70 mm |
| `r1c1 --opening tab --locate-tab`（带方块） | 文档值 97.81 / 8.94 / 0.97 | 97.81 / 交接 8.94 / 余量 0.97；撤离净空 20.51、99.29、105.22 mm |
| `r1c1 --opening tab --locate-tab --open-close-only --tab-y-mm 3 --tab-z-mm 3` | 未重跑（文档未单列数值） | 通过：拉出 97.98、余量 0.95，竖鳍定位误差 < 0.03 mm |
| `--bottom-tabs --continuous --manual-r1c2` | 97.83 / 97.77 / 98.01，余量 0.97 / 0.00 / 0.10 | 97.83 / 97.78 / 98.02，余量 0.97 / 0.00 / 0.10 |

三格全部 pass，最大非预期穿入仍为 0.044 mm 级。仿真没有胶层、打印件弹性和真实拉力，不能替代试贴试拉。

带方块的额外回放：拉到 97.81 mm、取起且交接落点误差 8.94 mm；回去关抽屉时腕部相机代理撞到已放下的方块，中断（余量 97.59 mm），因此整链不通过。离线网页播放的是空载开关，不是这次带物整链。

### SU-119：用 RGB-D 对齐拉片，绕开交接区再推关

`--locate-tab` 只用于 r1c1 的 `--opening tab`。固定相机从前侧斜看竖鳍，OpenCV 根据紫色和对齐深度找竖直侧面与上缘，将 Y/Z 回投到机械臂基坐标后再规划夹取。工装只假定竖鳍厚 3 mm、高 20 mm、前伸位置不变；仿真真实坐标仅用于报告误差，不用于瞄准。竖鳍贴低时夹其上半部，避免腕部相机随目标下探碰桌面；所需抬高超过 6 mm，或未识别出尺寸吻合的侧面，就不执行夹取。

不用只靠对位贴纸：SU-117 未补偿夹法的横向成功区只有名义 0 至 +2 mm，无法假定现场手贴能稳定落在该区间。固定相机方案不遮挡原 ArUco 预留区，但依赖相机外参、可见性和紫色对比；还未验证现场光照或拉片偏转、形变、胶接。

保留原交接点与前板推关姿态。带物放下后先按已校验路径回待命，随后经过抬高 35 mm 的外侧入口再下探推点；规划用交接后静止方块的实际仿真位姿做碰撞检查。30 mm 方块整链拉出 97.81 mm、交接误差 8.94 mm、关合余量 0.97 mm；撤离到推点前，腕部相机到方块、原斜片和上一排的各自最小净空为 20.51、99.29、105.22 mm。按原门槛通过，但原始记录仍含最大约 0.044 mm 的浅接触，不是零接触，也不是实机验收。

```bash
uv run python scripts/drawer_physics_check.py r1c1 --opening tab --locate-tab --trace-grasp --json /tmp/r1c1-with-payload.json
uv run python scripts/drawer_physics_check.py r1c1 --opening tab --locate-tab --open-close-only \
  --tab-y-mm 3 --tab-z-mm 3 --trace-grasp --json /tmp/r1c1-shifted.json
```

### 离线 3D 对照

SU-119 网页默认载入带 30 mm 方块的实际整链，可播放或拖时间轴，查看交接后撤离净空、或切到贴偏修正和 SU-117 空载对照。红色是方块，深灰长方体是腕部相机碰撞代理。橙色 11 × 11 mm 方块只是侧边 ArUco 位置示意。

使用项目已有的仿真依赖（MuJoCo 3.17.0）与 OpenCV，导出环境另需 `trimesh==4.11.2`。在项目外准备 `three@0.170.0` 和 `esbuild@0.24.2`；浏览器无需安装库。`SU117` 指向用 SU-123 整臂导出器重新采集的 SU-117 空载对照（`new.glb`、`new.arm.glb`、`new.json`），不能直接用缺整臂数据的旧产物。`BASELINE` 指向包含 SU-110 参考形状图 `comparison.png` 的目录。

```bash
export MUJOCO_GL=egl EGL_PLATFORM=surfaceless OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=2
export PYTHONPATH=src
"$VENV/bin/python" -B scripts/export_drawer_web.py capture 'SU-119 · 带方块整链' "$OUT/new" --opening tab --locate-tab
"$VENV/bin/python" -B scripts/export_drawer_web.py capture 'SU-119 · 贴偏修正' "$OUT/shifted" --opening tab --locate-tab \
  --open-close-only --tab-y-mm 3 --tab-z-mm 3
"$VENV/bin/python" -B scripts/export_drawer_web.py bundle "$OUT/new" "$SU117/new" "$JS/node_modules" \
  "$OUT/r1c1.html" assets/sim/piper_x/LICENSE --comparison "$BASELINE/comparison.png" --tuned "$OUT/shifted"
```

`OUT` 是已建好的产物目录，`JS` 是前端工具的安装目录。生成的 `r1c1.html` 可单独用支持 WebGL 2 的浏览器打开。

桌面工具及 r1c1 带工具的夹取试验另见 [SU-121 桌面工具评估](tool-grasp-evaluation.md)；此处的 30 mm 方块结果不外推到工具。

## 底排三格连续整链（SU-355）

用比赛箱名义几何（闭合前板距底座 380 mm、斜片相对竖直前板 54°）。三个抽屉各装一片紫色可移除拉片，固定 RGB-D 相机按格定位，夹爪夹拉片竖鳍，不夹原斜片。每格各放一个 30 mm 方块：左红、中蓝、右黄。单格试验各自从新场景开始；连续试验共用同一个 MuJoCo 状态，已交接的方块不移走、不重置；前三格以外不执行动作。

```bash
export MUJOCO_GL=egl EGL_PLATFORM=surfaceless OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=2
uv run python scripts/drawer_physics_check.py --bottom-tabs --json "$OUT/single.json"
uv run python scripts/drawer_physics_check.py --bottom-tabs --continuous --json "$OUT/continuous.json"
for angle in 39 54 69; do
  uv run python scripts/drawer_physics_check.py --bottom-tabs --push-only --angle-deg "$angle" \
    --json "$OUT/push-$angle.json"
done
PYTHONPATH=src "$VENV/bin/python" -B scripts/export_drawer_web.py bottom "$OUT" \
  "$JS/node_modules" assets/sim/piper_x/LICENSE
```

坡度试验每次在新场景将一个空抽屉置于 100 mm 开度，随后由 MuJoCo 实际回放推关。这样开程无逆解不会遮蔽关程的结论；独立推关通过也不等于该坡度的整链通过。

`OUT` 指向已建好的产物目录。最后一条命令还需上文列出的导出工具和 FFmpeg（`libx264`）；它从同一次连续回放生成 `drawer-bottom.mp4`、`drawer-bottom.html` 和 `replay-physics.json`，不把逐格独立回放剪接成连续通过。网页可单独打开，支持自由旋转、播放、拖动时间轴和跳到指定格；MP4 以两倍仿真速度播放，叠加仿真时间、格号、阶段和毫米读数。
传 `--partial` 时只导出实际连续通过的前几格，文件名为 `drawer-partial.*`，不替作三格备份录像。

如中格推关预检失败，用下列降级版。`--manual-r1c2` 保留机械臂开抽屉、取物和交接；机械臂空手回待命位后，MuJoCo 对中格滑轨施加外力表示人工推关，不重置场景、不使用机械臂推关，也不推算真实人手或操作力。加 `--middle-only` 可独立录制中格，输出 `drawer-r1c2-manual.*`；不加则输出同场连续的 `drawer-bottom-manual.*`。MP4 和网页都标注人工关段。

```bash
uv run python scripts/drawer_physics_check.py r1c2 --bottom-tabs --manual-r1c2 \
  --json "$OUT/single-manual.json"
uv run python scripts/drawer_physics_check.py --bottom-tabs --continuous --manual-r1c2 \
  --json "$OUT/continuous-manual.json"
PYTHONPATH=src "$VENV/bin/python" -B scripts/export_drawer_web.py bottom "$OUT" \
  "$JS/node_modules" assets/sim/piper_x/LICENSE --manual-r1c2
```

`仿真参考，不能直接给真机回放.json` 为现场示教参考表，不是 `calib/` 的示教输入。按格列出待命、拉片夹取、方块夹取和交接位；仅机器人推关通过的格列推关夹爪位及对应的前板推点。关节角为六轴弧度，夹爪中心坐标为底座系 XYZ 毫米，旋转矩阵的列是夹爪坐标轴在底座系中的方向。**仿真参考，不能直接给真机回放。** 实物坡度、尺寸、摩擦、固定方式和净空待现场实量，真机仍须另做示教与低速验收。

名义 54°，MuJoCo 3.17.0 单格复验：`r1c1`、`r1c3` 通过机械臂开、取、交接、关。`r1c2` 开程俯角为 45°；默认推关预检仍发现腕部会撞 `r2c1` 原斜片，全自动连续试验在中格停止。降级版单格和同场三格均跑通；三格结果如下（mm）：

| 格子 | 拉出 | 方块越前墙最小净空 | 交接 XY 误差 | 关后余量 | 最大非预期穿入 | 关合方式 |
|---|---:|---:|---:|---:|---:|---|
| r1c1 | 97.81 | 12.38 | 8.94 | 0.97 | 0.044 | 机械臂 |
| r1c2 | 97.77 | 10.73 | 8.65 | <0.01 | 0 | 人工（仿真） |
| r1c3 | 98.02 | 13.58 | 8.78 | 0.10 | 0.056 | 机械臂 |

仓库的 [示教参考表](仿真参考，不能直接给真机回放.json) 取自这次同场回放。最大非预期穿入低于原 1 mm 门槛，不代表全程零接触。

### 现场量角后的推点选择（仿真参考）

角度相对**竖直前板**测量。Y 偏移从该格中线量（以机械臂底座 +Y 为正），Z 偏移从前板底边量。这里只验证 39°、54°、69° 三档、空载和名义尺寸，不在三档之间插值或直接用作真机示教轨迹。

| 实测坡度 | r1c1 | r1c2 | r1c3 |
|---|---|---|---|
| 39° | 不用：夹爪路线碰本格斜片 | 不用：夹爪路线碰本格斜片 | 不用：夹爪路线碰本格斜片 |
| 54° | 参考 Y +49 mm、Z +12 mm；关后 0.94 mm | 不用：腕部碰上一排左格斜片 | 参考 Y −49 mm、Z +12 mm；关后 0.08 mm |
| 69° | 不用：虽只余 0.94 mm，仍擦本格原斜片 | 不用：腕部碰上一排左格斜片 | 同 54° 推点，改走更外、更低的过渡点（底座 X 180、Z 75 mm）；关后 0.08 mm |

右格改到远离邻格的一侧推前板，偏航／滚转改为 +60°／−15°，保留 50° 俯角和固定张口。69° 的低外侧过渡先让开上一排；不改滑轨、摩擦、碰撞体、力或验收门槛。表中“不用”或未实测坡度，先停止该格，量净空并另行低速重教，不沿用邻格、邻档或历史点位。

## 旧箱基线（仅保留作历史参考）

**主演示：底排三格 `r1c1 → r1c2 → r1c3`。可选加分：第二排右格 `r2c3`，在底排三格完成后才考虑。** 第 1 行是最下面一行，第 1 列是从机械臂看过去的左边。箱子居中，箱口离底座中心 400 mm；每格只放一件轻、冷态、易夹物体。仿真用 30 mm 方块，底排开后方块位于箱口向机械臂方向约 70 mm 的示教点。参见[现场演示脚本](demo.md#1-主演示底排三格约-3-分钟)。

## 仿真复现

```bash
REPO="$HOME/code/ddc2026-drawer"
uv run --project "$REPO" python "$REPO/scripts/drawer_physics_check.py" \
  r1c1 r1c2 r1c3 r2c1 r2c2 r2c3 --json /tmp/ddc-drawer-physics.json
# 额外跑第二排右格，默认仍只要求底排三格通过：
uv run --project "$REPO" python "$REPO/scripts/drawer_physics_check.py" \
  --bonus-r2c3 --json /tmp/ddc-drawer-bonus.json
uv run --project "$REPO" python -m ddc.sim.drawer_plan scan \
  --x-front 0.40 --rows 1 2 3 4 --tab-rows 1 2 3 4 --json /tmp/ddc-drawer-scan.json
```

几何检查按「关节移动 → 夹爪改宽」的执行顺序采样；关节步长不超过 0.05 rad，抽屉位移与夹爪宽度步长不超过 2 mm。机械臂／相机代理相对场景穿入至少 1 mm 才报告，开关时允许手指接触目标拉片。开、关、取都显式从 `ready` 出发并返回 `ready`。物理检查另读抽屉位移和方块位置；底排门槛为拉开 108–122 mm、方块抬过抽屉墙并到达交接区、关合余量 ≤2 mm。不加 `--bonus-r2c3` 时，第 2 排以上只做空抽屉开关检查。

**限制**：箱体和拉片用目录尺寸，腕部相机是代理几何；未模拟真实线束、卡扣、止挡强度或箱体松脱。滑轨起动摩擦设为 1 N；仿真关合末端试探补行程最多 8 mm，**不能当成真机补推量**。采样通过不等于连续空间或实物安全认证。

### 复测结果（MuJoCo 3.17.0）

| 抽屉 | 拉出（mm） | 方块离开抽屉墙的高度（mm） | 关合余量（mm） | 判定 |
|---|---:|---:|---:|---|
| r1c1 | 118.07 | 34.98 | <0.01 | 开、取、交接、关通过 |
| r1c2 | 117.98 | 34.62 | <0.01 | 开、取、交接、关通过 |
| r1c3 | 117.99 | 34.97 | <0.01 | 开、取、交接、关通过 |
| r2c1 | 118.11 | — | <0.01 | 空抽屉开关通过 |
| r2c2 | 118.07 | — | <0.01 | 空抽屉开关通过 |
| r2c3（旧姿态 15°） | 125.79 | — | <0.01 | 关得到底，但超过 122 mm 门槛；不使用此姿态 |

底排三个方块的落点距交接点 9.01–9.18 mm（水平距离）。第二排右格的 125.79 mm 是旧的 15° 空抽屉基线，不是下述加分轨迹。

0.40 m、前四排均装拉片时，几何扫描记录：`r3c1/r3c3/r4c1` 找到开关轨迹但没有取物轨迹；`r3c2/r4c2/r4c3` 的夹爪或腕部碰前壁／唇边。第 3、4 行未做物理回放。第 2 行在这轮加装上排拉片的配置下也未找到取物轨迹。

软件验收：`pytest -q tests/test_drawers.py tests/test_agent.py tests/test_assistant.py` 共 **23 passed**。`r1c2 cycle` 报告拉出 118.0 mm、关后 0.0 mm。另用本机 HTTP 回环端点跑通 `assistant --drawers` 的查、开、关工具协议（不是云端语言模型验收）；未测试真机。

### 可选加分：第二排右格 `r2c3`

**MuJoCo 3.17.0 完整通过，未做真机验收。** 不移动箱子，也不改限位、拉片和底排轨迹。沿用 400 mm 箱口距、120 mm 指令行程、原拉片和腕部相机代理；加载 30 mm 方块（默认质量 50 g），闭合时置于中线、距箱口向内 60 mm。只改右格的轨迹：

1. **拉取**：工具轴相对水平向下 30°、偏航 0°。旧 15° 在夹紧前就勾动了抽屉；改姿态比单独缩短 15° 的行程更有余量。15°／114 mm 在空抽屉单独试验也能过，峰值 119.95 mm，但未用它验收整套取物。
2. **取出**：工具轴相对水平向下 70°、偏航 0°，横向夹方块。夹住后沿工具轴退 105 mm，再到夹爪抓取参考点 `(235, −123, 210)` mm（机械臂底座坐标），先越过前壁再回 `ready`。试验中若直接从斜退点回 `ready`，哪怕最终送到交接区，方块扫掠范围仍会侵入前壁区域，不能算通过。

| 指标 | `r2c3` 带方块复测 |
|---|---:|
| 稳定拉出量 | 118.31 mm |
| 整个开、夹、交接、关过程的拉出峰值（2 ms 采样） | **118.45 mm** |
| 方块跨前壁时下沿最小净空（66 个样本） | 36.43 mm |
| 夹取阶段方块与抽屉壁／拉片穿入 ≥1 mm | 未观测到 |
| 交接落点距目标的水平误差 | 5.74 mm |
| 关合余量 | <0.01 mm |

`--bonus-r2c3` 只跑仿真，不写入示教文件；主流程后的可选结果看报告中 `mode: bonus` 的 `status`，不改变底排退出码。现场必须先通过右格的空载开合和单件全流程；实测超过 122 mm、擦碰或夹不稳就跳过。第二排左、中两格仍只有空载开关证据。

## 软件入口

在独立工作目录运行，避免覆盖已有 `calib/`：

```bash
cd "$(mktemp -d "${TMPDIR:-/tmp}/ddc-drawer-demo.XXXXXXXX")"
uv run --project "$REPO" python -m ddc.sim.drawer_plan write --x-front 0.40 --rows 1
uv run --project "$REPO" python -m ddc.drawers put r1c2 红色方块
uv run --project "$REPO" python -m ddc.drawers run r1c2 cycle --backend sim
uv run --project "$REPO" python -m ddc.assistant --backend sim --perception color --drawers --text
```

- `cycle` 在同一仿真进程依次开和关，会打印由 MuJoCo 测得的毫米数。`assistant --drawers` 建的是**空抽屉场景**；`put` 仅登记清单，不生成物体。要复现取物与交接，用上面的物理检查脚本。
- 助手仍需配置 `DDC_LLM_*`。抽屉模式只提供查清单、开、抓取、交接、关、记忆，不提供会自动回 `park` 的桌面动作。只允许一个抽屉处于打开状态；拒绝关错格、夹取与清单不符的物品，或从未经示教的姿态启动。关节或夹爪动作中断后锁定本次会话，不接受语音恢复；需人工确认抽屉／夹爪状态、复位至待命再重启。
- 仿真写 `calib/drawers.json`；真机只读单独的 `calib/drawers-taught.json`。到货后在拖动示教模式下用 `python -m ddc.drawers add-key r1c2 open --grip 0.03 --backend real` 记录单帧；首尾都必须是 `ready`，返回后才保存成可回放动作。真机助手还需 `--confirm-drawer-start`。如果示教文件含 `pick`，必须在 `calib/poses.json` 示教 `hand_over`；否则助手在连接机械臂前退出。仅开关抽屉不要求示教交接位，真机抽屉模式不会使用仿真默认交接位。开关工具返回的是**轨迹回放完成**，不是抽屉位置已由传感器确认。

## 真机放行条件

1. 按 [CAD 尺寸表](../cad/README.md) 实量 4×M5 安装孔、箱体、抽屉上沿斜向下的把手、隔板间隙，以及 305、支架和线束；先校验底板不会滑、箱体不会横移或掀起。限位先在不接机械臂时试拉，验证不会脱胶或卡死。
2. 确认滑轨拉力、夹爪实际开口和 effort；只从底排单格空载、低速、隔离观众、可立即急停开始。从 `ready` 重教开关，确认抽屉确实拉到位／合到底后，才加方块、交接和剩余格。仿真点位不复制到真机。
3. 自带物品、加工与规则按主人 11-29 的决定处理：「自带，加工，规则我觉得都没有问题的」。这不等于实体交接已放行；放行前不让观众伸手进入机械臂工作区。
