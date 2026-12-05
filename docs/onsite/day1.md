# 现场第一天（12-05）按序清单

时间：12-05 13:00 张江签到，15:30–18:00 领机（`SU-25` 总管转达）。当天要在现场完成「领机 → 固定 → 量尺 → 贴标 → 标定 → 示教 → 单格低速」。下面每一步都写了命令或操作、通过标准、失败怎么办、出处。

**总原则**

- 一次只放行一格：`r1c1` 空载通过 → `r1c1` 带方块通过 → `r1c2` → `r1c3` →（可选）`r2c3`。任何一步没通过，就不进入下一步，也不让观众伸手进工作区。
- 仿真里的点位、拉出量、补推量都不复制到真机（`docs/drawers.md`「真机放行条件」第 2 条）。
- 不确定就停：说「停下」、Ctrl+C 或按急停按钮；故障后人工确认抽屉/夹爪状态、复位到 `ready` 再重启（`docs/demo.md` 第 1 节末）。
- 所有仿真数字都是估计值，不是实测；实测结果填 `measure.md`。**实测不满足就停下这个动作并上报，不用估值放行、也不为了凑仿真值改限位或安全参数。**

## 0. 出发前一晚（12-03 晚）

1. 按 `packing.md` 装箱并逐项打勾。
2. 手机里存一份 `onsite.html`（离线可读），PDF 打印件放在随身包，不要托运。
3. 记下 ddc lead 打好的代码 tag，写在这里：＿＿＿＿＿＿＿＿（tag 名）；U 盘里放该 tag 的完整仓库。
4. 在能上网的地方先跑一次 `python3 -m ddc.selfcheck --only imports`（只在有环境的机器上有意义），把缺的 Python 包装进离线包。

**失败怎么办**

- 打印件打不出来：先用手机看 `onsite.html`，到上海后找酒店/会场打印店按 100% 重打；三份 PDF 里有打印机和尺量说明，不要用「适应页面」凑。
- U 盘里的仓库不完整：出发前用 `git clone --branch <tag> --depth 1` 重新拷一次，现场没有网络就补不了。
- 配件缺项（尺、卡尺、灰板）：先登记缺了哪件，停掉依赖它的步骤并上报；就地采购要另外确认，不默认买。降级（例如没有卡尺只做目视 + 钢尺）必须在记录里写清哪项没量。

## 1. 领机点交

**操作**：按 ops `work/ddc-hackathon/2026-11-26-partner-devices-and-packing-list.md`「出发清单」逐项核对，登记序列号。

| 设备 | 必须点到的附件 |
|---|---|
| 松灵 PiPER-X | 两指夹爪、24 V 原配电源适配器、USB-CAN 适配器、航插线、4×M5 底座螺丝、扳手 |
| 地瓜 RDK S100P | 原配 DC 电源（12–20 V 圆口，外径 6 mm／内径 2.5 mm，随附 90 W）、系统镜像说明 |
| 奥比中光 Gemini 335 | USB 3 Type-C 数据线 |
| 备用 | RDK X5 8GB（若已获批）、Gemini 305（若已获批） |

**通过标准**：型号与数量对上、外观无磕碰、每个设备的序列号抄到纸上。
**失败**：缺件或型号不符，找选手服务登记，不要拿别的设备的线替代（尤其电源与 USB-CAN）；缺电源就不上电，当天只做讲解。
**出处**：ops 出发清单「主链路优先核对」「RDK S100P 行前准备」；`docs/demo.md` 第 3 节第 1 步。

## 2. 工位布置（先摆，再上电）

**操作**

1. 确认桌板厚度、插座数量、排插是否允许使用（未获准就不用排插）。
2. 底座夹具装到桌板，机械臂底座固定死；相机支架（Gemini 335 俯拍）固定。
3. 柜子放在底座正前方，柜宽中线对齐底座中线、柜底与底座安装面同高；距离只按**实物摆位、俯拍视野和臂可达性**确认，摆好后用钢尺量实际值填 `measure.md` A9。（仿真里用的 380 mm 只是估计栏里的一个参考值，不作为操作指令，也不作为通过条件。）
4. 先不上电，用手把每一格抽拉一遍，确认不脱胶、不卡死、行程末端有止挡。

**通过标准**：用力推柜体不横移、不掀起；四角不翘；俯拍能看到整格、臂能到格中心；实际距离已量并记录；手拉每格顺滑。
**失败**：夹具夹不住或桌板太薄，先换夹具/垫板；柜子无法固定就用扎带或双面胶做临时限位，并在演示前重新量一遍。摆好后如果俯拍相机看不全一格、或臂够不到格中心，**停下上报**，不要靠伸长臂/改安全参数去够。
**出处**：`docs/drawers.md`「真机放行条件」第 1 条；SU-123 的 380 mm 是仿真假设。

## 3. 上电与分项自检

第一步只验设备，**不要**一上来就跑全量自检：`calib` 要等标定文件生成、`llm` 要密钥和网络，干净环境在这两项上必然 FAIL（`selfcheck.py` 的 `check_calibration` / `check_llm`）。

```bash
python3 -m ddc.selfcheck --only board,imports,can,arm,cameras,audio
```

**通过标准**：`board`、`imports`、`can`、`arm`、`cameras` 必须 PASS；`audio` 允许 SKIP 或 FAIL——没有声卡就全程用 `--text`，不影响机械臂。`SKIP` 只允许出现在非 Linux 的检查上，板端前五项不应有 SKIP。
**失败**

| 现象 | 处理 |
|---|---|
| `imports` FAIL | 按提示装缺的包；`pyorbbecsdk2` 需按 `scripts/install_rdk.sh` 用 `--no-deps` 装 |
| `can` FAIL，提示 interface down | 用板端 SDK 里的脚本（**不在仓库里**，`vendor/` 不进 git）：先 `python3 -c 'import pyAgxArm,os;print(os.path.dirname(pyAgxArm.__file__))'` 找到路径，再 `sudo bash <该路径>/scripts/linux/can_activate.sh can0 1000000`；前提是板端已装 pyAgxArm（离线包 `vendor/` 或官方 SDK），并装了 `ethtool`、`can-utils`，且 `gs_usb` 模块在（`selfcheck` 的 `board` 项会查）。SDK 没装就先装离线包再来 |
| `arm` FAIL | 查 24 V 电源与航插，重新上电；仍失败记下 firmware profile 与 fps，找松灵技术支持 |
| `cameras` FAIL | 换 USB 3 口、查 `lsusb \| grep 2bc5`、确认 udev 规则；两台相机都在时先设序列号再测 |
| `audio` FAIL | `arecord -l` 看有没有声卡；没有就用 `--text`，不影响机械臂 |

**同时记下**：`selfcheck` 打印的两台相机序列号 → `DDC_OVERHEAD_SERIAL`、`DDC_WRIST_SERIAL`；声卡编号 → `DDC_AUDIO_IN`、`DDC_AUDIO_OUT`；写进 `~/ddc.env` 后执行 `chmod 600 ~/ddc.env`。

写完要在**每个新终端**里加载并导出，否则程序读不到（`selfcheck.py`、`backend.py` 都读进程环境）：

```bash
set -a; . ~/ddc.env; set +a     # 同 docs/demo.md 第 1 节
python3 -m ddc.selfcheck --only board,imports,can,arm,cameras,audio
```

确认这次不再提示 `set DDC_*_SERIAL`（两台相机时尤其要看）。
**出处**：`docs/demo.md` 第 3 节第 1 步、第 4 节环境变量表；`src/ddc/selfcheck.py` 的 `--only` 清单。

## 4. 实物量尺（贴任何东西之前）

按 `measure.md` 顺序量。**最少先量这 5 项**，量完再决定要不要改拉片贴位：

1. 斜片把手的坡度、厚度、沿斜面长度、前伸量、下垂量；
2. 前板宽 × 高；
3. 抽屉实际可拉出行程；
4. 上下相邻格（含上一格下沿）的净空；
5. 夹爪实际开度 + 单格拉动所需最大力。

**通过标准**：每一项都填进 `measure.md` 的「实测」列，并签字/写时间。
**失败**：量不出来（被固定件挡住）就先松开重新摆，不要用仿真估值代替；量到的值与估计差很多时，按表里「量完后改什么」处理，不改安全参数。
**出处**：`docs/sim-dimensions.md` 与 `src/ddc/sim/dimensions.py`（估计值来源）；`docs/drawers.md`「真机放行条件」第 1 条。

## 5. 贴 ArUco 与拉片（先只做 `r1c1`）

**操作**

1. 拿打印件先核对尺寸：ChArUco 一格量出来必须是 30.0 mm；ArUco 页底部有 30 mm 与 100 mm 校验块，尺子量过再用。
2. 按 `onsite/pdf/aruco_tags_a4.pdf` 贴 `r1c1` 的码（字典 `DICT_5X5_100`，id 见 PDF 表头）：只贴在前板平面和斜片预留贴标区，**不要贴到紫色竖鳍上**——拉片识别用的是固定相机的紫色掩膜加深度（`src/ddc/sim/tab_vision.py`），不读 ArUco。这些码目前是备用定位，不卡任何现场步骤。
3. 按 `onsite/pdf/pull_tab_template_a4.pdf` 裁、折、贴拉片：座面贴在**前板中部**（水平居中线），座面上缘距前板顶约 23 mm、下缘距前板底约 1 mm（对应仿真 1–17 mm 区段）；竖鳍朝外，鳍面竖直、法线朝左右，紫色面朝两侧。
4. 胶带压实 30 s，手拉竖鳍 3 次确认不脱。

**材料以 `packing.md` 为准**：竖鳍和悬臂用 3 mm 灰板；300 g 卡纸一层只有 0.3–0.4 mm，PDF 第 1 页写的「叠 2–3 层」到不了 3 mm——**PDF 上的材料说明以本清单（本条 + `packing.md`）为准**，座面可以用 300 g 卡纸。

**3 mm 灰板折不了 90°**：模板上的折襟和折脚要**分开裁**，再粘成 L 形（硬卡纸可以折，灰板不行）；悬臂叠厚比名义值多约 1 mm，A6 的上下净空按实测重新核，不要按 9–11 mm 硬套。

**名义高度也以本清单为准**：悬臂占 z = 9–11 mm、竖鳍 z = 11–31 mm（`src/ddc/sim/scene.py` 的拉片几何）。PDF 第 2 页的侧视图只是示意，它把悬臂画在 8–10 mm、鳍画在 10–30 mm，差 1 mm，不要按图去对高度。

**通过标准**：竖鳍左右各 20 mm 内无遮挡；手拉不脱；拉片不与上一格抽屉下沿干涉（目视 1 mm 以上间隙）。
**失败**：粘不牢 → 换更宽的胶带或加扎带；位置偏 → 撕下重贴，**不要**靠夹爪去补偿（SU-117：横向成功区只有 0…+2 mm）。
**出处**：`docs/drawers.md`「SU-117：可移除拉片」；SU-112 方案 B（斜片侧边 10–12 mm 小码 + 短编号）；打印说明见三份 PDF 的第 1 页。

## 6. 手眼标定

**先换板**：俯拍（eye-to-hand）时把 ChArUco 板夹在夹爪上，夹长边；腕部（eye-in-hand）时把板平放在台面上（`docs/demo.md` 第 3 节第 3 步）。

**操作前提**：先把臂摆到名义姿态，然后**退出拖动示教**、让臂回到正常使能状态——之后程序会围绕这个名义姿态自动生成并执行 20 个采样姿态（`src/ddc/calibrate.py` 的 `collect`），过程中不要碰臂、不要留在示教模式。

```bash
python3 -m ddc.calibrate board --out calib/board_a4.png   # 仓库脚本生成，按 100% 打印
# 板夹在爪上，手动摆到俯拍相机视野中央附近，然后：
python3 -m ddc.calibrate overhead --backend real -n 20
# 板平放台面，臂摆在能看全板的位置，然后：
python3 -m ddc.calibrate wrist    --backend real -n 20
python3 -m ddc.selfcheck --only calib
```

**通过标准**：两次都打印 `residual: … mm, … deg`，保留样本 ≥ 12/20；`calib/handeye.json` 同时有 `T_base_overhead` 与 `T_flange_wrist`，`--only calib` 打印 PASS。

**精度口径有两处写法，按严的记**：`src/ddc/calibrate.py` 的说明是约 **3 mm / 0.5°**，`docs/demo.md` 第 3 节写的是 **< 3 mm / 1°**。现场以 3 mm / 0.5° 为目标；超过 1° 一定不算通过，介在两者之间就记下实测值并复核（重标或换更大的板面距离）。
**失败**：板子没进视野 → 移动名义位姿重来；样本不足 → 让板子在画面里更大；残差过大 → 先查打印是否缩放（量一格 30 mm）；换板后没重跑对应相机 → 那一项会缺 key，`--only calib` 会报 `missing [...]`。
**出处**：`docs/demo.md` 第 3 节第 3 步；`src/ddc/calibrate.py`。

## 7. 示教点位

先录 `ready`：`add-key` 以 `calib/poses.json` 里的 `ready` 作为「回到位」判据（没有就用仿真默认值），现场应该录真实的待命姿态。

```bash
python3 -m ddc.poses record ready --backend real
python3 -m ddc.poses record hand_over --backend real     # 交接位必录，缺它真机拒绝交接
python3 -m ddc.poses list --backend real
```

`add-key` **一次只记一帧**：每次调用读当前关节和这一帧的夹爪宽度 `--grip`（米），第一次必须站在 `ready`，之后每摆一个工作帧调一次，最后回到 `ready` 再调一次，才会打印 `saved N keyframes (ready → ready)` 并写进 `calib/drawers-taught.json`；中途只会打印 `staged … finish at ready to save`。

**`--grip` 是每帧各自的夹爪宽度，全程写同一个值就等于夹爪一直不动**（回放时只有相邻两帧宽度不同才会动夹爪，`src/ddc/drawers.py` 的 `play_keys`）。规则：

- 接近、撤离帧写**张开值**；
- 到了夹取位，在同一姿态再调一次、写 `--grip 0` 合爪；
- 回放顺序就是记录顺序。

**`r1c1 open` 的帧顺序**（张开值 0.018 = 仿真 `OPEN_W`）。帧与帧之间是关节插值，末端走弧线不是直线，所以接近/撤离必须补过渡帧、拉出段必须补中间帧；照仿真每 1 cm 一帧是 11 帧拉出，现场至少每 1–2 cm 一帧：

```bash
# 1) ready（首帧必须在 ready）
python3 -m ddc.drawers add-key r1c1 open --grip 0.018 --backend real
# 2–5) 接近过渡：先到臂前方约 0.15 m、高约 0.25 m 的位置，再下到前板外侧、对准竖鳍（4 帧都张开）
python3 -m ddc.drawers add-key r1c1 open --grip 0.018 --backend real
python3 -m ddc.drawers add-key r1c1 open --grip 0.018 --backend real
python3 -m ddc.drawers add-key r1c1 open --grip 0.018 --backend real
python3 -m ddc.drawers add-key r1c1 open --grip 0.018 --backend real
# 6) 夹住竖鳍的姿态
python3 -m ddc.drawers add-key r1c1 open --grip 0.018 --backend real
# 7) 同一姿态再调一次，合爪
python3 -m ddc.drawers add-key r1c1 open --grip 0     --backend real
# 8–18) 拉出段：每 1–2 cm 一帧（仿真 11 帧、每 1 cm），全程合爪
python3 -m ddc.drawers add-key r1c1 open --grip 0     --backend real   # 共 11 帧，每 1–2 cm 一次
# 19) 拉到位的同一姿态松开
python3 -m ddc.drawers add-key r1c1 open --grip 0.018 --backend real
# 20–24) 撤离过渡：先后退约 1 cm，再抬高到约 0.25 m、退到臂前方约 0.15 m 的位置
python3 -m ddc.drawers add-key r1c1 open --grip 0.018 --backend real   # 重复 5 次
# 25) 离柜子足够远以后，用 goto ready 回位，再调一次保存
python3 -m ddc.poses goto ready --backend real
python3 -m ddc.drawers add-key r1c1 open --grip 0.018 --backend real
```

**为什么不能从 `ready` 直接去前板**：关节插值下肘部会甩进上一格（`src/ddc/sim/drawer_plan.py` 的接近段注释），所以接近和撤离都有「臂前方高位 → 前板外侧 → 对准」的过渡帧；撤离同样先退再抬，不能原地起。

**`r1c1 close` 全程不合爪**（固定张口 0.018 = 仿真 `PUSH_WIDTH`；`docs/drawers.md` 也写「18 mm 固定张口，单指侧面沿 +X 推，再外撤并抬回」）。从柜体外侧高位进出，不要从前板正面直插：

```bash
# 1) ready
python3 -m ddc.drawers add-key r1c1 close --grip 0.018 --backend real
# 2–4) 外侧通道：先到柜体外侧高位（约 100 mm 高、离前板远），再到推点前方的 lead 位
python3 -m ddc.drawers add-key r1c1 close --grip 0.018 --backend real   # 共 3 帧
# 5–15) 推的一段：每 1–2 cm 一帧，沿 +X 推到底（仿真 11 帧、每 1 cm；
#        仿真末端 1 mm 补推是真机不照搬的模型参数）
python3 -m ddc.drawers add-key r1c1 close --grip 0.018 --backend real   # 共 11 帧
# 16–19) 撤：先退回 lead 位，再回外侧高位
python3 -m ddc.drawers add-key r1c1 close --grip 0.018 --backend real   # 共 4 帧
# 20) 回到足够远的外侧后 goto ready，再调一次保存
python3 -m ddc.poses goto ready --backend real
python3 -m ddc.drawers add-key r1c1 close --grip 0.018 --backend real
```

**close 里的「外侧」是推点外侧的通道**：先到前板拉出量位置、再向 y 偏约 +35 mm 的一侧（`src/ddc/sim/drawer_plan.py:331` 的 `lateral`），用来避开交接区。它和 open 里的「臂前方约 0.15 m」不是同一个方向，不要按 open 的朝向摆。

`pick` 的夹爪仍按第 9 步那样张开 → 合紧 → 抬起 → **夹着回 `ready`（到 `hand_over` 交接时才松）**；`close` 例外，它靠固定张口推前板，**任何一帧都不要写成 0**。

**`pick` 的前提**：录的时候抽屉必须是**开着**的，方块在每次一样的示教位置（`src/ddc/drawers.py` 的 `DrawerSkills.pick` 假设物品在固定点）。运行中的 `open` 还没验收，**不要为了录 pick 先去回放刚录的 open**；用手把抽屉拉开即可，或者把 pick 的示教挪到第 8 步 open 验收通过之后再做。顺序：`open` → `pick` → `close`。方块 30 mm，张开值用 0.06（= 方块宽 + 0.03）。

```bash
python3 -m ddc.drawers add-key r1c1 pick --grip 0.06 --backend real   # ready
python3 -m ddc.drawers add-key r1c1 pick --grip 0.06 --backend real   # 格上方
python3 -m ddc.drawers add-key r1c1 pick --grip 0.06 --backend real   # 下探到夹取位
python3 -m ddc.drawers add-key r1c1 pick --grip 0    --backend real   # 同一姿态合爪
python3 -m ddc.drawers add-key r1c1 pick --grip 0    --backend real   # 抬起
python3 -m ddc.drawers add-key r1c1 pick --grip 0    --backend real   # 回 ready，保存
```

**最后一帧必须用 `goto ready` 回位**：`READY_TOLERANCE` 只有 0.015 rad，手拖回去基本对不上。退出拖动示教模式 → `python3 -m ddc.poses goto ready --backend real` → 再调一次 `add-key`（带上该动作最后一帧的 `--grip`）。

**中断怎么办**：staged 帧存在 `calib/drawers-taught.staging.json`，下一次 `add-key` 会**接着往后面追加**，旧残帧不会自动丢，直接回 `ready` 再录会把「残帧 + ready」存成正式轨迹。恢复分两种情况：

- **这一格这个动作还没有正式轨迹**（第一次录）：直接清，`clear` 只会删掉 staging 里的残帧。

```bash
python3 -m ddc.drawers clear r1c1 open --backend real
```

- **已经有正式轨迹、要重录**：`clear` 会**同时删掉正式轨迹和 staging**（`src/ddc/drawers.py` 的 `clear` 分支）。重录本来就要覆盖，所以可以清，但清之前要确认「这一格这个动作可以重录」；如果只想丢残帧、保留现有正式轨迹，就手工编辑 `calib/drawers-taught.staging.json`，删掉该格该动作的键，不要跑 `clear`。

可以 `python3 -m ddc.poses goto hand_over --backend real` 逐个确认交接位可达，但**跑完它会停在交接位、不在 `ready`**；下一步回放前必须先回 `ready`：`python3 -m ddc.poses goto ready --backend real`（§8 开头那条是开抽屉，不是回 ready）。

**通过标准**：`calib/poses.json` 有 `ready` 和 `hand_over`；`calib/drawers-taught.json` 里 `r1c1` 有 `open`、`close`、`pick` 三组，每组首尾都接近 `ready`；`open` 和 `pick` 至少各有一帧 `--grip 0`（合爪），`close` 全程是 0.018（张开）。
**失败**：`the first keyframe must be at the taught ready pose` → 先 `goto ready` 再开始；录到一半断了 → 见上面「中断怎么办」；`hand_over` 录不上 → 真机助手和 `poses goto hand_over` 都会拒绝，重录，不要用仿真默认值。
**出处**：`docs/demo.md` 第 3 节第 4 步；`src/ddc/drawers.py` 的 `add-key` / `clear` / `play_keys`；`src/ddc/sim/drawer_plan.py` 的拉片张开/夹住宽度。

## 8. `r1c1` 空载、低速

`open`/`close` 是两个独立动作，分两次跑：

```bash
python3 -m ddc.drawers run r1c1 open  --backend real --confirm-start
python3 -m ddc.drawers run r1c1 close --backend real --confirm-start
```

**每跑一条之前**，人工确认三件事并保持到按回车：臂真的在 `ready`（不是刚 `goto hand_over` 的位置）、夹爪里没有东西、这只抽屉在预期的一端。`--confirm-start` 只是「操作者已确认」，程序不会替你检查；跑完打印的是 `trajectory finished; verify drawer position by hand`，真机没有抽屉位移传感器。
**通过标准**：抽屉被拉到止挡附近（目视与手试一致），关合到底、无卡滞、无擦碰、腕部相机不碰前板；拉出量记进 `measure.md` A5。
**失败**：卡住或夹空 → 停，人工复位到 `ready`、确认抽屉状态，重示教该动作；连续两次失败就跳过这一格，不要转去下一格。
**出处**：`docs/drawers.md`「软件入口」「真机放行条件」第 2 条。

## 9. `r1c1` 取物轨迹与带件整链

先单独验 `pick` 轨迹（缺 `pick` 时 `drawers run r1c1 pick` 会直接报 `missing keyframes for pick`，助手里的 `DrawerSkills.pick` 也会返回失败、不再夹取），再跑整链。

```bash
# 1) 单独回放取物轨迹（抽屉要先按第 8 步 open 打开）
python3 -m ddc.drawers run r1c1 pick --backend real --confirm-start

# 2) 复位：用手接住方块放回示教位置 → 关抽屉 → 确认三格闭合、夹爪是空的、臂在 ready
python3 -m ddc.drawers run r1c1 close --backend real --confirm-start

# 3) 清清单再登记（pick 要求这一格正好一件；同一格重复 put 或还放着别的东西都会失败）
python3 -m ddc.drawers where 红色方块
python3 -m ddc.drawers take r1c1 红色方块      # 反复执行，直到下面 where 返回 not in inventory
python3 -m ddc.drawers where 红色方块          # 必须打印 not in inventory
python3 -m ddc.drawers list                    # 看这一格 items 是否为空、别格有没有同名物
python3 -m ddc.drawers put r1c1 红色方块

# 4) 整链：开 → 取 → 交接 → 关
python3 -m ddc.assistant --backend real --drawers --confirm-drawer-start --perception color --text
# 输入：把红色方块拿出来放到交接区
```

这条轨迹里的夹爪动作是示教时**逐帧**定的（接近张开 → 同一姿态合紧 → 抬起 → 夹着回 `ready`，到 `hand_over` 交接时才松），回放不会自己决定夹多宽；`gripper_width() > 3 mm` 只在已经下达过合爪命令之后才有判别力，不能拿固定张口当「夹住了」。

第 2 步不能省：单独回放 `pick` 之后臂回到 `ready` 但**手里夹着方块、抽屉还开着**；而第 4 步的助手按「三格闭合、夹爪空」启动（`--confirm-drawer-start` 就是这个前提），不复位的话 `open` 会先把方块掉在 ready 位置，再按关着的轨迹去够拉片，臂会撞抽屉。

**通过标准**：`pick` 回放后方块真的离开抽屉并被夹住（手拉住确认，`gripper_width() > 3 mm` 才算夹住）；整链里方块越过前壁、落到交接区、抽屉关回到底。
**失败**：夹不稳 → 只演示空载开关；交接点不合适 → 回第 7 步重录 `hand_over` 再来；关程碰方块 → 见 SU-119 的「抬高 35 mm 外侧入口」，本单不复制参数，按现场重示教；`pick` 回放报缺帧 → 回第 7 步补录；整链报清单不符 → 先反复 `take` 到 `where` 返回 `not in inventory`，再 `put` 一次；注意同一格里放着别的东西、或别格有同名物，`pick` 同样会失败。
**出处**：`docs/drawers.md`「SU-119」「软件入口」；`src/ddc/drawers.py` 的 `pick` 与 `run` 分派。

## 10. `r1c2`、`r1c3`

重复第 5（贴标/贴片）、7（示教 ready 之外的 open/close/pick）、8（空载）、9（带件）四步，每格独立示教，不复用 `r1c1` 轨迹。
**通过标准**：每格空载通过后才带件；三格全部关回。
**失败**：任一格失败就只用已通过的格子做演示，演示词按格数改。
**出处**：`docs/drawers.md`「软件入口」「真机放行条件」第 2 条；`docs/demo.md` 第 1 节演示表。

## 11. `r2c3`（可选加分，永远最后）

只在底排三格都通过、且还有 30 分钟以上时才做。先空载开合，再单件整链。
**跳过条件**：实测拉出峰值 > 122 mm、擦碰、夹不稳、时间不足（`docs/drawers.md`「可选加分：第二排右格 r2c3」）。

## 12. 语音与视觉大模型联调

```bash
python3 -m ddc.assistant --backend real --perception color -c "红色的方块在哪？指一下"
python3 -m ddc.assistant --backend real --voice --tts
```

**注意：不能承诺断网跑通。** `--perception color` 只把「识别物体」这一步换成本地颜色阈值；`assistant` 启动时仍会 `LLM.from_env()`（`src/ddc/assistant.py`），没有 `DDC_LLM_BASE_URL`／`DDC_LLM_API_KEY`（或 `DDC_VLM_*`）会直接抛 `RuntimeError`，有键但没网时第一句指令就会失败。所以：

- 能跑 assistant 的前提是第 3 步的 env 里配好了大模型，且现场网络通（或走手机热点）。
- 断网时可用的是 `selfcheck --only board,imports,can,arm,cameras,audio`（**不含 `llm`**，`llm` 要联网查模型列表）、`calibrate`、`poses`、`drawers run`，演示改走「抽屉 CLI + 人工解说」。

**这两条真机命令是桌面模式**（没有 `--drawers`）：`-c` 和 `--voice` 走的是桌面找/指/拍流程。要跑它们必须**先把柜子移走、重新检查工作区**（`docs/demo.md` 第 1 节「备选：桌面找、指、拍」的前置），不能接在抽屉演示后面直接跑——柜子还在原位时桌面模式的臂会撞到它。

**通过标准**：颜色识别路径先通，再开语音；唤醒/降级按 `docs/demo.md` 第 2 节故障表。
**失败**：ASR 断网 → `--text`；误唤醒 → `--voice --wake 小臂` 或 `--ptt`；大模型连不上 → 换 base_url/模型，或直接不用 assistant，用 `drawers run` 走固定轨迹；全挂 → 播仿真录像讲解。
**出处**：`docs/demo.md` 第 2 节故障表、第 1 节启动命令；`src/ddc/assistant.py` 的 `build_agent`。

## 13. 录现场备份视频

三格各录一段完整整链（横屏、能同时看到抽屉和交接区），再加一段「自检 + 标定」过程。存到 U 盘 `backup/`，文件名带格子编号和日期。
**通过标准**：本机可播放、文件大小非 0、已复制到 U 盘，并且随便挑一段在另一台设备上打开过。
**失败**：没录上/文件损坏 → 当场重录一段 30 秒的空载开关即可，不用重跑整链；U 盘没空间 → 换一个存储介质（另一只 U 盘、手机或笔记本本地盘）；需要删除已有文件时另外确认，不默认删；实在录不了 → 记下「无现场录像」，演示只能靠讲解和仿真录像。
**出处**：`docs/demo.md` 第 2 节末（全部不行时播仿真录像）。

## 14. 12-06 / 12-07 每日开赛前 30 分钟

1. 加载环境并自检：`set -a; . ~/ddc.env; set +a` → `python3 -m ddc.selfcheck --only board,imports,can,arm,cameras,audio`（`board`/`imports`/`can`/`arm`/`cameras` 必须 PASS，`audio` 允许 SKIP/FAIL）；
2. **先确认起始状态**：三格全部闭合、夹爪里没有东西、臂在 `ready`、手边能立刻急停；
3. 再各跑一次 `python3 -m ddc.drawers run r1c1 open --backend real --confirm-start` 和 `… close …`，每条之前重复第 2 步的三项确认；
4. 确认备份视频与 U 盘在身上。

**失败**：自检有 FAIL → 先修该项（第 3 步的表）；起始状态对不上 → 先人工复位，复位不了当天不开放真机；开合失败 → 停，人工确认抽屉位置和夹爪状态，连续两次失败当天不跑该格。任何一项修不好就只做讲解 + 仿真录像，并在记录里写明原因。
**出处**：`docs/demo.md` 第 3 节第 1、5 步；`docs/drawers.md`「真机放行条件」第 2 条。

> 本清单中带「仿真假设」「仿真估计」字样的数值都不是实测，现场以 `measure.md` 的实测为准。
