# 现场第一天（12-05）按序清单

时间：12-05 13:00 张江签到，15:30–18:00 领机（`SU-25` 总管转达）。当天要在现场完成「领机 → 固定 → 量尺 → 贴标 → 标定 → 示教 → 单格低速」。下面每一步都写了命令或操作、通过标准、失败怎么办、出处。

**总原则**

- 一次只放行一格：`r1c1` 空载通过 → `r1c1` 带方块通过 → `r1c2` → `r1c3` →（可选）`r2c3`。任何一步没通过，就不进入下一步，也不让观众伸手进工作区。
- 仿真里的点位、拉出量、补推量都不复制到真机（`docs/drawers.md`「真机放行条件」第 2 条）。
- 不确定就停：说「停下」、Ctrl+C 或按急停按钮；故障后人工确认抽屉/夹爪状态、复位到 `ready` 再重启（`docs/demo.md` 第 1 节末）。
- 所有仿真数字都是估计值，不是实测；实测结果填 `measure.md`。

## 0. 出发前一晚（12-04）

1. 按 `packing.md` 装箱并逐项打勾。
2. 手机里存一份 `onsite.html`（离线可读），PDF 打印件放在随身包，不要托运。
3. 确认代码 tag 已由 ddc lead 打好（`SU-353`/`SU-356` 负责），记下 tag 名写在这里：`____________`。

## 1. 领机点交

**操作**：按 ops `work/ddc-hackathon/2026-11-26-partner-devices-and-packing-list.md`「出发清单」逐项核对，登记序列号。

| 设备 | 必须点到的附件 |
|---|---|
| 松灵 PiPER-X | 两指夹爪、24 V 原配电源适配器、USB-CAN 适配器、航插线、4×M5 底座螺丝、扳手 |
| 地瓜 RDK S100P | 原配 DC 电源（12–20 V 圆口，外径 6 mm／内径 2.5 mm，随附 90 W）、系统镜像说明 |
| 奥比中光 Gemini 335 | USB 3 Type-C 数据线 |
| 备用 | RDK X5 8GB（若已获批）、Gemini 305（若已获批） |

**通过标准**：型号与数量对上、外观无磕碰、每个设备的序列号抄到纸上。
**失败**：缺件或型号不符，找选手服务登记，不要自己拿别的设备的线替代（尤其电源与 USB-CAN）。
**出处**：ops 出发清单「主链路优先核对」「RDK S100P 行前准备」；`docs/demo.md` 第 3 节第 1 步。

## 2. 工位布置（先摆，再上电）

**操作**

1. 确认桌板厚度、插座数量、排插是否允许使用（未获准就不用排插）。
2. 底座夹具装到桌板，机械臂底座固定死；相机支架（Gemini 335 俯拍）固定。
3. 柜子放在底座正前方，柜底与底座安装面同高、柜宽中线对齐底座中线、**闭合前板平面到底座安装面中心 380 mm**。
4. 先不上电，用手把每一格抽拉一遍，确认不脱胶、不卡死、行程末端有止挡。

**通过标准**：用力推柜体不横移、不掀起；四角不翘；380 mm 用钢尺量过并记入 `measure.md`。
**失败**：夹具夹不住或桌板太薄，先换夹具/垫板；柜子无法固定就用扎带或双面胶做临时限位，并在演示前重新量一遍。
**出处**：`docs/drawers.md`「真机放行条件」第 1 条；SU-123 的仿真假设（380 mm、柜宽中线、柜底同高，均为仿真放置假设，不是实物尺寸）。

## 3. 上电与自检

```bash
python3 -m ddc.selfcheck            # 只读，不会上使能
python3 -m ddc.selfcheck --only can,arm
```

**通过标准**：全部 PASS。
**失败**

| 现象 | 处理 |
|---|---|
| `can` FAIL | 重新插 USB-CAN，`sudo bash vendor/pyAgxArm/pyAgxArm/scripts/linux/can_activate.sh can0 1000000`，再测 |
| `arm` FAIL | 查 24 V 电源与航插，重新上电 |
| Python 版本 FAIL | 板端必须是 3.10，`vendor/` 里的 wheel 是 cp310 |

**同时记下**：`selfcheck` 打印的两台相机序列号 → `DDC_OVERHEAD_SERIAL`、`DDC_WRIST_SERIAL`；声卡编号 → `DDC_AUDIO_IN`、`DDC_AUDIO_OUT`；写进 `~/ddc.env`（`chmod 600`）。
**出处**：`docs/demo.md` 第 3 节第 1 步、第 4 节环境变量表。

## 4. 实物量尺（贴任何东西之前）

按 `measure.md` 顺序量。**最少先量这 5 项**，量完再决定要不要改拉片贴位：

1. 斜片把手的坡度、厚度、沿斜面长度、前伸量、下垂量；
2. 前板宽 × 高；
3. 抽屉实际可拉出行程；
4. 上下相邻格（含上一格下沿）的净空；
5. 夹爪实际最大开口 + 单格拉动所需最大力。

**通过标准**：每一项都填进 `measure.md` 的「实测」列，并签字/写时间。
**失败**：量不出来（被固定件挡住）就先松开重新摆，不要用仿真估值代替。
**出处**：`docs/sim-dimensions.md` 与 `src/ddc/sim/dimensions.py`（估计值来源）；`docs/drawers.md`「真机放行条件」第 1 条。

## 5. 贴 ArUco 与拉片（先只做 `r1c1`）

**操作**

1. 拿打印件先核对尺寸：ChArUco 一格量出来必须是 30.0 mm；ArUco 页上有 30 mm 与 100 mm 校验块，尺子量过再用。
2. 按 `onsite/pdf/aruco_tags_a4.pdf` 贴 `r1c1` 的码（字典 `DICT_5X5_100`，id 见 PDF 表头）；贴在斜片侧边与预留贴标区，不要盖住斜片自由边。
3. 按 `onsite/pdf/pull_tab_template_a4.pdf` 裁、折、贴拉片：座面贴在**前板中部**（水平居中线），座面上缘距前板顶约 23 mm、下缘距前板底约 1 mm（对应仿真 1–17 mm 区段）；竖鳍朝外，紫色面朝左右。
4. 胶带压实 30 s，手拉竖鳍 3 次确认不脱。

**通过标准**：竖鳍左右各 20 mm 内无遮挡；手拉不脱；拉片不与上一格抽屉下沿干涉（目视 1 mm 以上间隙）。
**失败**：粘不牢 → 换更宽的胶带或加扎带；位置偏 → 撕下重贴，**不要**靠夹爪去补偿（SU-117：横向成功区只有 0…+2 mm）。
**出处**：`docs/drawers.md`「SU-117：可移除拉片」；SU-112 方案 B（斜片侧边 10–12 mm 小码 + 短编号）；打印说明见三份 PDF 的第 1 页。

## 6. 手眼标定

```bash
python3 -m ddc.calibrate board --out calib/board_a4.png   # 仓库脚本生成，按 100% 打印
python3 -m ddc.calibrate overhead --backend real -n 20
python3 -m ddc.calibrate wrist    --backend real -n 20
```

**通过标准**：残差 < 3 mm / 1°，保留样本 ≥ 12/20；生成 `calib/handeye.json`。
**失败**：板子没进视野 → 移动名义位姿重来；样本不足 → 改用更大的板子距离或加俯角；残差过大 → 检查是否打印缩放（量 30 mm）。
**出处**：`docs/demo.md` 第 3 节第 3 步。

## 7. 示教点位

```bash
# 交接位必录，缺它真机拒绝交接
python3 -m ddc.poses record hand_over --backend real
python3 -m ddc.poses record ready --backend real
# 每格开关关键帧（首尾都必须是 ready）
python3 -m ddc.drawers add-key r1c1 open  --grip 0.03 --backend real
python3 -m ddc.drawers add-key r1c1 close --grip 0.03 --backend real
python3 -m ddc.poses list --backend real
python3 -m ddc.poses goto hand_over --backend real
```

**通过标准**：`calib/poses.json` 有 `hand_over`（和 `ready`）；`calib/drawers-taught.json` 有 `r1c1` 的 open/close；`goto` 逐个走一遍不碰柜体。
**失败**：`hand_over` 录不上 → 真机助手和 `poses goto hand_over` 都会拒绝，不带 `--drawers` 也一样；重录，不要用仿真默认值。
**出处**：`docs/demo.md` 第 3 节第 4 步；`docs/drawers.md`「软件入口」（真机只读 `calib/drawers-taught.json`）。

## 8. `r1c1` 空载、低速

```bash
python3 -m ddc.drawers run r1c1 open --backend real --confirm-start
python3 -m ddc.drawers run r1c1 close --backend real --confirm-start
```

**通过标准**：抽屉被拉到止挡附近（目视与手试一致），关合到底、无卡滞、无擦碰、腕部相机不碰前板；拉出量记进 `measure.md`。
**失败**：卡住或夹空 → 停，人工复位到 `ready`、确认抽屉状态，重示教该格；连续两次失败就跳过这一格，不要转去下一格。
**出处**：`docs/drawers.md`「软件入口」「真机放行条件」第 2 条。

## 9. `r1c1` 带方块整链

先放 30 mm 方块，再跑整链（开 → 取 → 交接 → 关），空载通过才做。

```bash
python3 -m ddc.drawers put r1c1 红色方块
python3 -m ddc.assistant --backend real --drawers --confirm-drawer-start --detector color --text
# 输入：把红色方块拿出来放到交接区
```

**通过标准**：方块离开抽屉、越过前壁、落在交接区（手能接到的位置），抽屉关回到底。
**失败**：夹不稳 → 只演示空载开关；交接点不合适 → 重录 `hand_over` 再来一次；关程碰方块 → 见 SU-119 的「抬高 35 mm 外侧入口」，本单不复制参数，按现场重示教。
**出处**：`docs/drawers.md`「SU-119」；`docs/demo.md` 第 1 节。

## 10. `r1c2`、`r1c3`

重复第 5（贴标/贴片）、7（示教）、8（空载）、9（带件）四步，每格独立示教，不复用 `r1c1` 轨迹。
**通过标准**：每格空载通过后才带件；三格全部关回。
**失败**：任一格失败就只用已通过的格子做演示，演示词按格数改。
**出处**：`docs/drawers.md`「软件入口」「真机放行条件」第 2 条；`docs/demo.md` 第 1 节演示表。

## 11. `r2c3`（可选加分，永远最后）

只在底排三格都通过、且还有 30 分钟以上时才做。先空载开合，再单件整链。
**跳过条件**：实测拉出峰值 > 122 mm、擦碰、夹不稳、时间不足（`docs/drawers.md`「可选加分：第二排右格 r2c3」）。

## 12. 语音与视觉大模型联调

```bash
python3 -m ddc.assistant --backend real --detector color -c "红色的方块在哪？指一下"
python3 -m ddc.assistant --backend real --voice --tts
```

**通过标准**：离线颜色识别路径先通；再开语音，唤醒/降级按 `docs/demo.md` 第 2 节故障表。
**失败**：ASR 断网 → `--text`；误唤醒 → `--voice --wake 小臂` 或 `--ptt`；全挂 → 播仿真录像讲解。

## 13. 录现场备份视频

三格各录一段完整整链（横屏、能同时看到抽屉和交接区），再加一段「自检 + 标定」过程。存到 U 盘 `backup/`，文件名带格子编号和日期。
**通过标准**：本机可播放、文件大小非 0、已复制到 U 盘。
**出处**：`docs/demo.md` 第 2 节末（全部不行时播仿真录像）。

## 14. 12-06 / 12-07 每日开赛前 30 分钟

1. `python3 -m ddc.selfcheck` 全 PASS；
2. `python3 -m ddc.drawers run r1c1 open/close --backend real --confirm-start` 各一次；
3. 确认三格闭合、夹爪空、臂在 `ready`；
4. 确认备份视频与 U 盘在身上。

**出处**：`docs/demo.md` 第 3 节第 1、5 步；`docs/drawers.md`「真机放行条件」第 2 条。

> 本清单中带「仿真假设」「仿真估计」字样的数值都不是实测，现场以 `measure.md` 的实测为准。
