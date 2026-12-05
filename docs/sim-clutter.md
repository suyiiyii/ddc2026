# 仿真乱桌面（`--scene clutter`）

```bash
uv run python -m ddc.assistant --backend sim --scene clutter --perception vlm -c "桌上有什么"
uv run python -m ddc.assistant --backend sim --scene clutter --seed 2 --table wood ...   # 换一种乱法 / 木色桌面
uv run python -m ddc.console --scene clutter                                             # 控制台同样有 --seed / --table
```

`default` / `tools` / `real` 不变（桌面默认仍是木色，`--table black` 可改成会场黑色）。`clutter` 默认黑色桌面，放 26 件物品：`real` 的 9 件工具 + 17 件日常物品，刻意叠放、倚靠、挤成堆，约 40 % 的物品落在机械臂够不着的地方（顶视抓取环 0.15–0.42 m 以外，或压在堆顶太高）。

## 物品

素材、许可、署名、修改见 `assets/sim/real/<物品>/SOURCE.md`；全部素材 17.8 MiB（上限 30 MiB，`tests/test_sim_real_scene.py` 检查）。

| 物品 | 来源 | 许可 |
|---|---|---|
| 马克杯 `mug`、白板笔 `marker`、一字螺丝刀 `flat_screwdriver`、活动扳手 `adjustable_wrench`、果冻盒 `gelatin_box`、午餐肉罐头 `potted_meat_can`、香蕉 `banana`、苹果 `apple`、魔方 `rubiks_cube`、弹簧夹 `medium_clamp`、砂糖盒 `sugar_box` | YCB google_16k 扫描，真实尺寸 | CC BY 4.0 |
| U 盘 `usb_stick`、有线鼠标 `mouse`、绿胶带 `green_tape`、笔袋 `pencil_case` | Google Scanned Objects（Gazebo Fuel），真实尺寸 | CC BY 4.0 |
| A5 笔记本 `notebook`、USB 数据线 `usb_cable` | 自建（`build.py`） | 随仓库 |

扫描件减面到 3000–8000 面，UV 按原网格最近点插值保留贴图；碰撞用 CoACD 凸分解（1–8 块）。数据线是**刚体**（沿 S 形曲线的一串细箱体），不会弯折贴合。

## 怎么乱起来的（`src/ddc/sim/scene.py`）

1. `_spawn(seed)`：底座类（笔记本、砂糖盒、笔袋、果冻盒、RDK 盒）先放，其余随机顺序；约 55 % 的物品落点取在已放物品上方（叠放），长条物品一半概率抬头 15–35°（倒下时斜靠在别的东西上），罐 / 杯 / 盒 / 胶带 35 % 概率侧放；每件的起始高度高于它脚下所有已放物品，开局不穿模。落点 70 % 在抓取环内，30 % 在整个可见桌面；离底座 0.2 m 以内和就绪位夹爪正下方不放。
2. `_settle`：带大阻尼下落（防止高速砸进别的网格里卡住），掉下桌或落在机械臂上的物品重新放回空处；然后关掉阻尼，每秒都从零速度、无热启动开始（与从缓存加载时完全一样）继续跑，直到整整一秒没有物品移动超过 1 mm / 0.5°。
3. 结果缓存到 `assets/sim/real/clutter/seed_<seed>.json`（键是出生位姿的哈希，物品或算法变了会自动重算并覆盖）。仓库里提交了 seed 7（默认）、1、2，其他种子第一次运行时现算并写入（`.gitignore` 已忽略）。
4. 运行时 `SceneConfig(pile_contacts=True)`：物品之间带滚动摩擦（condim 6）和更硬的接触（solref 5 ms）。不加时胶带卷侧立会一直滚、斜靠的盒子 2 s 滑 7 mm。

## 2026-12-05 验证（MBA，MuJoCo 3.17.0）

- 启动：`open_rig("sim", scene="clutter")` 有缓存 1.2 s；无缓存（新种子）现算 6–14 s。
- 静置（`tests/test_sim_clutter_scene.py`，seed 7）：加载后 2 s 内最大位移 1.3 mm、最大转角 5.7°（白板笔在斜面上轻微摆动）、末速度 < 1 mm/s，最深穿透 0.4 mm，10 件物品只靠在别的物品上（不碰桌面），机械臂不碰任何物品；回 park 位不碰任何物品（seed 7 / 1 / 2）。seed 1 里数据线和绿胶带有 2.4 mm 穿透（刚性细箱体压在胶带上），seed 2 最深 0.3 mm。
- qwen4-max 俯拍扫描（`Skills.scan()`，`DDC_VLM_COORDS=norm1000`）：seed 7 / 1 / 2 各返回 18 / 14 / 18 个框（共 26 件），16–24 s 一次；大类叫对的约 11 / 10 / 12 个（人工按标签对照画面，非自动比对）。常漏：镊子、黑 / 红胶带之一、数据线、弹簧夹；常叫错：鼠标→计算器 / 球鞋 / 头盔，魔方→海绵 / 盒子，RDK 盒→工具箱 / 书，U 盘→橡皮。
- 抓取（现有 `Skills.find(中文名) → grasp(位置, 宽度, 朝向)`，候选 = 在抓取环内、上面没压东西、短边 ≤ 8.8 cm）：seed 7 五件 0 / 5，seed 2 五件 0 / 5 抓对（另有 2 次 grasp 返回成功但夹起的是别的东西）。失败原因：
  - VLM 框到了另一件物品（瞄准点偏 14–40 cm），在堆里最常见；
  - 堆顶物品太高，顶视抓取 IK 无解（`NO_SOLUTION`，`Workspace` 写明顶视 TCP 最高约 0.16–0.19 m）；
  - 斜放 / 侧立的胶带、焊锡丝卷瞄准准确（13–27 mm）也没夹住。

单次试验，不是成功率。
