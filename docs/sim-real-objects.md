# 仿真真实物品场景（`--scene real`）

```bash
uv run python -m ddc.assistant --backend sim --scene real --perception vlm -c "把红色电工胶带递给我"
```

`default`（色块）和 `tools`（primitive 拼的 11-27 工具）不变。`real` 放 9 件物品，外观用网上的真实模型或自建网格，碰撞用凸分解或沿用 `tools` 的 primitive 代理（geom group 3，相机看不到）。素材、许可和修改见 `assets/sim/real/<物品>/SOURCE.md`，合计约 3.7 MB。乱桌面场景 `--scene clutter` 见 `docs/sim-clutter.md`。

| 物品 | 外观来源 | 许可 | 碰撞 |
|---|---|---|---|
| 黄柄尖嘴钳 `needle_nose_pliers` | Sketchfab「Punttang」（BVH-Techniek，经 Objaverse），手柄改黄、缩放到 165×55×18 mm | CC BY 4.0 | CoACD 12 块 |
| 蓝柄斜口钳 `diagonal_cutters` | Sketchfab「Zijkniptang」（BVH-Techniek，经 Objaverse），缩放到 160×55×18 mm | CC BY 4.0 | CoACD 12 块 |
| 剪刀 `scissors` | YCB 037_scissors 扫描，原尺寸 | CC BY 4.0 | CoACD 16 块 |
| 十字螺丝刀 `phillips_screwdriver` | YCB 043_phillips_screwdriver 扫描，原尺寸 | CC BY 4.0 | CoACD 5 块 |
| 红 / 黑电工胶带 | 自建光滑环 + 浅色芯 | 自建 | `_tape` 箱体环 |
| 焊锡丝卷 | 自建：半透明凸缘、条纹卷料、通用标签 | 自建 | `_solder_spool` |
| 镊子 | 自建收尖双片 | 自建 | `_tweezers` |
| RDK X5 包装盒 | 自建贴图盒（按会场照片近似） | 自建 | 单箱体 |

## 2026-12-05 仿真验证（MBA，MuJoCo 3.17.0，qwen4-max，`DDC_VLM_COORDS=norm1000`）

- 俯拍扫描（`SCAN_QUERY`，约 10–11 s）：剪刀、螺丝刀、蓝柄钳、黄柄钳、黑 / 红胶带叫对；RDK 盒叫成 black box；焊锡丝卷叫成 white / blue tape roll；镊子叫成 thin pin / metal tool，一次 assistant「桌上有什么」里漏掉。
- 每件 `Skills.find(中文名) → grasp(位置, 宽度, 朝向)`（与 agent 的 pick 同一调用）各一次：

| 物品 | 识别 | 结果 | 原因 |
|---|---|---|---|
| 蓝柄斜口钳 | 对 | 抓起 107.7 mm | |
| 螺丝刀 | 对 | 抓起 93.9 mm | 目标点偏向手柄 58 mm，手柄处仍夹住 |
| 红胶带 / 黑胶带 | 对 | 抓起 108.7 / 109.0 mm | |
| 焊锡丝卷 | 对（按中文名查） | 抓起 103.4 mm | |
| 黄柄尖嘴钳 | 对 | 没抓住 | 目标点取俯视轮廓中心，落在两手柄之间的空隙，两指合拢到 0；真值试验同样：中心 0/1，往钳口 10 / 20 mm 各 1/1 |
| 剪刀 | 对 | 拒绝 | 轮廓短边 84–86 mm（指环处）超过 80 mm 开口；assistant 跑「把剪刀递给我」同样两次失败后让用户合拢剪刀 |
| RDK X5 盒 | 对 | 拒绝 | 短边 85 mm 超过 80 mm |
| 镊子 | 错（框到了黄柄尖嘴钳） | 没抓住 | 识别错；且 3 mm 厚，指尖最低 5 mm，真值目标两次都抓不起 |

单次试验，不是成功率。
