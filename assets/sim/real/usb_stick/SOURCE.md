# usb_stick

- 物品：U 盘（Kingston 64GB）（`--scene clutter`）
- 来源：Google Scanned Objects，模型 `Kingston_DT4000MR_G2_Management_Ready_USB_64GB`，Gazebo Fuel https://fuel.gazebosim.org/1.0/GoogleResearch/models/Kingston_DT4000MR_G2_Management_Ready_USB_64GB
- 许可：CC BY 4.0（Fuel 模型页 license_name「Creative Commons Attribution 4.0 International」，2026-12-05 经 Fuel API 核对）
- 署名：Google LLC; L. Downs, A. Francis, N. Koenig, B. Kinman, R. Hickman, K. Reymann, T. B. McHugh, V. Vanhoucke, "Google Scanned Objects: A High-Quality Dataset of 3D Scanned Household Items", ICRA 2022. Modified.
- 类型：真实物品三维扫描，**真实尺寸，未缩放**（包围盒 80 × 22 × 13 mm，原始朝向，z 向上）
- 修改（`build.py` 的 `scan()`）：包围盒居中；fast-simplification 减面到 3000 面，每个角点的 UV 取原网格最近点的插值；贴图 4096² 缩到 512² PNG；CoACD（threshold 0.05，seed 1）凸分解成 1 个 `collision_*.obj` 作碰撞体。
- 质量：10 g（估值，未称重）
