# mouse

- 物品：白色有线鼠标（带一段卷起的线）（`--scene clutter`）
- 来源：Google Scanned Objects，模型 `Razer_Taipan_White_Ambidextrous_Gaming_Mouse`，Gazebo Fuel https://fuel.gazebosim.org/1.0/GoogleResearch/models/Razer_Taipan_White_Ambidextrous_Gaming_Mouse
- 许可：CC BY 4.0（Fuel 模型页 license_name「Creative Commons Attribution 4.0 International」，2026-12-05 经 Fuel API 核对）
- 署名：Google LLC; L. Downs, A. Francis, N. Koenig, B. Kinman, R. Hickman, K. Reymann, T. B. McHugh, V. Vanhoucke, "Google Scanned Objects: A High-Quality Dataset of 3D Scanned Household Items", ICRA 2022. Modified.
- 类型：真实物品三维扫描，**真实尺寸，未缩放**（包围盒 100 × 182 × 40 mm，原始朝向，z 向上）
- 修改（`build.py` 的 `scan()`）：包围盒居中；fast-simplification 减面到 8000 面，每个角点的 UV 取原网格最近点的插值；贴图 4096² 缩到 1024² PNG；CoACD（threshold 0.05，seed 1）凸分解成 8 个 `collision_*.obj` 作碰撞体。
- 质量：90 g（估值，未称重）
