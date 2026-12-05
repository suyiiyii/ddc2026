# medium_clamp

- 物品：中号弹簧夹（`--scene clutter`）
- 来源：YCB Object and Model Set，物品 `050_medium_clamp`，Google 16k 扫描网格 https://ycb-benchmarks.s3.amazonaws.com/data/google/050_medium_clamp_google_16k.tgz
- 许可：CC BY 4.0（AWS Open Data Registry「YCB Benchmarks」页标注，同 `scissors/SOURCE.md`）
- 署名：B. Calli, A. Walsman, A. Singh, S. Srinivasa, P. Abbeel, A. M. Dollar, "Benchmarking in Manipulation Research: The YCB Object and Model Set and Benchmarking Protocols", IEEE RAM 2015. Modified.
- 类型：真实物品三维扫描，**真实尺寸，未缩放**（包围盒 89 × 77 × 26 mm，原始朝向，z 向上）
- 修改（`build.py` 的 `scan()`）：包围盒居中；fast-simplification 减面 16384 → 4000 面，每个角点的 UV 取原网格最近点的插值（贴图不错位）；贴图 4096² 缩到 512² PNG；CoACD（threshold 0.05，seed 1）凸分解成 6 个 `collision_*.obj` 作碰撞体。
- 质量：59 g（估值，未称重）
