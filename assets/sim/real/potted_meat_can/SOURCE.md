# potted_meat_can

- 物品：午餐肉罐头（SPAM 型）（`--scene clutter`）
- 来源：YCB Object and Model Set，物品 `010_potted_meat_can`，Google 16k 扫描网格 https://ycb-benchmarks.s3.amazonaws.com/data/google/010_potted_meat_can_google_16k.tgz
- 许可：CC BY 4.0（AWS Open Data Registry「YCB Benchmarks」页标注，同 `scissors/SOURCE.md`）
- 署名：B. Calli, A. Walsman, A. Singh, S. Srinivasa, P. Abbeel, A. M. Dollar, "Benchmarking in Manipulation Research: The YCB Object and Model Set and Benchmarking Protocols", IEEE RAM 2015. Modified.
- 类型：真实物品三维扫描，**真实尺寸，未缩放**（包围盒 102 × 60 × 84 mm，原始朝向，z 向上）
- 修改（`build.py` 的 `scan()`）：包围盒居中；fast-simplification 减面 16384 → 5000 面，每个角点的 UV 取原网格最近点的插值（贴图不错位）；贴图 4096² 缩到 1024² PNG；CoACD（threshold 0.05，seed 1）凸分解成 3 个 `collision_*.obj` 作碰撞体。
- 质量：370 g（估值，未称重）
