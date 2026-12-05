# phillips_screwdriver

- 来源：YCB Object and Model Set，物品 `043_phillips_screwdriver`，Google 16k 扫描网格 https://ycb-benchmarks.s3.amazonaws.com/data/google/043_phillips_screwdriver_google_16k.tgz
- 许可：CC BY 4.0（AWS Open Data Registry「YCB Benchmarks」页标注；ycbbenchmarks.com 2026-12-05 打不开，未在官网二次核对）
- 署名：B. Calli, A. Walsman, A. Singh, S. Srinivasa, P. Abbeel, A. M. Dollar, "Benchmarking in Manipulation Research: The YCB Object and Model Set and Benchmarking Protocols", IEEE RAM 2015. Modified.
- 类型：真实物品三维扫描，**真实尺寸，未缩放**（216 × 34 × 34 mm）
- 修改（`build.py`）：主成分对齐（长轴 +x、宽端朝 -x、薄轴 +z），包围盒居中；坐标保留 5 位小数重写为 OBJ（16384 面未减面，原包已是减面版）；贴图 4096² 缩到 1024² PNG；CoACD（threshold 0.04，seed 1）凸分解成 `collision_*.obj` 作碰撞体。
- 质量：98 g（估值，未称重）
