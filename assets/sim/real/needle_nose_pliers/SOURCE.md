# needle_nose_pliers

- 来源：Sketchfab「Punttang」，作者 BVH-Techniek（bvhtechniek），https://sketchfab.com/3d-models/punttang-0c200a38985140589da0ebcb99426eaf
- 取得途径：Objaverse 1.0（Hugging Face `allenai/objaverse`，`glbs/000-080/0c200a38985140589da0ebcb99426eaf.glb`），LVIS 类别 `pliers`
- 许可：CC BY 4.0（https://creativecommons.org/licenses/by/4.0/），Sketchfab API 2026-12-05 核对
- 署名：「Punttang」by BVH-Techniek, licensed under CC BY 4.0. Modified.
- 类型：建模件（非扫描）
- 修改（`build.py`）：按材质颜色拆成 `handle.obj` / `metal.obj`，手柄颜色在仿真里改为 黄色（11-27 工具台实物是黄柄，原模型蓝柄）；主成分对齐（长轴 +x、钳口朝 +x、厚度 +z），包围盒居中；**非等比缩放**到 `dimensions.py` 的 165 × 55 × 18 mm；fast-simplification 二次误差减面到约 6000 面；CoACD（threshold 0.04，seed 1）凸分解成 `collision_*.obj` 作碰撞体，外观网格不参与碰撞。
- 质量：160 g（沿用 `--scene tools` 估值）
