# `--scene real` 素材

每个物品一个目录，来源、许可、署名和修改写在各自的 `SOURCE.md`。外观网格只给相机看（不参与碰撞），碰撞用 `collision_*.obj`（凸分解）或 `src/ddc/sim/scene.py` 里沿用的 primitive 代理（geom group 3，相机不渲染）。

重建：`uv sync --extra sim --extra assets` 后 `uv run python assets/sim/real/build.py <下载目录>`，下载清单见 `build.py` 开头。这些库只在重建素材时需要，运行时 MuJoCo 直接读 OBJ / PNG。
