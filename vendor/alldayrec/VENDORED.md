# alldayrec（硬分叉）

- 来源：`github.com/suyiiyii/alldayrec`，`origin/main` 的提交 `ecd46ac4638954d8524222c3be9d53135934446e`（2026-12-02 23:29 +0800，"[fix][Server] Send late windows to the engine only with their own speech (#454)"）。
- 导出：2026-12-03，`git archive ecd46ac4 server LICENSE | tar -x -C vendor/alldayrec`。只导出已提交的内容，没有复制工作区。
- 许可：MIT，见同目录 `LICENSE`。
- **这是硬分叉，不回同步上游。** 上游以后的修改不会自动进来，这里的修改也不会回到上游。

## 用途

DDC 2026 量子算力赛道（数耀量生 Metis）的对照实验：`src/ddc/qubo/compare.py` 按文件路径单独加载 `server/alldayrec/speakers.py`（只依赖 `re` 和 `numpy`），用里面的贪心 `cluster()` 做基线，不导入 `alldayrec` 包，也不启动 server。alldayrec 的依赖没有并进 ddc2026 的 `pyproject.toml`。

## 改动记录

- （暂无）分叉出来的代码和来源提交逐字节一致。之后改了哪里，在这里加一行：日期、文件、改了什么、为什么。

仓库侧配套改动：ddc2026 的 `.gitignore` 原来忽略整个 `vendor/`（那里放离线 wheel）。现在改成 `/vendor/*` 加 `!/vendor/alldayrec/`，只把这个目录纳入版本控制。
