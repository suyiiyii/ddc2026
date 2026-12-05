# 统一回归基准（`python -m ddc.bench`）

固定场景 + 一串用户话，在仿真里真跑 Agent（真实大模型），每句话用**仿真真值**判定成败，记耗时、对话模型轮数、工具调用次数和失败原因，改代码前后各跑一次对比。

评测可以读仿真真值（`SimWorld.object_pose`），应用代码不行（团队用语「仿真只模拟硬件」）。

## 跑法

```bash
uv sync --extra sim
set -a; . ~/code/ddc-ops/secrets.env; set +a
export DDC_LLM_BASE_URL=$DDC_LLM_OPENAI_BASE_URL DDC_VLM_BASE_URL=$DDC_LLM_OPENAI_BASE_URL \
       DDC_VLM_API_KEY=$DDC_LLM_API_KEY DDC_VLM_MODEL=qwen4-max DDC_VLM_COORDS=norm1000

uv run python -m ddc.bench                                    # bench/scenarios/ 下全部场景
uv run python -m ddc.bench --only real-owner --repeat 3       # 只跑一个场景，重复 3 次（每次重建场景）
uv run python -m ddc.bench --compare bench/results/<旧>.json [更多旧 json]  # 跑完打印前后对比；分场景跑的多个旧结果可一起给
```

输出：终端表格（每句：成功次数 / 次数、平均耗时、对话轮数、工具次数、第一条失败原因）和 `bench/results/<时间>-<git sha>.json`（不进 git；每跑完一个场景就写一次，中途被杀也留下已跑完的）。每次场景运行另有 `runs/<时间>/`，用 `python -m ddc.trace runs/<时间> u002` 看某句话的完整时间线。

## 场景文件

`bench/scenarios/<名字>.json`，`--only` 用文件名：

```json
{
 "scene": "real", "seed": null, "perception": "world",
 "utterances": [
  {"text": "把红色胶带拿过来给我。", "checks": [{"in": "user", "obj": "red_tape"}]}
 ]
}
```

- `scene` / `seed` / `perception` 同 `ddc.assistant` 的 `--scene` / `--seed` / `--perception`；同一场景的句子在同一会话里按顺序跑。
- 每句话**都要**：没有异常、手里没东西、机械臂回到 park。另加的检查（物体名是仿真 body 名，见 `src/ddc/sim/scene.py`）：
  - `{"in": "user", "obj": X}`：X 的中心在区域里。区域是底座坐标系的方框，定义在 `src/ddc/bench.py` 的 `REGIONS`：`user`（Agent 的用户区，x 0.305–0.425、y ±0.16），`user_top_right`（「我的右上角」，x 0.305–0.375、y 0.05–0.16）。底座 +x 朝人、+y 是人的右手边。
  - `{"away": X, "from": [Y, Z], "min": 0.08}`：X 离每个 Y、Z 的中心都至少 `min` 米。
  - `{"line": [A, B, C, ...], "tol": 0.02, "gap": 0.04}`：至少 3 个物体排成一条线（离拟合直线不超过 `tol`），两两相距至少 `gap`。

## 首批场景

| 场景 | 内容 |
|---|---|
| `real-owner` | 主人 2026-12-05 在 8080 说的 6 句（run `20261205-213942`），`--scene real` |
| `default-blocks` | 递红色方块 → 放到我的右上角 → 整理好桌面一字排开 |
| `clutter-7` / `clutter-2` | 乱桌 seed 7 / 2 各「把 X 拿给我」3 句，X 是上面没压东西、在可达环内的物体 |

`user` 区域按 main `01a37e5` 的 Agent 常量换算；用户区的定义改了要同步改 `REGIONS`。
