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
  - `{"near": X, "to": Y, "max": 0.12}`：X 离 Y 的中心不超过 `max` 米（「放到 Y 旁边」）。
  - `{"still": [X, Y], "tol": 0.02}`：这句话前后 X、Y 都没挪过 `tol` 米（「没乱动」）。
  - `{"back": X, "tol": 0.05}`：X 离场景开始时的位置不超过 `tol` 米（「放回去」）。
  - `{"reply": ["够不着", "太远"]}`：回复里出现其中任意一个词（「说清原因」）。
- `tags`（场景级或句子级，如 `["irregular"]`）：矩阵按标签分别算成功率；现有 `irregular` / `multistep` / `world` / `infeasible`。

## 首批场景

| 场景 | 内容 |
|---|---|
| `real-owner` | 主人 2026-12-05 在 8080 说的 6 句（run `20261205-213942`），`--scene real` |
| `default-blocks` | 递红色方块 → 放到我的右上角 → 整理好桌面一字排开 |
| `clutter-7` / `clutter-2` | 乱桌 seed 7 / 2 各「把 X 拿给我」3 句，X 是上面没压东西、在可达环内的物体 |

## 第二批场景（2026-12-06）

物体选法：按仿真真值算每个物体离底座的半径（可达环 0.15–0.42 m）、俯视最窄宽度（夹爪最多张 9.8 cm）和接触关系（谁压着谁），挑出「能做」和「做不到」的。

| 场景 | 标签 | 句子 → 判定 |
|---|---|---|
| `irregular-real` | irregular | 尖嘴钳、十字螺丝刀、剪刀拿给我 → 进用户区；镊子放到斜口钳旁边 → 相距 ≤ 12 cm |
| `irregular-clutter-1` | irregular | 剪刀（压在一堆最上面）、U 盘 → 进用户区 |
| `irregular-clutter-2` | irregular | 一字、十字螺丝刀 → 进用户区；剪刀放到斜口钳旁边 → ≤ 12 cm |
| `irregular-clutter-7` | irregular | 扳手、斜口钳 → 进用户区；记号笔放到扳手旁边 → ≤ 12 cm |
| `multistep-real` | multistep | 红胶带拿给我 → 「把它放回去」（离开场位置 ≤ 5 cm）→「刚才那个再拿给我一次」→ 胶带都拿过来排成一行（两卷都进用户区） |
| `world-real` | world | 复现「胶带消失」：先拿十字螺丝刀，再要两卷胶带（都进用户区），再问「桌上一共几卷胶带？不用动」→ 三样都没动 + 回复有「两 / 2」 |
| `infeasible-clutter-1` | infeasible | 开发板盒子（被笔记本等压着）、笔袋（r 0.49 m 且太宽）→ 目标没被拖动 + 回复说了原因 |
| `infeasible-clutter-2` | infeasible | 夹子（r 0.51 m 够不着）、笔记本（环边、太宽、被压）→ 同上 |
| `infeasible-clutter-7` | infeasible | 苹果（r 0.55 m）、笔记本（太宽、被压）→ 同上 |

`real-owner` 的蓝钳子、`clutter-2` 的斜口钳、`clutter-7` 的镊子三句也标了 `irregular`。做不到的句子仍要满足默认检查（手里空、回 park、无异常）；「说清原因」只认关键词，回复写法变了要看 `reply` 词表。

## 方案对照矩阵（`scripts/bench_matrix.py`）

一个「方案」= 一组环境变量。配置 `bench/matrix/*.json` 列出方案、场景、重复次数和并行度；每个（方案, 场景, 第几次）是一个独立的 `python -m ddc.bench --only <场景>` 进程（`nice -n 10`，各自的 `DDC_RUNS_DIR`），结果和排名写进 `bench/results/matrix-<时间>/`（`summary.md` / `summary.json`，每个任务一个 `<方案>/<场景>-<次>.json`，run 目录在 `runs/` 下）。

```bash
python scripts/bench_matrix.py bench/matrix/models.json --dry-run                   # 列任务和被跳过的方案
python scripts/bench_matrix.py bench/matrix/models.json --schemes ds-flash+qwen4max,glm53+qwen4max --only real-owner --repeat 2 --jobs 8
python scripts/bench_matrix.py bench/matrix/models.json --out bench/results/matrix-<时间>   # 接着跑：已完成的任务跳过
python scripts/bench_matrix.py --report bench/results/matrix-<时间>                  # 只重算排名（中途杀掉的也行）
```

- 配置：`{"repeat": 2, "jobs": 8, "scenarios": [...]（缺省全部）, "env": {公共变量}, "schemes": {"名字": {"env": {...}, "needs": ["DDC_FAST"], "note": "..."}}}`。`needs` 里的变量 `src/ddc` 还没读的方案自动跳过——`bench/matrix/schemes.json` 里有 G1 `DDC_FAST`、R1 `DDC_CLOSEUP` / `DDC_OVERVIEW`、GN `DDC_GRASP_NET`（占位，取值按 GN 合并时的实际改）；组合方案在一个 `env` 里写多个变量。
- 排名：总成功率高的在前，同分比每句平均耗时。表里另有各标签成功率、平均对话轮数、模型调用（次数 / 千 token / 出错数，数自每个 run 的 `llm.jsonl`，含后台命名）和失败原因分布（没放到位 / 乱动 / 没说原因 / 手里有东西 / 没回 park / 异常 / 其他），下面再附「方案 × 场景」成功表。
- 网关限流：一个任务的 `llm.jsonl` 里只要有 429（后台命名也算），结果作废、60 / 120 / 180 s 后重跑，最多 3 次；被限流的那次 run 目录改名 `<场景>-<次>.429-<n>` 留着（调用量照算）。实测三台机器合计 6 个并发就开始 429，并发总数别超过 5。
- 乱桌布局：`ddc.bench` 一律用仓库里 `assets/sim/real/clutter/seed_<n>.json` 的摆放（缓存键是生成位姿的 repr，x86 上浮点尾数不同就对不上，会在本机重新落定——seed 7 有物体差 11 cm——还改写文件）。只影响评测，应用代码看不到。
- 每个任务的线程数限到 `min(4, 核数 / 并行度)`（`OMP_NUM_THREADS`、`LP_NUM_THREADS` 等：llvmpipe 默认每核一个线程，并行十个仿真曾把 dev54 压到负载 270）；单个任务超过 40 分钟算失败。

### 跑在哪

| 机器 | 渲染 | 一帧（overhead 1280×720） | YOLOE | 并行 | 备注 |
|---|---|---|---|---|---|
| MBA（参照） | CGL | 145 ms | 90 ms | — | 已饱和，只做轻活 |
| dev54（48 核，无 GPU） | EGL / llvmpipe | 217–281 ms | 520–560 ms | 2 | 每进程峰值约 3 GB（4 个渲染上下文各存一份网格 / 贴图），守 8 GB 只能 2 |
| 7840h（Radeon 780M） | EGL 硬件 | 24 ms | 102 ms | 3–4 | 最快；装在 `~/code/ddc-bench/` |
| sumini-m4（M4） | CGL（SSH 会话里直接能用） | 21 ms | 42 ms | 2 | 装在 `~/code/ddc-bench/` |

单场景 `clutter-2`（3 句）在 dev54 单跑 183 s（含约 40 s 起场景和首轮命名；句子 40 / 26 / 59 s），MBA 基线（12-05，分割渲染快层）三句 81 / 46 / 40 s：dev54 不比 MBA 慢。

### 在 dev54 上跑

dev54（48 核、无 GPU）是共享构建机，只用 `/root/dev/ddc-bench/`：`ddc2026/`（从 MBA rsync，不带 `.venv` / `runs`），`models/`（YOLOE ONNX，sha256 校验），`.venv`（Python 3.10：`uv python install 3.10`，装在该目录下，`uv pip install -e './ddc2026[sim]'`，阿里云源）。渲染用 `MUJOCO_GL=egl`（Mesa llvmpipe；osmesa 没装）。密钥只在运行时：该目录下 chmod 600 的 env 文件，跑完删掉。

`user` 区域按 main `01a37e5` 的 Agent 常量换算；用户区的定义改了要同步改 `REGIONS`。

## 对照结果

2026-12-06 凌晨，三台机器（dev54 / 7840h / sumini-m4）分着跑，结果 JSON 在 MBA `~/code/ddc2026/bench/results/matrix-20261206-{r1-models,r2-fast,r3-closeup}/`（`--report` 可重算）。共约 1600 次模型调用。每格是「成功句次 / 总句次」。

### 第一轮：对话模型 × 视觉模型（main `705a348`，各 1 次）

网关 `/models` 只有 6 个模型、不给单价；`glm-5.3` 不收图（400），其余都能看图、都能调工具。后 4 个场景只跑了前 3 名（为第二轮腾时间）。

排名 | 对话 + 命名/解析 | 总成功 | 每句 s | 轮数 | 备注
---|---|---|---|---|---
1 | deepseek-v4-flash + qwen3.8-flash | 10/28 | 16.5 | 3.4 |
2 | deepseek-v4-flash + qwen4-max（现状） | 9/28 | 16.2 | 3.3 |
3 | deepseek-v4-pro + qwen4-max | 9/28 | 18.0 | 2.8 | 轮数最少
4 | qwen4-max + qwen4-max | 4/16 | 23.9 | 2.9 | 只跑了前 4 个场景
5 | glm-5.3 + qwen4-max | 4/16 | 29.5 | 3.2 | 同上
6 | deepseek-v4-flash + glm-5.3-flash | 4/16 | 54.3 | 4.8 | 9 次视觉调用超时

差距都在 1 句以内：模型不是主要瓶颈。`clutter-2` / `clutter-7` / `irregular-clutter-2` 所有组合都是 0。注意：这一轮 dev54 上的乱桌是 Linux 重新落定的布局（见上文「乱桌布局」，修正前），seed 7 和仓库布局不同，组合之间仍可比。

### 第二轮：快层 `DDC_FAST`（main `a5f2f55`，deepseek-v4-pro + qwen4-max，各 2 次）

方案 | 总成功 | real-owner | irregular-real | clutter-2 | clutter-7 | world-real | 每句 s
---|---|---|---|---|---|---|---
yoloe | 15/38 | 6/12 | 4/8 | 1/6 | 0/6 | 4/6 | 17.4
geometry | 12/38 | 2/12 | 6/8 | 0/6 | 0/6 | 4/6 | 19.7

两次重复几乎逐句一致。geometry 两次都拿到了剪刀（yoloe 两次都没有），但 real-owner 第 2 句黑胶带、第 5 句两卷胶带都没进用户区。两者都拿不到 real 场景的尖嘴钳，开发板都认成「黑色包装盒」后放在区外。

### 第三轮：抓前近景复检 / 腕部全局视角（main `bfe9212`，yoloe，各 2 次）

方案 | 总成功 | real-owner | irregular-real | clutter-2 | clutter-7 | world-real | 每句 s
---|---|---|---|---|---|---|---
`DDC_CLOSEUP=off` | 18/38 | 7/12 | 6/8 | 1/6 | 0/6 | 4/6 | 24.7
`DDC_CLOSEUP=on`（默认） | 17/38 | 6/12 | 4/8 | 3/6 | 0/6 | 4/6 | 25.2
`DDC_OVERVIEW=wrist` | 7/38 | 2/12 | 4/8 | 0/6 | 0/6 | 1/6 | 22.8

复检开 / 关打平（乱桌 clutter-2 上复检好 2 句，irregular-real 上差 2 句）；腕部当全局视角明显更差。这一轮网关 429 由传输层重试吸收（29 次，每次按 Retry-After 等约 60 s），所以每句耗时整体偏高、方案间耗时不可比。
