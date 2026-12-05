# Metis 特别奖原型：乱桌整理的物品-槽位分配

> 状态：原型（2026-12-06）。按 toby 的方案 A（ddc-ops `records/2026-12-05-2107-metis-compute-integration-plan.md`）实现。**还没有调用过真实的 Metis**：下面的结果都来自本地的精确枚举和本地模拟退火，Metis 客户端只用假 HTTP 服务器测过。还没接进 Agent，要等规划层（任务 P）合并以后再接。
> 另一份 `docs/quantum.md` 是赛前给 alldayrec 聚类写的 QUBO 草稿（`ddc.qubo`），本原型复用了其中的退火 `qubo.anneal` 和 0/1 检查 `qubo.bits_or_none`。

## 做什么

用户说「把工具整理到左边、日用品放右边，常用的放近一点」。世界模型里的物体（编号、名字、类别、位置、尺寸、能不能抓、够不够得着）加上一组离散候选槽位（位置、区域、能放多大、是否靠近用户），算出每件物品放哪个槽位。输出的是**摆放计划预览**，不移动任何东西。

代码在 `src/ddc/arrange.py`：

1. **经典预筛** `problem()`：不可抓、不可达、没有放得下的可达槽位的物品直接剔除，并写明原因（`skipped`）。剩下的物品里，槽位不可达或太小的组合也剔除。只有留下的「物品-槽位」组合才成为变量 `x[i,s]`。
2. **成本** `c[i,s]`（单位：米，≥ 0）= 移动距离 + 0.5（槽位不在该类别偏好的区域）+ 0.15（常用物品没放在靠近用户的槽位）。权重是 `W_ZONE`、`W_NEAR`。
3. **QUBO** `build_qubo()`：`f(x) = Σ c·x + P·Σ_i (Σ_s x[i,s] − 1)² + P·Σ_s Σ_{i<j} x[i,s]·x[j,s]`。
   - 一次项放对角线，二次项对称地在 `Q[k,l]` 和 `Q[l,k]` 各放一半。
   - 成本按 `scale` 取整。`P` 取偶数，所以「两件放同一槽」那一半 `P/2` 仍是整数；`P` 大于 `Σ_i max_s c[i,s]`，所以任何合法分配的能量都低于任何违反约束的状态（成本非负，违反一次至少多 `P`）。
   - 对合法的 x：`x @ Q @ x + offset` 等于取整后的成本（`offset = P × 物品数`）。
   - 范围检查：`Q` 的元素和转成整数 Ising 以后的 `J = 2·Q[k,l]`、`h = 2·行和`，都要在 ±8191 以内。不满足就降低 `scale`（成本分辨率变粗），并报告最大取整误差 `round_err_m`。变量数 1–999。
4. **求解器** `solve(p, solver)`：
   - `exact`：枚举所有合法分配，按原始成本取最小，作为基线（6 件 × 8 槽最多 20160 种）。
   - `sa`：本地模拟退火（`qubo.anneal`，2000 轮 × 8 次重启，固定种子）。
   - `metis`：HTTP 客户端，见下一节。
5. **独立校验** `check()`：不管哪个求解器返回的解，都重新检查每件物品恰好放一个槽位、每个槽位至多一件、每个组合都允许，再用**未取整的原始成本**重算 `cost`。违反约束的解标成 `valid: false`，不给成本，不使用。

## 怎么跑

```bash
uv sync --extra sim
uv run python scripts/arrange_demo.py --out /tmp/arrange_demo.png     # 仿真乱桌 seed 7：精确解 vs 本地 SA，加一张叠加图
uv run pytest -q tests/test_arrange.py                                # QUBO 构造、范围、约束校验、假服务器上的 Metis 客户端
```

示例的输入是仿真里物体的**真实位姿**，代替世界模型（属于评测用的捷径：应用代码要从世界模型拿物体，见「仿真只模拟硬件」）。脚本里挑了 8 件候选物品（4 件工具、4 件日用品），8 个槽位排成两行四列：图像左半边是「左」区，右半边是「右」区，靠近图像下方（用户那一侧，基座坐标 x = 0.34 那一行）的是「近」。能不能抓按物体包围盒的短边是否不超过 `MAX_GRASP_WIDTH` 粗略判断，够不够得着用 `Workspace.contains_xy`。

seed 7 的实测输出（MacBook Air，约 6 s，其中大部分时间在加载仿真）：

```
seed 7: 8 件候选 → 6 件 × 8 槽，40 个变量；剔除 {'G': '不可抓', 'H': '不可达'}
QUBO: |Q|max=464  Ising max=8056  (限 8191)  scale=94/m  P=464  取整误差≤0.52 cm
exact: cost 2.0952  A→S6 B→S1 C→S5 D→S2 E→S7 F→S8   0.03 s
sa:    cost 2.1026  A→S5 B→S1 C→S6 D→S2 E→S7 F→S8   1.4 s（能量只比精确解高 2，两件工具互换了槽位）
```

剔除的两件：马克杯（G）比夹爪开口宽，苹果（H）在够不着的地方。4 件工具都放进了左区，2 件日用品放进了右区，常用的螺丝刀（A）和马克笔（E）放在了靠近用户的槽位。叠加图上画了每件物品到槽位的箭头，槽位旁边带 `*` 的是「近」。

还没处理的：槽位有没有被其他物体占着（S2 正好压在胶带上），以及叠放物体先抓哪件。现在槽位是手工给的。

## 用真实 key 调 Metis（留给 toby / 主人）

**接口字段还没核对。** 端点来自 toby 的记录：`POST /v0/optimization-tasks` 提交，`GET /v0/optimization-tasks/{id}` 查状态，`GET /v0/optimization-tasks/{id}/result` 取结果（提交返回 202 只表示收到了任务）。下面这些是**假设的**，第一次真实调用之前，要对照 `https://metis.quantsparkle.cn/v3/api-docs` 改 `arrange.py` 里的 `_body` / `_status` / `_samples` / `_call`：

- 鉴权头：`Authorization: Bearer <key>`。
- 请求体：`{"backend": "sa" | "cim_fast", "model": {"type": "QUBO", "matrix": [[...]]}, "sample_number": 1}`（`sa` 不带 `sample_number`）。
- 状态字段 `status`：完成是 `SUCCEEDED` / `COMPLETED` / `DONE`，失败是 `FAILED` / `CANCELLED` / `REJECTED`。
- 结果：`{"solutions": [{"values": [0, 1, ...]}, ...]}`。如果返回的是 ±1 的 Ising 自旋，要在 `_samples` 里换成 `x = (1 + s) / 2`。

改完以后，先用 SA 后端核通（不耗 CIM 额度），再跑 CIM：

```bash
export METIS_API_KEY=...        # 只放环境变量；不要写进仓库、命令历史和日志
uv run python scripts/arrange_demo.py --solver metis-sa                   # Metis 上的经典 SA：不扣 CIM 额度
uv run python scripts/arrange_demo.py --solver metis-cim --samples 1      # CIM Fast：扣 1 次采样
```

- 客户端从 `METIS_API_KEY` 读 key，从 `METIS_BASE_URL` 读地址（默认是真实服务）。没有 key 时直接报错，不发请求。
- 提交前先在本地检查：Q 是对称整数方阵，维度 1–999，元素和 Ising 的取值范围都在 ±8191 以内。
- 整个过程（提交、轮询、取结果）共用一个截止时间（默认 600 s），每 2 s 轮询一次。
- 报错信息里只有 HTTP 状态码、任务状态和任务 ID，不带 key。
- Metis 返回的多个样本，各自做本地校验，取合法样本里原始成本最低的那个。输出里有 `task_id`、`returned`（返回了几个样本）和 `samples`（其中长度对、是 0/1 的有几个）。

**预计耗配额**（额度数字来自 toby 12-05 看到的控制台页面）：

| 后端 | 每次运行 | 额度 | 限速 |
|---|---|---|---|
| Metis SA | 不扣 CIM 额度 | 不限次数 | 每分钟 10 次提交，同时只执行 1 个任务，单个任务最长 5 分钟（不含排队） |
| CIM Fast | `--samples N` 次采样（默认 1；**平台默认是 10**，所以客户端总是显式传 `sample_number`） | 共 100 次采样 | Fast / Ultra 共用：每秒 1 次、每分钟 5 次 |
| CIM Ultra | 1 个任务 | 共 10 个任务 | 同上；客户端没有专门处理，留作复核和演示 |

扣额发生在远端校验通过以后，之后执行失败也不退。建议的顺序：Metis SA 跑 1 次 → CIM Fast `sample_number=1` 跑 1 次核通 → 冻结版本以后，少量重复几次做对照。每次都记下：输入（seed、槽位）、`task_id`、后端、额度前后、耗时、返回的样本和本地校验结果。

## 对外怎么说

- 只说「把物品-槽位分配写成 QUBO，调用 metis CIM 求解，本地独立校验约束」。**不说量子加速**，也不说具体是什么量子设备。
- 精确枚举是最优基线，本地 SA 和 Metis SA 都是经典对照。Metis 的解如果比精确解差、比本地 SA 慢，照实写。
- 这是摆放计划预览，不能说已经执行了整理。预先缓存的结果要标成「回放」，不能当成实时调用。
- 截图：控制台里的任务记录（任务 ID、时间、变量数、后端），加上本地终端里同一个 `task_id` 的校验输出。

## 未验证

- Metis 的真实请求格式、返回格式、排队时间和解的质量（见上一节的假设）。
- 平台的 QUBO 转 Ising 用什么缩放：这里按最保守的整数形式（×4）检查。
- 用世界模型（快层 + 慢层）的物体代替真值输入；槽位从空闲区域自动生成；真机上的抓放执行。
