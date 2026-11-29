"""Generate the SU-148 acceptance tables offline: clutter_report.py OUT REPORT.md."""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from urllib.parse import quote


from ddc.sim.grasp_tools import TOOLS

MODELS = {"yolo": "YOLOE26s-seg-pf", "sol": "gpt-6.2-sol"}  # execution tie order
LABELS = {**{key:t.name for key,t in TOOLS.items()}, "sparse":"稀疏","medium":"中等","cluttered":"杂乱"}


def _index(path):
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not rows:
        raise ValueError(f"Empty cohort: {path}")
    indexed = {row["seed"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate seed in {path}")
    return indexed


def _cell(value):
    return str(value).replace("|", r"\|").replace("\n", " ").replace("\r", " ")


def _table(columns, rows):
    def line(values):
        return "| " + " | ".join(map(_cell, values)) + " |"
    return "\n".join([line(columns), line(["---"] * len(columns)), *(line(row) for row in rows)])


def _stats(rows, field):
    values = [r[field] for r in rows if r["correct"] and r[field] is not None]
    return f"{median(values):.2f} / {max(values):.2f}" if values else "—"


def _rank(rows, method):
    errors = [r[method]["error_mm"] for r in rows if r[method]["correct"]]
    return len(errors), -median(errors) if errors else -math.inf


def _selected_rows(entries, method):
    obs = [c[method] for c, _ in entries]
    n = len(obs)
    hits = sum(r["correct"] for r in obs)
    return [n, f"{hits}/{n}", _stats(obs, "error_mm"), _stats(obs, "angle_deg"),
            f"{sum(r['success'] for _, r in entries)}/{n}", f"{sum(bool(r['affected']) for _, r in entries)}/{n}"]


def _examples(failed):
    """Deterministic, distinct seeds. Prefer a new diagnosis, level and tool, in that order."""
    pool = list(failed)
    chosen = []
    while pool and len(chosen) < 3:
        def rank(r):
            return (*(all(r[k] != old[k] for old in chosen) for k in ("failure", "level", "target")), -r["seed"])
        pick = max(pool, key=rank)
        chosen.append(pick)
        pool.remove(pick)
    return chosen


def _mm(point):
    return ", ".join(f"{v * 1000:.1f}" for v in point)


def generate(out, report):
    comparisons = _index(out / "comparison.json")
    results = _index(out / "results.json")
    if comparisons.keys() != results.keys():
        raise ValueError("comparison.json and results.json cover different seeds")
    entries = []
    selection = _index(out.parent/'comparison.json') if (out/'sampling.json').exists() else comparisons
    method = max(MODELS, key=lambda m: _rank(selection.values(), m))
    for seed, c in comparisons.items():
        r = results[seed]
        if r["method"] != method or (r["level"], r["target"]) != (c["level"], c["target"]):
            raise ValueError(f"Seed {seed}: execution does not match the comparison cohort / selection rule")
        entries.append((c, r))

    def link(path):
        return quote(os.path.relpath(path, report.parent))

    ledger = out / "sol-calls.jsonl"
    # One record is appended BEFORE each request, including failed requests and pen reacquisitions.
    with ledger.open(encoding="utf-8") as f:
        calls = sum(1 for line in f if line.strip())
    n = len(entries)
    sections = ["# SU-148 杂物桌面抓取仿真验收",
                f"本表按 seed 对齐 [{n} 张决策帧的模型比较]({link(out / 'comparison.json')}) 与"
                f"[同一批次的抓取结果]({link(out / 'results.json')})。分母为文件中实际记录的试次，不剔除漏检、遮挡或不可达。",
                "## 同帧模型比较"]
    model_rows = []
    for m, name in MODELS.items():
        records = [c[m] for c, _ in entries]
        ms = sorted(r["latency_ms"] for r in records)
        model_rows.append([name, n, f"{sum(r['correct'] for r in records)}/{n}",
                           _stats(records, "error_mm"), _stats(records, "angle_deg"), f"{mean(ms):.1f}",
                           f"{median(ms):.1f}", f"{ms[math.ceil(.95 * n) - 1]:.1f}"])
    sections += [_table(["模型", "帧数", "命中/n", "XY 中位/最大 mm", "轴角中位/最大 °",
                         "耗时均值 ms", "中位 ms", "P95 ms"], model_rows),
                 f"全批次固定选用 **{MODELS[method]}** 执行，不按单帧真值切换。选型在原始 105 张决策帧上冻结：先比命中数，再比命中样本的 XY 中位误差（小者优先）；"
                 "仍相同则取 YOLOE。两模型都在全部初始帧测耗时（模型记录耗时 + 位姿后处理，P95 用最近秩），不含后续动作。",
                 f"[Sol 请求账本]({link(ledger)}) 实际 **{calls} 行请求记录**；按请求发出前的记录计数，含额外悬停复测或未完成的请求，"
                 "不是成功响应数，也不以对比帧数代替。",
                 "命中指模型的取样像素落在请求工具的可见分割掩膜内，并非仅检测框相交。仅在命中样本上统计夹点 XY 误差；"
                 "胶带按相对真值环壁半径的偏差，单根杜邦线按距离最近的等价胶壳，其余按夹点平面距离。轴角按无向轴取 0–90° 的最短差；焊锡卷任一直径等效，不计角误差。"
                 "无适用样本记 `—`，不是 0。",
                 "## 已选模型的端到端试次"]
    summary_cols = ["n", "命中/n", "XY 中位/最大 mm", "轴角中位/最大 °", "抓取通过/n", "波及/n"]
    for header, fields in (("按拥挤度", ("level",)), ("按目标", ("target",)), ("按拥挤度 × 目标", ("level", "target"))):
        grouped = defaultdict(list)
        for c, r in entries:
            grouped[tuple(LABELS[c[k]] for k in fields)].append((c, r))
        rows = [[*group, *_selected_rows(members, method)] for group, members in grouped.items()]
        if fields == ("level",):
            rows.append(["全批次", *_selected_rows(entries, method)])
        sections += [f"### {header}", _table([*("档位" if k=="level" else "工具" for k in fields), *summary_cols], rows)]
    sections += ["每行 n 都是该组全部试次；抓取通过要求命中正确对象，闭合双指接触、全件最低点较初始抬升 ≥50 mm 并连续保持 2 s，"
                 "抵达交接仍夹持、释放后质心 XY 距交接点 ≤50 mm 且手指脱离，最后安全撤回。"
                 "开度指令 ≤80 mm、夹持力 ≤10 N，每步实际非预期穿入 ≥1 mm 即中止。",
                 "波及按试次计（不按邻物数量）：相对初始状态，任一非目标物质心三维偏移峰值 >10 mm，或其最大质量刚体相对重力方向的倾角"
                 "变化 >60°（非平面偏航），或被带起，即判波及。带起指提升/保持/交接/释放阶段接触夹指、无桌面或地面支撑接触，且质心升高 >1 mm。"
                 "使用每个物理步（dt=2 ms）观测，而非只比较动作前后两帧。波及与抓取通过分别统计。",
                 "## 失败归因"]
    failed = [r for _, r in entries if not r["success"]]
    counts = Counter(r["failure"] for r in failed)
    sections += [f"失败 **{len(failed)}/{n}**。下表按执行器保存的主因分组，每次失败只计一次；主因是判读标签，不是额外因果实验。"]
    if counts:
        sections.append(_table(["主因（results.json）", "次数"], counts.most_common()))
        sections.append("### 失败实例\n\n从真实失败里最多选三例：优先尚未展示的主因，再优先不同拥挤度和目标；同分取较小 seed。坐标为世界系 mm。")
    for r in _examples(failed):
        seed = r['seed']
        f = out / str(seed)
        c = comparisons[seed][method]
        pose = c['pose']
        position = ('未给出夹点' if pose is None else
                    f"采样像素 {pose['pixel']}，预测 XYZ ({_mm(pose['xyz'])})，XY 误差 {c['error_mm']:.2f} mm")
        scene = f / 'scene.json'
        if scene.exists():
            truth = json.loads(scene.read_text(encoding='utf-8'))['truth']
            position += f"；评价参考夹点 XY ({_mm(truth['point'][:2])})，目标可见 {truth['visible_px']} px"
        m = r['measurements']
        details = [f"{k}={m[k]:.2f}" for k in ('lift_mm', 'hold_s', 'handover_error_mm', 'max_unexpected_mm') if k in m]
        contacts = m.get('unexpected_contacts_mm', {})
        details.extend(f"{pair}: {mm:.2f} mm" for pair, mm in contacts.items())
        sections.append(f"- **{seed} · {r['level']} · {r['target']}** — {r['failure']}。{position}。"
                        f"动作原始记录：`{r['failure_code']}`，{r['reason']}。"
                        + ('；'.join(details) + '。' if details else '')
                        + f"[决策图]({link(f / 'camera.png')}) · [逐次结果]({link(f / 'result.json')})")
    report.write_text("\n\n".join(sections) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="trial artifact directory")
    parser.add_argument("report", type=Path, help="destination Markdown file")
    args = parser.parse_args()
    generate(args.out, args.report)
