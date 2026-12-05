"""跨对话声纹归并上 metis 的复现（docs/quantum-usage.md）。数据：data/metis/voice-2026-09-18.json，真实录音、已脱敏，
只有 40 个说话人标签两两的声纹余弦相似度，不含声纹和音频。

  uv run python scripts/metis_voice.py               # 离线：用仓库代码重建 QUBO，核对它就是交给 CIM 的那个矩阵
                                                     # （CIM 返回的 10 个解能量逐个对上），逐个校验约束、算 ARI，再和贪心、本地经典解对照
  uv run python scripts/metis_voice.py --submit sa   # 真调 metis SA，不扣额度；要 METIS_API_KEY（见 README）
  uv run python scripts/metis_voice.py --submit cim  # 真调 CIM Fast，每次扣 10 次采样
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from ddc import qubo
from ddc.qubo import cluster as cc

CASE = Path(__file__).resolve().parents[1] / "data/metis/voice-2026-09-18.json"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--submit", choices=("sa", "cim"), help="真的提交到 metis（cim 扣额度）")
    ap.add_argument("--case", type=Path, default=CASE)
    a = ap.parse_args(argv)
    case = json.loads(a.case.read_text())
    W = np.array(case["cos"]) - case["threshold"]
    np.fill_diagonal(W, 0)
    conv, truth, K, n = case["conversation"], case["truth"], case["K"], len(W)
    cannot = [(i, j) for i in range(n) for j in range(i + 1, n) if conv[i] == conv[j]]
    U, _ = cc.build(W, cannot, K)
    M, s = qubo.to_int(U)
    print(f"窗口 {case['window']}：{n} 个说话人标签、{len(set(truth))} 人、{len(set(conv))} 段对话，K={K}，"
          f"{len(M)} 个变量，整数缩放 {s:.2f}，不能同组 {len(cannot)} 对")

    if a.submit:
        t = time.monotonic()
        task = qubo.submit(M, a.submit, timeout=600)
        print(f"任务 {task['task_id']}：{task['outcome']}，端到端 {time.monotonic() - t:.1f} s")
        if task["outcome"] != "succeeded":
            return 1
        v = task["value"]
        rows = v.get("meta", {}).get("samples") or v.get("candidates") or [v]
    else:
        m = case["metis_cim"]
        print(f"已记录的 metis 任务 {m['task_id']}（{m['optimizer']} {m['level']}，{m['created_at']} → {m['completed_at']}）")
        rows = m["samples"]
    for r in rows:
        if isinstance(r["values"], str):
            r["values"] = [int(c) for c in r["values"]]
        if not a.submit:  # the recorded energies come from the platform: equal ones mean the same matrix
            assert int(np.array(r["values"]) @ M @ np.array(r["values"])) == r["energy"], "矩阵和交给 metis 的不一致"
    if not a.submit:
        print(f"{len(rows)} 个解的能量和本地重建的矩阵逐个一致")

    print("\n| 解 | 能量 | 满足约束 | ARI（原始） | 目标值（原始） | 本地修复+局部搜索后 ARI |\n|---|---|---|---|---|---|")
    for i, r in enumerate(sorted(rows, key=lambda r: r["energy"])):
        x = np.array(r["values"])
        ok = cc.valid(x, n, K, cannot)
        lab = cc.canon(x.reshape(n, K).argmax(1).tolist()) if ok else cc.repair(x, W, cannot, K)[0]
        pol = cc.polish(lab, W, cannot, K)
        raw = f"{cc.ari(lab, truth):.3f} | {cc.score(lab, W):.2f}" if ok else "— | —"
        print(f"| {i} | {r['energy']} | {'是' if ok else '否'} | {raw} | {cc.ari(pol, truth):.3f} |")

    t = time.perf_counter()
    loc = cc.solve(W, cannot, K, "classical")
    print(f"\n对照：生产贪心 ARI {cc.ari(case['greedy_labels'], truth):.3f}；"
          f"本地经典（退火+修复+局部搜索）ARI {cc.ari(loc['labels'], truth):.3f}、目标值 {loc['score']:.2f}、{time.perf_counter() - t:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
