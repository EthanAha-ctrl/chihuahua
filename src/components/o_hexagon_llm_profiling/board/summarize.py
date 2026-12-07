"""Summarise bench.py records: median and range over the measured (non-warm-up) runs.

CPU load is reported as the mean over runs of the summed per-core utilisation (100 % = one
core fully busy) and of the busiest core. Failed runs are counted and listed, never dropped
silently.

Usage: summarize.py RESULTS.jsonl [...]  (prints a Markdown table)
"""

import json
import statistics
import sys
from collections import defaultdict


def fmt(values, digits=1):
    if not values:
        return "–"
    m = statistics.median(values)
    return f"{m:.{digits}f} [{min(values):.{digits}f}–{max(values):.{digits}f}]"


def main() -> None:
    rows = [json.loads(line) for p in sys.argv[1:] for line in open(p) if line.strip()]
    groups = defaultdict(list)
    failed = defaultdict(list)
    for r in rows:
        if r.get("warmup"):
            continue
        (failed if "failed" in r else groups)[(r["path"], r["prompt"])].append(r)

    print("| 路径 | prompt | prompt tokens | TTFT s | prefill tok/s | decode tok/s | 生成 tokens | 初始化 s | CPU 合计 % | 最忙核 % | 有效/失败 |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    keys = sorted(set(groups) | set(failed))
    for k in keys:
        g = groups.get(k, [])
        col = lambda f: [r[f] for r in g if r.get(f) is not None]
        cpu_sum = [sum(r["cpu_util_per_core"]) for r in g]
        cpu_max = [max(r["cpu_util_per_core"]) for r in g]
        print(f"| {k[0]} | {k[1]} | {fmt(col('prompt_tokens'), 0)} | {fmt(col('ttft_s'), 3)} | {fmt(col('prefill_tok_s'))} "
              f"| {fmt(col('decode_tok_s'))} | {fmt(col('generated_tokens'), 0)} | {fmt(col('init_s'), 2)} "
              f"| {fmt(cpu_sum, 0)} | {fmt(cpu_max, 0)} "
              f"| {len(g)}/{len(failed.get(k, []))} |")
    for k, fs in failed.items():
        print(f"\nFAILED {k}: {len(fs)} runs; first: {fs[0]['failed'][:300]}")


if __name__ == "__main__":
    main()
