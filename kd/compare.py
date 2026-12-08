"""Paired comparison of evaluation runs on the same questions.

  python -m kd.compare results/instruct_test_0shot.jsonl results/sft_test.jsonl results/kd_test.jsonl

The first file is the baseline. For every other run it reports the accuracy difference
with a paired bootstrap 95% CI and an exact McNemar test on the questions where the two
models disagree. On GSM8K test (n = 1319) one run's accuracy alone has a 95% CI of about
+-2.7 points, so a gain only counts when the paired test says so.
"""
from __future__ import annotations

import argparse
import math
import random
from typing import Dict, List

from .common import read_jsonl


def load(path: str, metric: str = "strict") -> Dict[str, bool]:
    key = "correct" if metric == "strict" else "correct_lenient"
    return {r["id"]: bool(r[key]) for r in read_jsonl(path)}


def wilson(k: int, n: int, z: float = 1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value. b = base right/new wrong, c = base wrong/new right."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def paired_bootstrap(base: List[bool], new: List[bool], iters: int = 10000, seed: int = 0):
    rng = random.Random(seed)
    n = len(base)
    diffs = [int(new[i]) - int(base[i]) for i in range(n)]
    stats = []
    for _ in range(iters):
        stats.append(sum(rng.choices(diffs, k=n)) / n)
    stats.sort()
    return stats[int(0.025 * iters)], stats[int(0.975 * iters) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="prediction .jsonl files from kd.evaluate; first = baseline")
    ap.add_argument("--names", nargs="*", default=None)
    ap.add_argument("--iters", type=int, default=10000)
    ap.add_argument("--metric", default="strict", choices=["strict", "lenient"],
                    help="lenient = also accept the last number when no '####' is given")
    args = ap.parse_args()

    names = args.names or args.runs
    data = [load(p, args.metric) for p in args.runs]
    ids = sorted(set.intersection(*(set(d) for d in data)))
    for p, d in zip(args.runs, data):
        if len(d) != len(ids):
            print(f"warning: {p} has {len(d)} questions, comparing on the {len(ids)} shared ones")
    n = len(ids)
    base = [data[0][i] for i in ids]

    print(f"n = {n} questions, metric = {args.metric}\n")
    print("| run | accuracy | 95% CI | diff vs baseline | 95% CI of diff | McNemar p | new wins / base wins |")
    print("|---|---|---|---|---|---|---|")
    for name, d in zip(names, data):
        cur = [d[i] for i in ids]
        k = sum(cur)
        lo, hi = wilson(k, n)
        row = f"| {name} | {100*k/n:.1f} | [{100*lo:.1f}, {100*hi:.1f}] |"
        if d is data[0]:
            row += " - | - | - | - |"
        else:
            b = sum(1 for x, y in zip(base, cur) if x and not y)
            c = sum(1 for x, y in zip(base, cur) if y and not x)
            dlo, dhi = paired_bootstrap(base, cur, args.iters)
            diff = (sum(cur) - sum(base)) / n
            row += (
                f" {100*diff:+.1f} | [{100*dlo:+.1f}, {100*dhi:+.1f}] |"
                f" {mcnemar_exact(b, c):.2g} | {c} / {b} |"
            )
        print(row)


if __name__ == "__main__":
    main()
