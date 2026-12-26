"""Summarise results of tools/run_eval.py: accuracy, tokens and latency per method and frame budget.

usage: summarize.py results.jsonl [baseline method, default uniform]

Accuracy differences against the baseline come with a paired bootstrap over
videos (10,000 draws, seed 0), because the three questions of one video are
not independent.
"""
from __future__ import annotations

import json
import sys

import numpy as np


def load(path):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    return rows


def paired_bootstrap(per_video_a, per_video_b, draws=10000, seed=0):
    """95 % interval of mean(a) - mean(b) with videos as the resampling unit."""
    rng = np.random.default_rng(seed)
    vids = sorted(set(per_video_a) & set(per_video_b))
    a = np.array([np.mean(per_video_a[v]) for v in vids])
    b = np.array([np.mean(per_video_b[v]) for v in vids])
    w = np.array([len(per_video_a[v]) for v in vids], dtype=float)
    idx = rng.integers(0, len(vids), (draws, len(vids)))
    diff = ((a[idx] - b[idx]) * w[idx]).sum(axis=1) / w[idx].sum(axis=1)
    return float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))


def main():
    path = sys.argv[1]
    base = sys.argv[2] if len(sys.argv) > 2 else "uniform"
    rows = load(path)
    keys = sorted({(r["frames"], r["method"]) for r in rows})
    by = {k: [r for r in rows if (r["frames"], r["method"]) == k] for k in keys}
    print(f"{'frames':>6} {'method':13} {'n':>5} {'acc %':>6} {'d acc':>6} {'95% CI':>15} {'tokens':>7} "
          f"{'TTFT s':>7} {'decode s':>8} {'select s':>8}")
    for (n, m) in keys:
        g = by[(n, m)]
        acc = 100 * np.mean([r["correct"] for r in g])
        line = f"{n:6d} {m:13} {len(g):5d} {acc:6.1f}"
        if m != base and (n, base) in by:
            pv = lambda rs: {v: [r["correct"] for r in rs if r["video"] == v] for v in {r["video"] for r in rs}}  # noqa: E731
            a, b = pv(g), pv(by[(n, base)])
            common = sorted(set(a) & set(b))
            d = 100 * (np.mean([c for v in common for c in a[v]]) - np.mean([c for v in common for c in b[v]]))
            lo, hi = paired_bootstrap(a, b)
            line += f" {d:+6.1f} [{100 * lo:+5.1f}, {100 * hi:+5.1f}]"
        else:
            line += f" {'':6} {'':15}"
        line += (f" {np.mean([r['visual_tokens'] for r in g]):7.0f} {np.mean([r['first_token_s'] for r in g]):7.2f}"
                 f" {np.mean([r['decode_s'] for r in g]):8.2f} {np.mean([r['select_s'] for r in g]):8.4f}")
        print(line)


if __name__ == "__main__":
    main()
