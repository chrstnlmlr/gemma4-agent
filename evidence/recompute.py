"""Recompute the variability results of the paper from evidence/stage1_outcomes.csv alone (standard library only).

Usage: python3 evidence/recompute.py [evidence/stage1_outcomes.csv]
Prints D, the scaled Wilson and Clopper-Pearson intervals, the populations of Table 1 and the
missing-result scenarios. The discriminating subset excludes the two empty-patch tasks listed below
(see task_sets.md).
"""

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

EMPTY_PATCH_TASKS = {'fastapi_14077', 'requests_6644'}   # in the development set; pass with an empty patch


def wilson(x, n, z=1.96):
    p = x / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def clopper_pearson(x, n, alpha=0.05):
    def cdf(k, p):
        return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))
    def root(f):
        lo, hi = 0.0, 1.0
        for _ in range(100):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if f(mid) > 0 else (mid, hi)
        return (lo + hi) / 2
    lower = 0.0 if x == 0 else root(lambda p: (1 - cdf(x - 1, p)) - alpha / 2)
    upper = 1.0 if x == n else root(lambda p: alpha / 2 - cdf(x, p))
    return lower, upper


def d_task(outcomes):
    K, k = len(outcomes), sum(outcomes)
    return 2 * k * (K - k) / (K * (K - 1))


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name('stage1_outcomes.csv')
    res = defaultdict(dict)
    for row in csv.DictReader(path.open()):
        if row['resolved'] != '':
            res[row['task_id']][int(row['run'])] = row['resolved'] == '1'
    tasks = sorted(res)
    complete = [t for t in tasks if len(res[t]) == 3]
    for name, ts in (('all tasks with three results (primary)', complete),
                     ('discriminating tasks with three results', [t for t in complete if t not in EMPTY_PATCH_TASKS])):
        U = sum(0 < sum(res[t].values()) < 3 for t in ts)
        n = len(ts)
        w, cp = wilson(U, n), clopper_pearson(U, n)
        print(f'{name}: n={n}, unstable={U}, D={2 / 3 * U / n:.4f}, '
              f'Wilson {2 / 3 * w[0]:.3f}-{2 / 3 * w[1]:.3f}, Clopper-Pearson {2 / 3 * cp[0]:.3f}-{2 / 3 * cp[1]:.3f}')
    avail = sum(d_task(list(res[t].values())) for t in tasks) / len(tasks)
    print(f'all {len(tasks)} tasks, available runs: D={avail:.4f}')
    base = sum(d_task(list(res[t].values())) for t in complete)
    incomplete = [t for t in tasks if len(res[t]) < 3]
    for fails in range(len(incomplete) + 1):
        print(f'  completion with {fails} failure(s) among {incomplete}: D={(base + fails * 2 / 3) / len(tasks):.4f}'
              if all(all(res[t].values()) for t in incomplete) else '  (scenario formula assumes the observed results agree)')
    print('unstable tasks:', [t for t in complete if 0 < sum(res[t].values()) < 3])


if __name__ == '__main__':
    main()
