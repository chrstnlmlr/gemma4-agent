"""Pick a fixed, stratified smoke-test panel from the public tasks.

Usage: ~/.venvs/gemma4/bin/python tools/make_devset.py [tasks.jsonl] [n] [only_ids_file]

Default only_ids_file is evals/valid_tasks.txt: the 75/129 public tasks whose gold
patch passes in the scorer image (gold-check notebook, 11.10.2026). The other 54
cannot be solved at all and only add noise.

Strata = repo x difficulty tier (swegemma.difficulty). Allocation is proportional
with at least one task per non-empty stratum; selection inside a stratum is
deterministic (seeded). Writes evals/devset.txt (one instance_id per line) and
evals/difficulty.csv (all tasks).

The panel is for smoke tests and debugging, not for ablations: single-run noise
on the full 129 tasks is already about +-5 tasks (forum 747857), so accuracy
comparisons need the full set and repeated runs.
"""

import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from swegemma.difficulty import analyze_task

# rich_3468 passes with an empty patch (forum 744259), so it carries no signal.
EXCLUDE = {'rich_3468'}
SEED = 20261010


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    tasks_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / 'dev/gemma4-agent-data/kaggle/tasks.jsonl'
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    only_path = Path(sys.argv[3]) if len(sys.argv) > 3 else root / 'evals' / 'valid_tasks.txt'
    only = set(only_path.read_text().split()) if only_path.exists() else None

    tasks = [json.loads(line) for line in tasks_path.open()]
    rows = [analyze_task(t).to_dict() for t in tasks]
    for r, t in zip(rows, tasks):
        # The public patches have no "diff --git" headers, which the difficulty
        # module counts files by, so recount from the "+++ b/" lines.
        r['num_files'] = sum(1 for line in t['patch'].splitlines() if line.startswith('+++ b/'))

    out_dir = root / 'evals'
    out_dir.mkdir(exist_ok=True)
    with (out_dir / 'difficulty.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    strata = defaultdict(list)
    for r in rows:
        if r['instance_id'] not in EXCLUDE and (only is None or r['instance_id'] in only):
            strata[(r['repo'], r['difficulty_tier'])].append(r['instance_id'])
    total = sum(len(v) for v in strata.values())
    alloc = {k: max(1, round(n * len(v) / total)) for k, v in strata.items()}

    rng = random.Random(SEED)
    picked = []
    for k in sorted(strata):
        ids = sorted(strata[k])
        picked += rng.sample(ids, min(alloc[k], len(ids)))
    (out_dir / 'devset.txt').write_text('\n'.join(sorted(picked)) + '\n')

    for k in sorted(strata):
        print(f'{k[0]:18s} {k[1]:10s} {len(strata[k]):3d} -> {alloc[k]}')
    print(f'{len(picked)} tasks -> {out_dir / "devset.txt"}')


if __name__ == '__main__':
    main()
