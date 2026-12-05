"""Verify the reference (gold) patch of tasks through the scorer's Phase-2 path.

Usage (inside the gold-check notebook, see tools/build_eval_notebook.py --gold): python tools/verify_gold.py --tasks <file|all> [--out gold.jsonl] [--require N] [--empty]

This checks the evaluation environment itself, independent of the agent: a gold
patch that fails means our sandbox cannot run that task's tests (run full-v1-01
scored 0/120 because pytest was missing from the sandbox). --require N exits
non-zero unless at least N gold patches pass, so it can gate paid runs.
Not every public gold patch passes even in a correct sandbox (forum 744259:
missing test deps for older FastAPI commits); the per-task list is also useful
to exclude those tasks from the denominator.
"""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

from adk_submission import ModelRegistry
from swegemma.config import EvalConfig
from swegemma.deduplication import resolve_task_snapshot_paths
from swegemma.evaluate import Evaluator
from swegemma.harness.verification import verify_task
from swegemma.models import load_tasks


async def run(args) -> int:
    data = args.data_dir
    tasks = {t.instance_id: t for t in load_tasks(data / 'tasks.jsonl')}
    ids = list(tasks) if args.tasks == 'all' else [
        x.strip() for x in Path(args.tasks).read_text().splitlines() if x.strip()]
    cfg = EvalConfig(
        tasks_path=data / 'tasks.jsonl', snapshots_dir=data / 'snapshots', results_dir=args.results_dir,
        submission_dir=Path(__file__).resolve().parent.parent / 'submission', models=ModelRegistry(),
        sandbox='subprocess', wheels_dir=data / 'wheels', task_ids=ids,
        graph_dir=str(data / 'graphs'), embeddings_dir=str(data / 'embeddings'), display_mode='quiet',
    )
    ev = Evaluator(cfg)
    passed = 0
    with open(args.out, 'w') as out:
        for iid in ids:
            task = ev._hydrate_task_from_secret(tasks[iid])
            snap, base, patch = resolve_task_snapshot_paths(cfg.snapshots_dir, iid, task.repo)
            t0 = time.perf_counter()
            res = await verify_task(ev.docker, cfg, task, snap, base_snapshot_path=base, patch_path=patch,
                                    agent_patch='' if args.empty else task.patch, start_time=t0)
            passed += bool(res.resolved)
            args.results_dir.mkdir(parents=True, exist_ok=True)
            (args.results_dir / f'{iid}.log').write_text(res.test_output or '')
            row = {'instance_id': iid, 'gold_resolved': bool(res.resolved), 'exit_code': res.test_exit_code,
                   'error': (res.error or '')[:300], 'tail': (res.test_output or '')[-300:]}
            out.write(json.dumps(row) + '\n')
            out.flush()
            print(iid, row['gold_resolved'], row['exit_code'], row['error'][:80], flush=True)
    print(f'gold passed {passed}/{len(ids)}')
    return 0 if passed >= args.require else 4


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', default='all')
    ap.add_argument('--data-dir', type=Path, default=Path('/workspace/data/kaggle'))
    ap.add_argument('--results-dir', type=Path, default=Path('/tmp/gold_results'))
    ap.add_argument('--out', default='gold.jsonl')
    ap.add_argument('--require', type=int, default=0)
    ap.add_argument('--empty', action='store_true',
                    help='verify an EMPTY patch instead (tasks that pass this carry no signal)')
    sys.exit(asyncio.run(run(ap.parse_args())))


if __name__ == '__main__':
    main()
