"""Per-task time breakdown from ATIF traces of an eval run.

Usage: python3 tools/analyze_traces.py <results_dir> [--only-timeouts] [--steps]

For each task: agent steps, completion/prompt tokens, time split into model time
(gaps between consecutive step timestamps not explained by tool execution) and tool
time (sum of tool `elapsed_s`), plus the slowest tool calls. Timestamps are taken
from step/tool `extra` fields written by adk-eval-core's SessionTrace.
"""

import argparse
import json
from pathlib import Path


def load(results: Path):
    rows = {json.loads(line)['instance_id']: json.loads(line) for line in open(results / 'task_results.jsonl')}
    for iid, row in rows.items():
        p = results / 'traces' / f'trace_{iid}.json'
        yield row, (json.loads(p.read_text()) if p.exists() else None)


FAST_TOOLS = {'read_file', 'edit_file', 'write_file', 'get_status', 'submit_patch'}


def gaps(trace: dict) -> list[dict]:
    """One entry per agent step i>0: wall gap since step i-1 = tool of i-1 + generation of i.

    `extra.elapsed_s` is session time when the step was emitted, not a duration.
    """
    steps = [s for s in trace['steps'] if s.get('source') == 'agent' and (s.get('extra') or {}).get('elapsed_s')]
    out = []
    for prev, cur in zip(steps, steps[1:]):
        call = (prev.get('tool_calls') or [{}])[0]
        arg = call.get('arguments') or {}
        out.append({'gap': cur['extra']['elapsed_s'] - prev['extra']['elapsed_s'],
                    'prev_tool': call.get('function_name', ''),
                    'what': str(arg.get('command') or arg.get('filepath') or arg.get('query') or '')[:90],
                    'completion': (cur.get('metrics') or {}).get('completion_tokens', 0),
                    'prompt': (cur.get('metrics') or {}).get('prompt_tokens', 0)})
    return out


def fit_rate(all_gaps: list[dict]) -> tuple[float, float]:
    """Least squares gap = a + b * completion_tokens over gaps after fast (non-shell) tools."""
    pts = [(g['completion'], g['gap']) for g in all_gaps if g['prev_tool'] in FAST_TOOLS and g['gap'] < 200]
    n = len(pts)
    mx = sum(x for x, _ in pts) / n
    my = sum(y for _, y in pts) / n
    b = sum((x - mx) * (y - my) for x, y in pts) / max(1e-9, sum((x - mx) ** 2 for x, _ in pts))
    return my - b * mx, b


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('results', type=Path)
    ap.add_argument('--only-timeouts', action='store_true')
    ap.add_argument('--top', type=int, default=4, help='slowest steps to print per task')
    a = ap.parse_args()
    data = [(row, gaps(tr)) for row, tr in load(a.results) if tr is not None]
    a0, b = fit_rate([g for _, gs in data for g in gs])
    print(f'model time per step ~ {a0:.1f}s + {b * 1000:.1f}ms/completion token (fit on gaps after fast tools)')
    tot = {'model': 0.0, 'shell': 0.0}
    for row, gs in data:
        timeout = 'timeout' in (row.get('error') or '').lower()
        if a.only_timeouts and not timeout:
            continue
        model = sum(min(g['gap'], a0 + b * g['completion']) for g in gs)
        shell = sum(g['gap'] for g in gs) - model
        tot['model'] += model
        tot['shell'] += shell
        status = 'RESOLVED' if row['resolved'] else ('TIMEOUT' if timeout else 'failed')
        comp = sum(g['completion'] for g in gs)
        print(f"\n{row['instance_id']} {status} dur={row['duration_seconds']:.0f}s steps={len(gs) + 1} "
              f"completion_tok={comp} model~{model:.0f}s tools/shell~{shell:.0f}s "
              f"max_prompt={max([g['prompt'] for g in gs] or [0])}")
        for g in sorted(gs, key=lambda g: -g['gap'])[:a.top]:
            print(f"   {g['gap']:6.1f}s after {g['prev_tool']:16s} (+{g['completion']} tok) {g['what']}")
    print(f"\ntotal: model~{tot['model']:.0f}s, tools/shell~{tot['shell']:.0f}s")


if __name__ == '__main__':
    main()
