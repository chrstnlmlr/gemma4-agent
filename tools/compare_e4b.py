"""Compare devset runs task by task (resolved, time, behaviour after failed own checks).

Usage: python tools/compare_e4b.py NAME=RESULTS_DIR [NAME=RESULTS_DIR ...]
RESULTS_DIR contains task_results.jsonl and traces/trace_<id>.json.

Populations (stated explicitly because earlier reports mixed them):
  all26  - the 26 devset tasks
  disc24 - devset tasks where the empty patch fails (evals/discriminating_tasks.txt);
           excludes the controls fastapi_14077 and requests_6644 (empty patch passes)
Behaviour metrics come from traces: a "check" is a run_command whose command runs pytest, unittest,
python -c, py_compile or a python script; it "failed" if exit_code != 0. Failure class by regex
(heuristic): no_tests (pytest exit 4/5, 'no tests ran', 'file or directory not found'),
env (ModuleNotFoundError/ImportError for a module not in the diff, fixture not found, timeout 124),
other (everything else, i.e. candidate patch errors or pre-existing failures).
"""
import ast, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEV = [l.strip() for l in (ROOT / 'evals/devset.txt').read_text().split() if l.strip()]
DISC = set((ROOT / 'evals/discriminating_tasks.txt').read_text().split())
CHECK = re.compile(r'pytest|unittest|python3? -c|py_compile|python3? (?!-m pip)\S+\.py')
EDIT_TOOLS = {'edit_file', 'write_file'}


def parse(x):
    if isinstance(x, (list, dict)) or x is None:
        return x
    try:
        return ast.literal_eval(x)
    except Exception:
        try:
            return json.loads(x)
        except Exception:
            return x


def obs_result(obs):
    s = str(obs)
    m = re.search(r'exit_code\\*"?:\s*(-?\d+)', s)
    return (int(m.group(1)) if m else None), s


def classify(code, text):
    if code in (4, 5) or re.search(r'no tests ran|file or directory not found|ERROR: not found', text):
        return 'no_tests'
    if code == 124 or re.search(r"fixture '.*' not found|ModuleNotFoundError|Timeout", text):
        return 'env'
    return 'other'


def task_events(trace_path):
    """Ordered list of (kind, info): kind in check_ok/check_fail/edit/submit/other."""
    d = json.loads(trace_path.read_text())
    ev = []
    for st in d.get('steps', []):
        calls = parse(st.get('tool_calls')) or []
        obs = st.get('observation')
        obs_s = str(obs) if obs is not None else ''
        for c in calls if isinstance(calls, list) else []:
            fn = c.get('function_name')
            args = c.get('arguments') or {}
            if fn == 'submit_patch':
                ev.append(('submit', None))
            elif fn in EDIT_TOOLS:
                ev.append(('edit', None))
            elif fn == 'run_command':
                cmd = str(args.get('command', ''))
                if re.search(r'git stash', cmd):
                    ev.append(('stash_check', cmd))
                if CHECK.search(cmd):
                    code, text = obs_result(obs_s)
                    if code not in (None, 0):
                        ev.append(('check_fail', classify(code, text)))
                    else:
                        ev.append(('check_ok', code))
                elif re.search(r"<<\s*'?EOF|sed -i|> \S+\.py", cmd):
                    ev.append(('edit', 'shell'))
            else:
                ev.append(('other', fn))
    return ev


def behaviour(ev):
    checks = [e for e in ev if e[0].startswith('check')]
    fails = [e for e in ev if e[0] == 'check_fail']
    # last check before the (first) submit
    sub_i = next((i for i, e in enumerate(ev) if e[0] == 'submit'), None)
    upto = ev[:sub_i] if sub_i is not None else ev
    last_check = next((e for e in reversed(upto) if e[0].startswith('check')), None)
    edits_after_last_check = False
    if last_check is not None:
        j = max(i for i, e in enumerate(upto) if e is last_check)
        edits_after_last_check = any(e[0] == 'edit' for e in upto[j + 1:])
    # corrections: an edit following some failed check
    first_fail = next((i for i, e in enumerate(ev) if e[0] == 'check_fail'), None)
    corrected = first_fail is not None and any(e[0] == 'edit' for e in ev[first_fail + 1:])
    return {
        'n_checks': len(checks), 'n_fail': len(fails),
        'fail_classes': [e[1] for e in fails],
        'submitted': sub_i is not None,
        'submit_after_red': sub_i is not None and last_check is not None and last_check[0] == 'check_fail'
                            and not edits_after_last_check,
        'last_fail_class': last_check[1] if last_check and last_check[0] == 'check_fail' else None,
        'had_fail': bool(fails), 'edit_after_fail': corrected,
        'stash_checks': sum(e[0] == 'stash_check' for e in ev),
    }


def load(run_dir):
    rd = Path(run_dir)
    rows = {}
    for l in (rd / 'task_results.jsonl').read_text().splitlines():
        r = json.loads(l)
        tp = rd / 'traces' / f"trace_{r['instance_id']}.json"
        r['beh'] = behaviour(task_events(tp)) if tp.exists() else None
        rows[r['instance_id']] = r
    return rows


def summarise(name, rows):
    out = {'name': name}
    for pop, ids in (('all26', DEV), ('disc24', [t for t in DEV if t in DISC])):
        have = [t for t in ids if t in rows]
        out[pop] = f"{sum(rows[t]['resolved'] for t in have)}/{len(have)}"
    durs = [rows[t]['duration_seconds'] for t in DEV if t in rows]
    out['mean_s'] = round(sum(durs) / len(durs), 1)
    out['max_s'] = round(max(durs), 1)
    out['mean_tool_calls'] = round(sum(rows[t]['tool_calls'] for t in DEV if t in rows) / len(durs), 1)
    out['time_cap_hits'] = sum(1 for t in DEV if t in rows and rows[t]['duration_seconds'] >= 480)
    b = [rows[t]['beh'] for t in DEV if t in rows and rows[t]['beh'] and t in DISC]
    sub = [x for x in b if x['submitted']]
    sar = [x for x in sub if x['submit_after_red']]
    out['disc24_submitted'] = len(sub)
    out['disc24_submit_after_red'] = len(sar)
    out['submit_after_red_classes'] = {c: sum(x['last_fail_class'] == c for x in sar) for c in ('no_tests', 'env', 'other')}
    out['submit_after_red_resolved'] = sum(rows[t]['resolved'] for t in DEV if t in rows and t in DISC
                                           and rows[t]['beh'] and rows[t]['beh']['submit_after_red'])
    hf = [x for x in b if x['had_fail']]
    out['tasks_with_failed_check'] = len(hf)
    out['of_those_edit_after_fail'] = sum(x['edit_after_fail'] for x in hf)
    out['stash_checks'] = sum(x['stash_checks'] for x in b)
    return out


if __name__ == '__main__':
    runs = [a.split('=', 1) for a in sys.argv[1:]]
    data = {n: load(p) for n, p in runs}
    for n in data:
        print(json.dumps(summarise(n, data[n]), ensure_ascii=False))
    if len(data) >= 2:
        names = list(data)
        a, b = names[0], names[1]
        common = [t for t in DEV if t in DISC and t in data[a] and t in data[b]]
        both = sum(data[a][t]['resolved'] and data[b][t]['resolved'] for t in common)
        only_a = [t for t in common if data[a][t]['resolved'] and not data[b][t]['resolved']]
        only_b = [t for t in common if data[b][t]['resolved'] and not data[a][t]['resolved']]
        print(json.dumps({'paired_disc': len(common), 'both': both, f'only_{a}': only_a, f'only_{b}': only_b}))
    for n in data:
        print(f'--- {n} per task (disc24): resolved / s / calls / submit_after_red / fail classes')
        for t in DEV:
            if t in data[n] and t in DISC:
                r = data[n][t]; bb = r['beh'] or {}
                print(f"  {t:16s} {int(r['resolved'])} {r['duration_seconds']:6.0f} {r['tool_calls']:3d} "
                      f"{int(bool(bb.get('submit_after_red')))} {bb.get('fail_classes')}")
