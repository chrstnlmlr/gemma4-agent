"""Build a Kaggle L4x4 notebook that evaluates submission/ on a task panel.

Usage: ~/.venvs/gemma4/bin/python tools/build_eval_notebook.py [--tasks evals/devset.txt|all] [--slug NAME]

The submission directory is embedded in the notebook as a base64 tarball, so no
private dataset upload is needed. Serving and evaluation follow the official
starter notebook (ryanholbrook/getting-started-gemma-4-developer-agent).
Outputs land in /kaggle/working/results (summary.json, task_results.jsonl,
patches/, traces/, logs/) plus results.tgz. Push with:

    ~/.venvs/gemma4/bin/kaggle kernels push -p evals/notebook

and fetch outputs with:

    ~/.venvs/gemma4/bin/kaggle kernels output <user>/<slug> -p ~/dev/gemma4-agent-data/runs/<run>
"""

import argparse
import base64
import io
import json
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STARTER_DOCKER_IMAGE = (
    'gcr.io/kaggle-private-byod/python@sha256:'
    '37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461'
)

SETUP = r'''
import glob, importlib, os, subprocess, sys
from pathlib import Path

os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'
os.environ['TRANSFORMERS_NO_TF'] = '1'
os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
os.environ['VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS'] = '1'
os.environ['VLLM_ENGINE_READY_TIMEOUT_S'] = '1200'
os.environ['VLLM_NO_USAGE_STATS'] = '1'
os.environ['OTEL_SDK_DISABLED'] = 'true'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

WHEELHOUSE_DIR = Path('/kaggle/input/datasets/metric/gemma-4-developer-agent-wheelhouse')
for pat in ('/usr/local/lib/python*/dist-packages/*cutlass*.pth', '/usr/local/lib/python*/site-packages/*cutlass*.pth'):
    for pth in glob.glob(pat):
        try:
            os.unlink(pth)
        except OSError:
            pass
tmp_whl = Path('/tmp/wheelhouse'); tmp_whl.mkdir(parents=True, exist_ok=True)
for w in WHEELHOUSE_DIR.glob('*.whl'):
    if 'cutlass' in w.name.lower():
        continue
    name = w.name.replace('cu128', '+cu128') if ('cu128' in w.name and '+' not in w.name) else w.name
    if not (tmp_whl / name).exists():
        os.symlink(w, tmp_whl / name)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '--force-reinstall',
                *sorted(str(w) for w in tmp_whl.glob('*.whl'))], check=True)
importlib.invalidate_caches()
'''

UNPACK = r'''
import base64, io, json, tarfile, time
from pathlib import Path

RUN_START = time.time()
DATA_DIR = Path('/kaggle/input/competitions/gemma-4-developer-agent')
WORKING_DIR = Path('/kaggle/working')
AGENT_DIR = WORKING_DIR / 'submission'
RESULTS_DIR = WORKING_DIR / 'results'
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(SUBMISSION_B64)), mode='r:gz') as tf:
    tf.extractall(AGENT_DIR, filter='data')
print(sorted(str(p.relative_to(AGENT_DIR)) for p in AGENT_DIR.rglob('*') if p.is_file()))
print('run meta:', json.dumps(RUN_META))
'''

# Hard wall-clock cap per notebook run (L4x4 quota counts double), so approved quota is never exceeded.
# Cells skip optional work when time runs short; a watchdog packs results and kills the run at the cap.
WATCHDOG = r'''
import json, os, shutil, signal, subprocess, threading, time
from pathlib import Path
RUN_START = time.time()
WALL_CAP_S = WALL_CAP_MIN * 60
RESULTS_DIR = Path('/kaggle/working/results'); RESULTS_DIR.mkdir(parents=True, exist_ok=True)
def remaining_s():
    return WALL_CAP_S - (time.time() - RUN_START)
def _watchdog():
    time.sleep(max(0, WALL_CAP_S))
    (RESULTS_DIR / 'WATCHDOG_FIRED').write_text(f'wall cap {WALL_CAP_MIN} min reached')
    subprocess.run(['pkill', '-f', 'vllm'], check=False)
    shutil.make_archive('/kaggle/working/results', 'gztar', root_dir=RESULTS_DIR)
    os._exit(1)
threading.Thread(target=_watchdog, daemon=True).start()
print(f'wall cap {WALL_CAP_MIN} min, watchdog armed')
'''

ENV_MANIFEST = r'''
# Record the exact environment (earlier runs did not: the wheelhouse dataset is attached
# unpinned, so its version had to be reconstructed from dates afterwards).
import hashlib, importlib.metadata as _md, platform, subprocess, sys
def _sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()
def _ver(dist):
    try:
        return _md.version(dist)
    except _md.PackageNotFoundError:
        return None
ENV = {
    'python': sys.version, 'platform': platform.platform(),
    'packages': {d: _ver(d) for d in ('vllm', 'swegemma', 'adk-submission', 'adk-eval-core', 'google-adk',
                                       'google-genai', 'litellm', 'torch', 'transformers')},
    'wheelhouse_sha256': {w.name: _sha256(w) for w in sorted(WHEELHOUSE_DIR.glob('*.whl'))},
    'gpus': subprocess.run(['nvidia-smi', '--query-gpu=name,uuid,driver_version,memory.total', '--format=csv,noheader'],
                           capture_output=True, text=True).stdout.strip().splitlines(),
    'hostname': platform.node(),
    'model_dir': sorted(p.name for p in Path('/kaggle/input/models/google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2').iterdir()),
}
_whl_digest = hashlib.sha256(json.dumps(ENV['wheelhouse_sha256'], sort_keys=True).encode()).hexdigest()
ENV['wheelhouse_digest'] = _whl_digest
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
(RESULTS_DIR / 'env_manifest.json').write_text(json.dumps(ENV, indent=2))
print('packages:', ENV['packages']); print('wheelhouse digest:', _whl_digest)
if EXPECTED_WHEELHOUSE_DIGEST and _whl_digest != EXPECTED_WHEELHOUSE_DIGEST:
    raise SystemExit(f'wheelhouse changed: {_whl_digest} != expected {EXPECTED_WHEELHOUSE_DIGEST}')
'''

SERVE = r'''
import litellm, torch
from adk_submission import VllmConfig, VllmServer, discover_adapters, discover_declared_models
from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS

litellm.drop_params = True
TARGET_MODEL_NAME = 'gemma-4-31b-it-qat-w4a16-ct'
MODEL_PATH = Path('/kaggle/input/models/google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2')
declared = sorted({m.split('/', 1)[-1] for m in discover_declared_models(AGENT_DIR)})
assert declared == [TARGET_MODEL_NAME], declared
adapters = discover_adapters(str(AGENT_DIR), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
gpu_count = torch.cuda.device_count()
assert gpu_count >= 4, f'expected 4x L4, got {gpu_count} GPUs'
t0 = time.time()
# Mirrors the scorer (HARNESS_README 3.1), incl. gpu_memory_utilization=0.80.
server = VllmServer(VllmConfig(
    model=str(MODEL_PATH), port=8000, host='127.0.0.1',
    tool_call_parser='gemma4', reasoning_parser='gemma4', max_model_len=32768,
    dtype='bfloat16', gpu_memory_utilization=0.80, enable_auto_tool_choice=True,
    enable_lora=True, max_loras=8, max_lora_rank=128, tensor_parallel_size=4,
    startup_timeout=60 * 20,
), adapter_manifest=adapters)
server.start()
VLLM_STARTUP_S = time.time() - t0
print(f'vLLM up in {VLLM_STARTUP_S:.0f}s')
models = server.create_model_registry(aliases=[TARGET_MODEL_NAME], model_prefix='openai/', api_key='EMPTY')
'''

EVAL = r'''
import asyncio, concurrent.futures, yaml
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps._configs import EventsCompactionConfig
from swegemma.config import EvalConfig, build_submission_limits
from swegemma.evaluate import Evaluator
from swegemma.models import load_tasks

ev = yaml.safe_load((AGENT_DIR / 'eval_config.yaml').read_text())
ev = ev.get('evaluation', ev)
tasks = load_tasks(DATA_DIR / 'tasks.jsonl')
task_ids = TASK_IDS or [t.instance_id for t in tasks]
limits, gen_constraints = build_submission_limits()
cfg = EvalConfig(
    tasks_path=DATA_DIR / 'tasks.jsonl', snapshots_dir=DATA_DIR / 'snapshots',
    results_dir=RESULTS_DIR, submission_dir=AGENT_DIR, models=models, sandbox='subprocess',
    timeout_seconds=int(ev.get('timeout_seconds', 300)),
    max_time_minutes=float(ev.get('max_time_minutes', 60.0)),
    max_tool_calls=int(ev.get('max_tool_calls', 100)),
    max_turns=int(ev['max_turns']) if ev.get('max_turns') is not None else None,
    task_ids=task_ids, limits=limits, generation_constraints=gen_constraints,
    adapter_manifest=adapters,
    # Same values the scorer uses (HARNESS_README 7.2).
    context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
    events_compaction_config=EventsCompactionConfig(compaction_interval=5, overlap_size=2,
                                                    token_threshold=14336, event_retention_size=5),
    graph_dir=str(DATA_DIR / 'graphs'), embeddings_dir=str(DATA_DIR / 'embeddings'),
    wheels_dir=DATA_DIR / 'wheels', display_mode='quiet',
)

def run_sync(coro_fn):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro_fn())
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(coro_fn())).result()

t0 = time.time()
result = run_sync(Evaluator(cfg).run)
EVAL_S = time.time() - t0
# Per-task context for the variability study: time-cap hits and compaction-like prompt drops
# (prompt shrinks by > 2000 tokens between steps; the traces carry no explicit compaction event).
per_task = {}
for line in (RESULTS_DIR / 'task_results.jsonl').read_text().splitlines():
    r = json.loads(line)
    tf = RESULTS_DIR / 'traces' / f"trace_{r['instance_id']}.json"
    ps = []
    if tf.exists():
        ps = [(st.get('metrics') or {}).get('prompt_tokens') for st in json.loads(tf.read_text()).get('steps', [])]
        ps = [x for x in ps if x]
    per_task[r['instance_id']] = {
        'time_cap_hit': 'session timeout' in (r.get('error') or ''),
        'compaction_drops': sum(1 for a, b in zip(ps, ps[1:]) if b < a - 2000),
        'peak_prompt_tokens': max(ps) if ps else None,
        'tokens': json.loads(tf.read_text()).get('final_metrics') if tf.exists() else None,
        'duration_seconds': r.get('duration_seconds'), 'error': r.get('error')}
(RESULTS_DIR / 'per_task_context.json').write_text(json.dumps(per_task, indent=1))
meta = dict(RUN_META, n_tasks=len(task_ids), vllm_startup_s=VLLM_STARTUP_S, eval_s=EVAL_S,
            total_s=time.time() - RUN_START, sec_per_task=EVAL_S / max(1, len(task_ids)),
            bundle_sha256=hashlib.sha256(base64.b64decode(SUBMISSION_B64)).hexdigest())
(RESULTS_DIR / 'run_meta.json').write_text(json.dumps(meta, indent=2))
print(json.dumps(meta, indent=2))
print((RESULTS_DIR / 'summary.json').read_text() if (RESULTS_DIR / 'summary.json').exists() else result)
'''

GOLD = r'''
# Gold-patch check: which public tasks can pass at all in the scorer's image?
# CPU only; tools/verify_gold.py is embedded as VERIFY_GOLD_SRC.
import sys, types
ids = TASK_IDS or [json.loads(line)['instance_id'] for line in open(DATA_DIR / 'tasks.jsonl')]
Path('/kaggle/working/task_ids.txt').write_text('\n'.join(ids) + '\n')
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
mod = types.ModuleType('verify_gold')
# verify_gold resolves <repo>/submission from __file__; in the notebook that is AGENT_DIR.
mod.__file__ = str(WORKING_DIR / 'tools' / 'verify_gold.py')
exec(VERIFY_GOLD_SRC, mod.__dict__)
sys.argv = ['verify_gold', '--tasks', '/kaggle/working/task_ids.txt', '--data-dir', str(DATA_DIR),
            '--results-dir', str(RESULTS_DIR / 'gold_logs'), '--out', str(RESULTS_DIR / 'gold.jsonl')] + GOLD_EXTRA_ARGS
t0 = time.time()
def _run_main():  # Jupyter already runs an event loop, so asyncio.run needs its own thread
    try:
        mod.main()
    except SystemExit as e:
        return e.code

import concurrent.futures
with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
    print('verify_gold exit', pool.submit(_run_main).result())
(RESULTS_DIR / 'run_meta.json').write_text(json.dumps(dict(RUN_META, mode='gold', n_tasks=len(ids), eval_s=time.time() - t0), indent=2))

class _NoServer:  # the PACK cell stops the vLLM server; there is none here
    def stop(self):
        pass

server = _NoServer()
'''

FREEZE = r'''
# Package versions of the scorer-like image after the wheelhouse install, so pods can
# mirror them (sandbox tests import the host site-packages: run full-v1-02 failed its
# gold gate on starlette 1.7.0 vs the image's version).
import platform, subprocess, sys
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
freeze = subprocess.run([sys.executable, '-m', 'pip', 'freeze', '--all'], capture_output=True, text=True).stdout
(RESULTS_DIR / 'pip_freeze.txt').write_text(freeze)
(RESULTS_DIR / 'run_meta.json').write_text(json.dumps(dict(RUN_META, mode='freeze', python=sys.version,
                                                          platform=platform.platform()), indent=2))
print(len(freeze.splitlines()), 'packages;', sys.version)

class _NoServer:
    def stop(self):
        pass

server = _NoServer()
'''

PACK = r'''
import shutil
if getattr(server, 'log_path', None) and Path(server.log_path).exists():
    shutil.copy(server.log_path, RESULTS_DIR / 'vllm_server.log')   # stop() deletes it
server.stop()
shutil.make_archive(str(WORKING_DIR / 'results'), 'gztar', root_dir=RESULTS_DIR)
shutil.rmtree(AGENT_DIR, ignore_errors=True)
print('wrote', WORKING_DIR / 'results.tar.gz')
'''


def code(src: str) -> dict:
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
            'source': src.strip('\n').splitlines(keepends=True)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', default='evals/devset.txt', help="task-id file, or 'all'")
    ap.add_argument('--slug', default='gemma4-agent-eval')
    ap.add_argument('--user', default=None, help='Kaggle username (default: from kaggle config)')
    ap.add_argument('--submission-dir', default='submission', help='agent config to embed (repo-relative)')
    ap.add_argument('--model', default='31b', choices=['31b', 'e4b', 'e2b'],
                    help='competition model variant (gemma-4-<model>-it-qat-w4a16-ct, Kaggle model version 2)')
    ap.add_argument('--gold', action='store_true', help='CPU-only gold-patch check instead of an agent eval')
    ap.add_argument('--gold-empty', action='store_true', help='with --gold: verify empty patches instead')
    ap.add_argument('--freeze', action='store_true', help='CPU-only: record pip freeze of the image')
    ap.add_argument('--wall-cap-min', type=float, default=None,
                    help='hard wall-clock cap: a watchdog packs results.tar.gz and ends the run')
    ap.add_argument('--expect-wheelhouse', default=None,
                    help='abort unless the attached wheelhouse has this digest (see env_manifest.json)')
    args = ap.parse_args()
    model_name = f'gemma-4-{args.model}-it-qat-w4a16-ct'
    _m = lambda s: s.replace('gemma-4-31b-it-qat-w4a16-ct', model_name)  # model name/path in manifest + server

    sub_dir = ROOT / args.submission_dir
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as tf:
        for p in sorted(sub_dir.rglob('*')):
            if p.is_file() and p.name != '.DS_Store':
                tf.add(p, arcname=p.relative_to(sub_dir).as_posix())
    b64 = base64.b64encode(buf.getvalue()).decode()

    task_ids = [] if args.tasks == 'all' else [
        line.strip() for line in (ROOT / args.tasks).read_text().splitlines() if line.strip()]
    rev = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(['git', 'status', '--porcelain', args.submission_dir], cwd=ROOT,
                                capture_output=True, text=True).stdout.strip())
    meta = {'git_rev': rev + ('-dirty' if dirty else ''), 'tasks': args.tasks, 'submission_dir': args.submission_dir}

    params = (f'SUBMISSION_B64 = {b64!r}\nTASK_IDS = {json.dumps(task_ids)}\nRUN_META = {json.dumps(meta)}\n'
              f'EXPECTED_WHEELHOUSE_DIGEST = {args.expect_wheelhouse!r}\nWALL_CAP_MIN = {args.wall_cap_min!r}\n')
    if args.gold:
        params += f"GOLD_EXTRA_ARGS = {['--empty'] if args.gold_empty else []!r}\n"
        params += f"VERIFY_GOLD_SRC = {(ROOT / 'tools' / 'verify_gold.py').read_text()!r}\n"
    nb = {
        'nbformat': 4, 'nbformat_minor': 5,
        'metadata': {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}},
        'cells': [code(params)] + ([code(WATCHDOG)] if args.wall_cap_min else []) + [code(SETUP), code(UNPACK), code(_m(ENV_MANIFEST))]
                 + ([code(GOLD)] if args.gold else [code(FREEZE)] if args.freeze else [code(_m(SERVE)), code(EVAL)])
                 + [code(PACK)],
    }
    out = ROOT / 'evals' / ('notebook_gold' if args.gold else 'notebook_freeze' if args.freeze else 'notebook')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'eval.ipynb').write_text(json.dumps(nb, indent=1))

    user = args.user
    if user is None:
        res = subprocess.run([str(Path.home() / '.venvs/gemma4/bin/kaggle'), 'config', 'view'],
                             capture_output=True, text=True).stdout
        user = next((line.split(':', 1)[1].strip() for line in res.splitlines()
                     if line.strip().startswith('- username')), 'USERNAME')
    # Settings copied from the official starter's kernel-metadata.json.
    kmeta = {
        'id': f'{user}/{args.slug}', 'title': args.slug, 'code_file': 'eval.ipynb',
        'language': 'python', 'kernel_type': 'notebook', 'is_private': True,
        'enable_gpu': not (args.gold or args.freeze), 'enable_tpu': False, 'enable_internet': False,
        'dataset_sources': ['metric/gemma-4-developer-agent-wheelhouse'],
        'competition_sources': ['gemma-4-developer-agent'], 'kernel_sources': [],
        'model_sources': [f'google/gemma-4/Other/{model_name}/2'],
        **({} if (args.gold or args.freeze) else {'machine_shape': 'NvidiaL4'}),
        # Pinned image from the starter: the wheelhouse is built for cp312, and
        # Kaggle's default image is Python 3.13 (run devset-v0-01 failed on that).
        'docker_image': STARTER_DOCKER_IMAGE,
    }
    (out / 'kernel-metadata.json').write_text(json.dumps(kmeta, indent=2))
    print(f'notebook: {out / "eval.ipynb"} ({len(task_ids) or "all"} tasks, rev {meta["git_rev"]}, id {kmeta["id"]})')


if __name__ == '__main__':
    main()
