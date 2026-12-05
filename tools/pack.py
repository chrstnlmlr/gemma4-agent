"""Validate a submission directory with the official harness compiler, then zip it.

Usage: ~/.venvs/gemma4/bin/python tools/pack.py [submission_dir] [out_zip]

Runs the same checks the Kaggle scorer runs before inference (single declared
model, allowed extensions, size limit, full compile_submission() of the agent
tree incl. generation constraints), but with stub tools and a dummy endpoint,
so no GPU or model is needed.
"""

import sys
import zipfile
from pathlib import Path

from adk_submission import ModelRegistry, compile_submission, discover_adapters, discover_declared_models
from google.adk.models.lite_llm import LiteLlm
from swegemma.config import (
    ALLOWED_ADAPTER_EXTENSIONS,
    ALLOWED_SUBMISSION_EXTENSIONS,
    MAX_SUBMISSION_SIZE_BYTES,
    build_submission_limits,
)

# Allowed competition models (Forum 748287, 11.10.2026); exactly one per submission.
ALLOWED_MODELS = {'gemma-4-31b-it-qat-w4a16-ct', 'gemma-4-12b-it-qat-w4a16-ct',
                  'gemma-4-e4b-it-qat-w4a16-ct', 'gemma-4-e2b-it-qat-w4a16-ct'}


# Signature-faithful stubs of the 9 harness tools (see HARNESS_README.md section 6).
def run_command(command: str) -> str: ...
def submit_patch() -> str: ...
def get_status() -> str: ...
def read_file(filepath: str, start_line: int | None = None, end_line: int | None = None) -> str: ...
def edit_file(filepath: str, old_string: str, new_string: str, allow_multiple: bool = False) -> str: ...
def write_file(filepath: str, content: str) -> str: ...
def get_code_neighbors(node: str, edge_type: str | None = None, max_neighbors: int = 50) -> str: ...
def search_similar_code(query: str, k: int = 10) -> str: ...
def get_code_subgraph(nodes: list[str]) -> str: ...


TOOLS = {f.__name__: f for f in (
    run_command, submit_patch, get_status, read_file, edit_file, write_file,
    get_code_neighbors, search_similar_code, get_code_subgraph,
)}


def walk(agent, depth=0):
    tools = [getattr(t, 'name', type(t).__name__) for t in getattr(agent, 'tools', [])]
    print(f"{'  ' * depth}- {agent.name} ({type(agent).__name__}) tools={tools}")
    for sub in getattr(agent, 'sub_agents', []):
        walk(sub, depth + 1)
    for t in getattr(agent, 'tools', []):
        if hasattr(t, 'agent'):
            walk(t.agent, depth + 1)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    sub_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else root / 'submission'
    out_zip = Path(sys.argv[2]) if len(sys.argv) > 2 else root / 'dist' / 'submission.zip'

    files = [p for p in sub_dir.rglob('*') if p.is_file() and p.name != '.DS_Store']
    bad = [p for p in files if p.suffix.lower() not in ALLOWED_SUBMISSION_EXTENSIONS]
    assert not bad, f'disallowed extensions: {bad}'
    links = [p for p in sub_dir.rglob('*') if p.is_symlink()]
    assert not links, f'symlinks not allowed: {links}'
    total = sum(p.stat().st_size for p in files)
    assert total < MAX_SUBMISSION_SIZE_BYTES, f'too large: {total} bytes'

    declared = {m.split('/', 1)[-1] for m in discover_declared_models(sub_dir)}
    assert len(declared) == 1 and declared <= ALLOWED_MODELS, f'declared models {declared!r} not one of {ALLOWED_MODELS}'
    MODEL = next(iter(declared))
    print('declared model:', MODEL)

    models = ModelRegistry()
    models.register(MODEL, LiteLlm(model=f'openai/{MODEL}', api_base='http://127.0.0.1:9/v1', api_key='EMPTY'))
    adapters = discover_adapters(str(sub_dir), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
    limits, gen_constraints = build_submission_limits()
    agent = compile_submission(
        submission_dir=sub_dir,
        tool_registry=TOOLS,
        model_registry=models,
        limits=limits,
        generation_constraints=gen_constraints,
        adapter_manifest=adapters,
        adapter_resolver_fn=lambda base, info: base,
    )
    print('compiled agent tree:')
    walk(agent)

    # Kaggle rejects uploads not named exactly submission.zip (400 Bad Request, 12.10.2026).
    assert out_zip.name == 'submission.zip', f'output must be named submission.zip, got {out_zip.name}'
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, 'w', zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(files):
            zf.write(p, p.relative_to(sub_dir).as_posix())
    with zipfile.ZipFile(out_zip) as zf:
        names = zf.namelist()
    assert 'agent.yaml' in names, 'agent.yaml must be at zip root'
    print(f'OK: {out_zip} ({len(names)} files, {total / 1024:.1f} KiB unpacked)')


if __name__ == '__main__':
    main()
