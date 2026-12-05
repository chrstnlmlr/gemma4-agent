# swegemma 0.2.11: content change between wheelhouse versions 30 and 31

| | file | sha256 |
|---|---|---|
| wheelhouse v30 (09.10.2026) | swegemma-0.2.11-py3-none-any.whl | `63f054a3d42eb6c582e2b42195f96b22f4b9ee69d6e42ae62cedeb4dd6cf5480` |
| wheelhouse v31 (12.10.2026) | swegemma-0.2.11-py3-none-any.whl | `9ad876581f3acde8ec3c369858f0834e2b9f41a3cffce3ca42f09cb090aea9d3` |

The version number is identical; the wheel has 40 entries in v30. Comparing the unpacked
wheels file by file (diff -r), five modules differ: `swegemma/budget.py`, `swegemma/config.py`,
`swegemma/context.py`, `swegemma/cli.py`, `swegemma/harness/verification.py`.

The change, described without reproducing the organisers' code:
- `budget.py`: the harness limits gain a field `verification_timeout_seconds` with default 300.
- `config.py`, `context.py`, `cli.py`: the field is threaded through the evaluation configuration
  and exposed as a command-line option.
- `harness/verification.py`: the pytest command of the post-run verification (Phase 2) used
  `command_timeout_seconds` (the agent's per-command timeout from `eval_config.yaml`) as its timeout
  in v30; in v31 it uses `verification_timeout_seconds` and falls back to the command timeout only
  if that field is unset.

`adk_submission-0.2.13` also has a different file hash in v31 (v30 `69642a13…`, v31 `f156f0bd…`),
but identical file contents (equal RECORD).

How to check: download both dataset versions of `metric/gemma-4-developer-agent-wheelhouse` (requires
competition access), compare the sha256 values above and run `diff -r` on the unpacked wheels.
We do not redistribute the wheels or their code.
