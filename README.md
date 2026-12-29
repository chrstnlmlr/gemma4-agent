# Gemma 4 Developer Agent

Agent configurations and evaluation tooling for the Kaggle competition [Google – The Gemma 4 Developer Agent Competition](https://www.kaggle.com/competitions/gemma-4-developer-agent) (2026). Final result: **bronze medal, rank 391 of 7,139 teams (top 5.5 %)** ([certificate](https://www.kaggle.com/certification/competitions/chrstnlmlr/gemma-4-developer-agent)); scored submission is the unchanged public configuration of honghanhhh, see [Credits](#credits).

## Overview

The competition asks for an autonomous coding agent built on Gemma 4 that resolves real GitHub issues in Python repositories. A submission is not a set of predictions but a declarative agent configuration (Google ADK Agent Config: `agent.yaml`, prompts, sampling and budget settings, optionally LoRA adapters). Kaggle runs the agent on a hidden set of issues from repositories that are not public.

- **Model**: `gemma-4-31b-it-qat-w4a16-ct` (smaller variants E4B/E2B allowed from October 2026)
- **Tools**: shell commands, file read/edit/write, status, patch submission (fixed by the harness)
- **Scoring**: an issue counts as solved if the hidden tests of the original fix pass; score = share of solved issues
- **Budget**: 12 hours for all tasks on 4× NVIDIA L4, no internet

This repository contains the configurations I submitted, the scripts used to package and evaluate them, and the task lists and gold-patch checks of my local evaluation.

---

## Results

Leaderboard scores (one scoring run each). The final ranking used the two selected submissions.

| Variant | Description | Public | Private |
|---|---|---|---|
| `v1` | Sample-based agent with code-analyzer sub-agent, 5 min per task | 0.15 | 0.12 |
| **`v4`** (selected) | Public configuration by honghanhhh, unchanged (see Credits) | 0.18 | **0.17** |
| `v5` | `v4` without unused graph tools, 120 s command limit | 0.17 | 0.15 |
| **`e4b-a`** (selected) | `v5` on `gemma-4-e4b-it-qat-w4a16-ct` (small-model track) | 0.03 | **0.03** |
| `e4b-b` | `e4b-a` plus a prompt step for failed own tests | 0.01 | 0.03 |

Observations from the local evaluation:

- In the Kaggle notebook path, only **75 of 129** public tasks pass with their reference (gold) patch, and **3** pass with an empty patch. Comparisons on all 129 tasks therefore mix unsolvable and trivially solved tasks.
- Identical configurations vary noticeably between runs; differences of a few tasks on a 26-task development set or of about 0.02–0.05 on the leaderboard are within single-run noise.
- On 4× L4, most of the wall-clock time per task is spent on model generation rather than tool execution.

A public Kaggle notebook reproduces the run-to-run variability figures from result files: [reproducibility-pitfalls-companion](https://www.kaggle.com/code/chrstnlmlr/reproducibility-pitfalls-companion).

---

## Repository Structure

```text
variants/                  submitted agent configurations (each is a complete submission directory)
  v1/  v4/  v5/  e4b-a/  e4b-b/
tools/
  pack.py                  validate a variant with the official compiler and build submission.zip
  build_eval_notebook.py   build a Kaggle 4×L4 notebook that evaluates a variant on a task list
  verify_gold.py           check gold (or empty) patches against the task tests (runs inside the notebook)
  make_devset.py           draw the stratified 26-task development set
  analyze_traces.py        split per-task time into model generation and tool execution
  compare_e4b.py           paired per-task comparison of two evaluation runs
evals/
  valid_tasks.txt          75 public tasks whose gold patch passes (Kaggle notebook path)
  discriminating_tasks.txt 72 of those where the empty patch fails
  devset.txt               26-task development set
  train_tasks.txt          remaining solvable tasks (not used for evaluation)
  gold_kaggle.jsonl        gold-patch check per task (result + end of pytest output)
  empty_kaggle.jsonl       empty-patch check per task
  difficulty.csv           per-task metrics computed with swegemma.difficulty
  kaggle_image_freeze.txt  pip freeze of the scoring image used for parity checks
paper/                     paper-track writeup (Markdown, PDF, figure)
evidence/                  per-run outcomes, environment hashes, task-set definitions, recompute.py
```

---

## Reproduction

Requirements:

- Kaggle account with accepted competition rules (data and wheels come from the competition)
- Python environment with the competition wheelhouse (`adk_submission`, `swegemma`, `google-adk`)
- Kaggle CLI; evaluation runs in Kaggle notebooks on 4× L4 (counts against the GPU quota)

Package a variant:

```bash
python tools/pack.py variants/v4 dist/v4/submission.zip
```

Evaluate a variant on the development set (writes `evals/notebook/`):

```bash
python tools/build_eval_notebook.py --submission-dir variants/v4 --tasks evals/devset.txt
kaggle kernels push -p evals/notebook
```

Check gold or empty patches on CPU (`--gold`, `--gold-empty`), then compare runs:

```bash
python tools/build_eval_notebook.py --gold --tasks all
python tools/compare_e4b.py A=<results_dir_a> B=<results_dir_b>
```

---

## Paper

`paper/` contains the paper-track writeup *Reproducibility Pitfalls in Coding-Agent Evaluation: Lessons from the Gemma 4 Developer Agent Competition* as submitted on 12 November 2026 (`paper/paper.md`, `paper/paper.pdf`; also on [Kaggle](https://www.kaggle.com/competitions/gemma-4-developer-agent-paper/writeups/new-writeup-1794423283023), DOI [10.34740/kaggle/w/125596](https://doi.org/10.34740/kaggle/w/125596); not peer reviewed). `evidence/` holds its evidence package; `python3 evidence/recompute.py` recomputes the variability results from the outcome CSV with the standard library only.

---

## Data

Competition data (tasks, repository snapshots, code graphs, embeddings) is **not included** and may only be obtained from Kaggle under the competition rules. One exception: `variants/v1` is based on the official sample submission from the competition data (Apache 2.0, see [NOTICE](NOTICE)). The files in `evals/` contain only task IDs, results or metrics derived from my own runs, and the truncated end of the pytest output (up to 300 characters per task).

---

## Credits

`variants/v4` is the public configuration from [honghanhhh/gemma-4-baseline-lb-0-24](https://www.kaggle.com/code/honghanhhh/gemma-4-baseline-lb-0-24), itself based on flexonafft/gemma-4-budget-aware-coding-agent-v2. `v5`, `e4b-a` and `e4b-b` build on it. Evaluation follows the official starter notebook (ryanholbrook/getting-started-gemma-4-developer-agent).

## License

Apache License 2.0, see [LICENSE](LICENSE).
