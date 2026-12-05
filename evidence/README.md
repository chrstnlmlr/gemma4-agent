# Evidence package: Reproducibility Pitfalls in Coding-Agent Evaluation

Prepared 18.10.2026, updated 19.10.2026; published with the paper after the paper-track submission. Generated from our own run artefacts (the generating script reads private run directories and is not included); `recompute.py` needs only `stage1_outcomes.csv`.

| File | Content | Basis |
|---|---|---|
| `stage1_outcomes.csv` | Variability pilot: one row per task and run (78 rows, including 2 missing results of run 2): resolved, duration, time-cap hit, compaction-like prompt-token drops (heuristic), tokens, tool calls, verification exit code | raw result files of the three runs |
| `environment.json` | Agent configuration (versioned source and file hashes), model, container image, wheelhouse version, sha256 of every wheel, digest and its definition, package versions, GPUs per run, server and harness settings, notebook hashes and their only difference | run manifests, repository |
| `harness_change.md` | swegemma 0.2.11 content change v30 → v31: both wheel hashes, changed modules, behaviour before and after | binary comparison of our two wheel copies |
| `recompute.py` | Recomputes D, the intervals, Table 1 and the missing-result scenarios from the CSV | standard library only |
| `task_sets.md` | Gold gate, empty-patch census, discriminating tasks, development-set selection rule and lists | result files of the gate runs, `tools/make_devset.py` |

**Verified from raw data vs. taken from documentation:**
- **From raw data:** every value in `stage1_outcomes.csv`; the wheel hashes and the digest (computed inside each run); the v31 swegemma hash; the notebook hashes; the task lists.
- **Reconstructed:** the v30 swegemma wheel is our local copy, downloaded on 09.10.2026. We assign it to wheelhouse v30 by date: v29 shipped 0.2.10, v30 introduced 0.2.11.
- **Heuristic (ours):** the column `compaction_drops` counts *compaction-like prompt-token drops*, i.e. decreases of more than 2,000 prompt tokens between consecutive steps. The traces carry no explicit compaction event, so this is an indirect indicator, not an observed compaction.
- **Digest:** the LoRA functional test (17.10.2026) ran without an expected digest and recorded `421e6813…`; the three variability runs were gated on that value and aborted on mismatch.
- **Gates under different builds:** gold gate under wheelhouse v30 (11.10.), empty-patch census under v31 (16.10.); both with a 300-s pytest limit; other build differences not examined (see `task_sets.md`).

**What is deliberately not included (competition rules: Competition Data must not be made available to non-participants):**
- task texts, patches, traces, test output;
- the organisers' wheels or code (wheelhouse licence: unknown).

Task identifiers and our own verdicts are included. Whether this is acceptable before the end of the competition is a judgement call for the author.

**Synthetic companion notebook (`companion/`):** It demonstrates the statistical method on synthetic data. **It does not reproduce the empirical results**; they are recomputed from `stage1_outcomes.csv` with `evidence/recompute.py` (standard library only).
