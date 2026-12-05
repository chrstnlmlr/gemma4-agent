# Reproducibility Pitfalls in Coding-Agent Evaluation
### Lessons from the Gemma 4 Developer Agent Competition

## Abstract

In the Gemma 4 Developer Agent Competition, each task is a past code change from a Python project on GitHub. An agent built on a prescribed language model receives the change's issue or pull-request description and the repository before the change, edits the code, and returns a patch; the task is resolved if tests from the original change, hidden from the agent, then pass. In a case study of one participant's pipeline, we examined which comparisons of such scores remain interpretable when evaluation paths and infrastructure provenance are recorded. First, to check the evaluation setup rather than an agent, we applied the original code changes ("reference patches"): they passed for 75 of 129 public tasks in our evaluation path; other participants reported 43 and 119 under different protocols. Second, a harness package changed its content under an unchanged version number. Third, in three pinned runs in which the agent generated its own patches, one configuration resolved 13, 12, and 11 of the same 24 public tasks and disagreed on 3 of them (mean pairwise discrepancy 8.3 %, for this configuration and task sample). Version numbers thus did not uniquely identify harness content, and run totals concealed offsetting task-level changes.

## 1 Introduction

Coding agents receive an issue report and a code repository, edit the code, and return a patch, a set of code changes. Benchmarks such as SWE-bench build tasks from resolved issues of open-source projects and count a task as resolved if tests from the original fix pass after the patch [1]. The score depends on a pipeline, not only on the agent: an evaluation harness runs the agent loop and checks the patch in a test environment, and an inference server generates the model outputs. Faulty test environments [2], run-to-run variation [3], and poor standardisation and documentation [4], [5] can make such scores hard to interpret.

Competition participants develop by comparison: they rerun a modified agent configuration on public tasks in their own pipeline and keep the change if the score rises, while the organisers may update the harness. A higher score can then also stem from a harness update, a different test environment, or run-to-run variation. Read as an agent improvement, it can make participants keep a useless change or discard a useful one.

We report a case study, an empirical study of a contemporary phenomenon in its natural context [6], of our own pipeline in the Gemma 4 Developer Agent Competition [7], asking which comparisons remain interpretable when evaluation paths and infrastructure provenance are taken into account, and which statements remain unsupported even then.

## 2 Related Work

**Benchmark validity.** SWE-bench Verified removed tasks with underspecified issues, overly specific tests, or unreliable environments [2]; a later audit still found tests that rejected correct solutions in at least 59.4 % of an audited subset of hard Verified tasks [8]; we instead compare pass counts of given tests across the paths that run them.

**Standardisation and disclosure.** The Holistic Agent Leaderboard answers the lack of standardisation criticised in [4] with a shared harness [9]; among twelve audited benchmark papers, the agent benchmark papers disclosed less about their setups, especially harness specification and costs [5]. Content hashes, not version numbers, show whether two runs used the same harness build; they make differences detectable without removing them, and our case documents a build that changed under a fixed version number.

**Run-to-run variability.** Single scores of non-deterministic systems can reverse model comparisons [10]; comparisons need multiple trials over the sources of variation [11]. Bjarnason et al. ran ten runs per configuration on SWE-bench Verified and analysed per-task success through pass@k and pass^k, the shares of tasks resolved in at least one and in all of k runs [3]. Non-determinism persists at temperature 0, mainly through batch-dependent inference kernels [12]. Our far smaller pilot adds pinned harness contents, a fixed wall-clock budget, and task-level outcomes behind run totals, but not hidden-task scores, causal effects of build changes, or sources of non-determinism.

## 3 Case and Method

### A. Case and Research Questions

The case is our evaluation pipeline from 10 to 18 October 2026. The study was exploratory: RQ1 and RQ2 arose from the observations they concern; only the repetition pilot (RQ3) had an analysis plan written before its runs.

- **RQ1.** How did reference-patch pass counts differ between documented evaluation paths?
- **RQ2.** Did harness changes affect the interpretation of our measurements?
- **RQ3.** How much did one configuration's outcomes vary across pinned runs?

Labels mark results as measured in controlled runs with a documented, possibly amended analysis plan [M], observed in a single measurement or inspection [O], or hypothesised [H].

### B. Tasks, Agent Input, and Official Scoring

According to the competition documentation [7], tasks were mined from GitHub histories of Python projects: commits changing both code and unit tests, matched with the change's original problem description, such as an issue report. A task comprises the repository state before the change (base commit), that description (problem statement), the original code change (reference patch), and the original test change (test patch). The 129 public development tasks come from fastapi (67), rich (48), requests (13), and httpx (1); 24 of their problem statements are pull-request descriptions with template sections [O]. Official scores were computed on about 120 hidden tasks from private repositories, on four NVIDIA L4 GPUs with Docker sandboxes that participants could not inspect; reference and test patches of these tasks were withheld from participants.

Participants submitted declarative configurations (agent definition, prompts, sampling and budget settings) for the prescribed model `gemma-4-31b-it-qat-w4a16-ct`, a 31-billion-parameter model quantised to 4 bits [7]. The organisers' harness, distributed as Python packages ("wheels") in a versioned Kaggle dataset (the "wheelhouse"), compiled them into agents, ran the tasks, and checked the patches.

The agent worked in a sandbox with the repository at the base commit, without later history and with dependencies preinstalled. Besides the configuration's prompt, its first message included the problem statement, its budget, and a file listing; hints were empty for all public tasks. Through tool calls, which counted against its budget, it read and edited files and ran shell commands, including existing tests; the reference and test patches were never in its sandbox. Afterwards, the harness applied the agent's changes and then the test patch to a fresh copy of the base commit, discarding agent edits to test and configuration files, and ran pytest on the test patch's files. A task was resolved if no test failed or errored and every required test (for public tasks, the test functions in the test patch) passed unskipped [7].

### C. Our Evaluation Path

We call the combination of sandbox, source of installed dependencies, and pass criterion an evaluation path. Our local path ran the harness on public tasks in Kaggle notebooks on four L4 GPUs with a pinned container image and the harness's subprocess sandbox, which runs commands and tests as notebook processes rather than in a separate container. Model outputs came from the organisers' patched vLLM 0.19.1 inference server. To keep long conversations within the model's 32,768-token context window, the harness shortens the conversation history ("compaction") with google-adk 1.36.1, configured with a token threshold of 14,336, an event retention size of 5, a compaction interval of 5, and an overlap size of 2. Our interval of 5 followed the documentation of 25 September; later documentation uses 15.

The agent configuration "v4" was the public notebook `honghanhhh/gemma-4-baseline-lb-0-24`, version 5, unmodified: temperature 0.2, top-p 0.95, a reasoning ("thinking") budget of 4,096 tokens per step, an 8-minute cap and 28 tool calls per task, and no random seed.

In our path, we checked each task with its reference patch and, separately, with an empty patch, using the organisers' verification code. Tasks whose reference patch failed were dropped; reference-valid tasks that also passed with the empty patch were left out of the discriminating subset, because an agent that changes nothing would be counted as successful on them; two of them were in the development set and stayed in the pilot as controls. The reference check ran under wheelhouse version 30 (11 October), the empty-patch check under version 31 (16 October), both with a 300-s verification limit. We did not examine other differences between these builds.

### D. Provenance Records

Three version labels recur: wheelhouse versions 30 and 31 are versions of the organisers' Kaggle dataset; `swegemma` 0.2.11 is the version of the harness package contained in both; "v4" is our name for the agent configuration. Early notebooks attached whichever wheelhouse version was current; we reconstructed their versions from timestamps. From 17 October, we pinned the harness: each notebook recorded the sha256 hash of every wheel, which identifies its content, a digest (one hash over all wheel hashes), package versions, and GPU identifiers, and aborted if the digest differed from the value recorded in an earlier functional test.

### E. Repetition Pilot

Before the pilot, we drew 26 tasks from 74 of the 75 reference-valid tasks: the selection script excluded rich_3468 before the draw because another participant had reported that it passes with an empty patch in the public Docker sandbox [S5]. Our later empty-patch check did not confirm this in our path. The sample was stratified by repository and by the harness's difficulty tier (a heuristic from reference patch, test patch, and issue text), with proportional allocation, at least one task per stratum, and seeded random choice within strata.

We ran v4 three times on these tasks with identical bundle, task order, server settings, and wheelhouse digest, sequentially in separate Kaggle sessions with different GPU identifiers and the same driver. A wall-clock watchdog stopped run 2 after 140 minutes, before its last two tasks. For run 3 we raised this limit to 170 minutes; otherwise the notebooks were byte-identical. The two missing results were not missing at random: run 2 was slower than runs 1 and 3 (vLLM start-up 511 s versus 356 s and 348 s).

### F. Analysis

For each task, let k be the number of resolved runs out of K. The share of run pairs with different outcomes is d = 2k(K−k)/(K(K−1)); the discrepancy rate D is the mean of d over tasks. For K = 3, D = ⅔ · U, where U is the share of unstable tasks, those with mixed outcomes; in the notation of [3], D = ⅔ · (pass@3 − pass^3).

D describes the observed runs and tasks; our design does not support calibrated inference beyond them: the tasks are a stratified sample from a 74-task public pool, two results are missing for a runtime-related reason, and runs may share session-level effects such as machine speed interacting with the time cap. For illustration only, we assume that tasks are independent and identically distributed draws from a task population (independence alone is not sufficient) and that a task's runs are independent with a common success probability. The number of unstable tasks is then binomial, and the Wilson interval [13] for U, scaled by ⅔, describes its sampling uncertainty; because our design violates these assumptions, it does not guarantee 95 % coverage.

The analysis plan, written before the runs, named the 24 discriminating tasks as primary and the two empty-patch tasks as checks of verification stability. After run 2 had been stopped and inspected, and before run 3, we changed the primary analysis to all tasks with three results: 24 tasks including both empty-patch tasks; applying both rules yields 22. The primary analysis was thus not fully pre-specified, and we report both populations. Exploratory comparisons of unstable and stable tasks used the two-sided Fisher's exact test.

## 4 Results

### A. RQ1: Reference-Patch Pass Counts

In our path, the reference patch passed for 75 of 129 tasks [M] (Table 1): 31 of 67 for fastapi, 43 of 48 for rich, 1 of 13 for requests, and 0 of 1 for httpx. An empty patch passed for three tasks [M], which left 72 discriminating tasks.

**Table 1.** Reference-patch passes of the 129 public tasks in three evaluation paths.

| Evaluation path | Sandbox, dependencies, criterion | Passes | Source |
|---|---|---|---|
| Public Docker kit | Docker, provided wheels, organisers' verification | 43 | [S1] |
| Kaggle notebook (ours) | subprocess, Kaggle image, organisers' verification | 75 | this work |
| Self-built grader | own grader, PyPI, required test nodes | 119 | [S2] |

The paths behind 43 and 119 passes differ from ours in several respects at once, so the counts cannot be attributed to a single factor and do not define absolute solvability limits [O]. In the Docker kit, a missing `typing_inspection` wheel prevented fastapi from importing [S1]; our subprocess sandbox saw this package in the notebook image, a likely but untested partial explanation [H]. In the notebook path, missing test-only packages affected 21 of 67 fastapi tasks [S3].

### B. RQ2: Harness Changes

The wheelhouse moved from version 22 to version 31 between 25 September and 12 October 2026 [O]. Another participant had documented a change of ten source files under the unchanged version swegemma 0.2.7 [S4].

Version 31 shipped `swegemma` 0.2.11, as did version 30, but the wheel hashes differed (`63f054a3…` and `9ad87658…`) [O]. Five modules had changed. In version 30, the post-run pytest verification used the agent's per-command timeout, set between 60 s and 240 s in our runs; version 31 used a separate limit of 300 s. On our development set, only one task hit the verification timeout, in every run under both versions [O]. We identified no verdict difference attributable to the verification-timeout change; effects of the overall build change remain unresolved. That change also included a rebuilt vLLM wheel, and the scorer was not observable.

We withdrew our earlier report that two runs of an identical configuration disagreed on 7 of 26 tasks (27 %): having run unpinned, they used versions 30 and 31 [O] and are not a repeated measurement under fixed infrastructure. We did not show that the build change caused any discrepancy.

### C. RQ3: Outcomes Across Pinned Runs

All three pilot runs passed the digest check `421e6813…`. Across the 24 tasks with three results, runs resolved 13, 12, and 11 tasks. Three tasks were unstable, which gives D = 8.3 % [M] (Table 2, Fig. 1). Runs 1 and 2 differed on all three unstable tasks, yet their totals differed by one: run 1 resolved two tasks that run 2 missed, and run 2 resolved one that run 1 missed.

**Table 2.** Discrepancy rate D by population; intervals are illustrative (Section 3F).

| Population | Tasks | Unstable | D | Wilson interval |
|---|---|---|---|---|
| All tasks with three results (primary) | 24 | 3 | 8.3 % | 2.9–20.7 % |
| Discriminating tasks with three results | 22 | 3 | 9.1 % | 3.2–22.2 % |

The 24- and 22-task populations differ only by the two empty-patch tasks, resolved in all runs. Over all 26 tasks, D from the available runs is 7.69 %. Because the two tasks missing in run 2 were resolved in runs 1 and 3, this is the most favourable completion; with one or two missing failures, D would be 10.26 % or 12.82 %.

Two of the three unstable tasks hit the time cap in a failing run, compared with 6 of 21 stable tasks (Fisher's p = 0.25). Compaction-like drops, decreases of more than 2,000 prompt tokens between consecutive steps (traces record no compaction event), occurred in 3 of 3 unstable and 18 of 21 stable tasks (p = 1.0). With three unstable tasks, these comparisons support no conclusion [H].

![Figure 1](fig_task_heatmap.png)
*Fig. 1. Outcomes of 24 development tasks in three pinned runs; three tasks changed outcome. ✓ resolved, ✗ not resolved, T time cap hit.*

## 5 Discussion

**Same version number, same evaluation content.** Version numbers alone did not identify the harness content; file hashes did. Runs under different builds are therefore not repetitions under fixed infrastructure, though they remain comparable; whether the change affected any score remains open.

**Same task IDs, same protocol.** Because the same 129 tasks yielded 43, 75, or 119 reference passes in different paths, score differences between paths cannot be attributed to the agents alone; in our path, three tasks counted as successes without any change. Which path matches the hidden scorer, our data cannot say.

**Run totals, task-level outcomes.** Run totals varied by two tasks, but opposite changes offset each other (Section 4C). Totals remain usable for comparisons but concealed task-level changes that only task-by-task comparison revealed. The range of two tasks describes three runs, not a detection threshold; our pilot cannot tell how many runs a given difference requires.

**Limitations.** The case covers one model, one harness, and four repositories, mostly fastapi and rich, with unknown similarity to the hidden tasks. The pilot used one configuration and three runs; its primary population changed after run 2. Without a fixed seed, sampling and system non-determinism cannot be separated. Two pass counts and the earlier same-version change are unreproduced self-reports of other participants; our two checks ran under different builds, our compaction interval differed from the later documented setting, and the versions of our early runs were reconstructed from timestamps.

## 6 Conclusion

In one competition pipeline, content hashes, recorded evaluation paths, and task-level outcomes of repeated runs made differences visible that version numbers, task IDs, and run totals concealed.

**Data availability.** Our task-level pilot results and Apache-2.0 code are public in a [companion notebook](https://www.kaggle.com/code/chrstnlmlr/reproducibility-pitfalls-companion); it reproduces the run totals, task-level changes, Table 2, and missing-result scenarios of Section 4C, but not the time-cap and compaction comparisons. Environment and bundle hashes, task lists, and the harness-change description are prepared but not yet published.

**AI assistance.** This study used an AI coding assistant (Claude by Anthropic, via Claude Code). Under the author's direction and with approval of every experiment, it wrote the experiment and analysis code, ran the Kaggle runs, computed the statistics, searched and checked the cited sources, and drafted the English text. The author set the questions and scope, decided all experiments and analysis changes, reviewed results and text, and is responsible for the content. All numerical results from our own experiments were recomputed from the recorded run files. The draft was additionally checked in a separate AI-assisted review.

## References

[1] C. E. Jimenez, J. Yang, A. Wettig, S. Yao, K. Pei, O. Press, and K. Narasimhan, "SWE-bench: Can language models resolve real-world GitHub issues?," in Proc. ICLR, 2024.

[2] OpenAI, "Introducing SWE-bench Verified," 13 Aug 2024. https://openai.com/index/introducing-swe-bench-verified/

[3] B. H. Bjarnason, A. Silva, and M. Monperrus, "On randomness in agentic evals," arXiv:2602.07150, 2026.

[4] S. Kapoor, B. Stroebl, Z. S. Siegel, N. Nadgir, and A. Narayanan, "AI agents that matter," Trans. Mach. Learn. Res., 2025.

[5] M. Naser Moghadasi and F. Ghaderi, "What twelve LLM agent benchmark papers disclose about themselves: A pilot audit and an open scoring schema," arXiv:2605.21404, 2026.

[6] P. Runeson and M. Höst, "Guidelines for conducting and reporting case study research in software engineering," Empir. Softw. Eng., vol. 14, no. 2, pp. 131–164, 2009. doi:10.1007/s10664-008-9102-8

[7] Google DeepMind and Kaggle, "Gemma 4 Developer Agent Competition," competition overview, dataset description, and harness documentation (HARNESS_README.md), 2026, accessed 11 Nov 2026. https://www.kaggle.com/competitions/gemma-4-developer-agent

[8] OpenAI, "Why we no longer evaluate SWE-bench Verified," 23 Feb 2026. https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/

[9] S. Kapoor, B. Stroebl et al., "Holistic Agent Leaderboard: The missing infrastructure for AI agent evaluation," in Proc. ICLR, 2026.

[10] N. Reimers and I. Gurevych, "Reporting score distributions makes a difference: Performance study of LSTM-networks for sequence tagging," in Proc. EMNLP, 2017, pp. 338–348. doi:10.18653/v1/D17-1035

[11] X. Bouthillier, P. Delaunay, M. Bronzi, A. Trofimov, B. Nichyporuk, J. Szeto, N. Mohammadi Sepahvand, E. Raff, K. Madan, V. Voleti, S. Ebrahimi Kahou, V. Michalski, T. Arbel, C. Pal, G. Varoquaux, and P. Vincent, "Accounting for variance in machine learning benchmarks," in Proc. MLSys, vol. 3, 2021.

[12] H. He and Thinking Machines Lab, "Defeating nondeterminism in LLM inference," 10 Sep 2025. https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/

[13] E. B. Wilson, "Probable inference, the law of succession, and statistical inference," J. Amer. Statist. Assoc., vol. 22, no. 158, pp. 209–212, 1927.

## Competition Sources

Selected reports by other participants. We selected them from the 73 threads of the competition forum that we archived between 10 and 20 October 2026 and from public notebooks found in that period, because they report measurements or events bearing on our observations. The selection is not systematic. The reports are not peer-reviewed and were not reproduced by us unless stated. Forum threads: `https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/<ID>`.

[S1] mkrimenurgm, "fastapi tasks can't pass even with the gold patch," Thread 747248, 8 Oct 2026.

[S2] busyaprime, "119 of 129 sound: the Gemma 4 grader, rebuilt," Kaggle notebook, version 22. https://www.kaggle.com/code/busyaprime/119-of-129-sound-the-gemma-4-grader-rebuilt

[S3] domenicfederico, "Calibrating in a notebook? About a third of the fastapi tasks cannot pass there," Thread 750345, 17 Oct 2026.

[S4] kimdonggyu1255, "Same 314 code-graph queries, four wheelhouse builds," Thread 748323, 11 Oct 2026.

[S5] Participant (handle not recorded), "Reference patches fail for most FastAPI tasks in the public sandbox: are hidden tasks filtered?," Thread 744259, 29 Sep 2026.
