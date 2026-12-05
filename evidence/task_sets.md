# Task sets

**Gold gate (Kaggle-notebook path).** A task is *gold-valid* if its reference patch passes the hidden
tests with the organisers' verification code in the subprocess sandbox of the Kaggle image
(run 11.10.2026, wheelhouse v30). 75 of 129.

**Empty-patch census (same path, run 16.10.2026, wheelhouse v31).** Tasks that pass with an empty
patch: fastapi_14077, fastapi_14851, requests_6644.

**Discriminating tasks** = gold-valid and not passing with an empty patch: 72. The two checks ran
under different wheelhouse builds (gold gate v30, empty-patch census v31). Both used a 300-s pytest
limit (v30: default command timeout 300 s, our gate passed no override; v31: default verification
timeout 300 s). Other differences between the builds were not examined, so the stability of this
classification across the build change is not established.

**Development set (fixed 11.10.2026, `tools/make_devset.py`).** Stratified random sample of 26 of the 75
gold-valid public tasks: strata = repository x difficulty tier (`swegemma.difficulty`), proportional
allocation with at least one task per non-empty stratum, seeded random choice (`random.Random(SEED).sample`)
inside each stratum. It is a sample of this public gold-valid pool, not of a general task population. The set was drawn once, before
any of the reported variability runs, and not changed afterwards. It contains 24 discriminating tasks
and the two empty-patch tasks `fastapi_14077` and `requests_6644`.

Development set (26): fastapi_13537, fastapi_14077, fastapi_14301, fastapi_14786, fastapi_14794, fastapi_15280, fastapi_15588, fastapi_15661, fastapi_15800, fastapi_9425, fastapi_9555, requests_6644, rich_2943, rich_3052, rich_3278, rich_3506, rich_3518, rich_3676, rich_3777, rich_3782, rich_3882, rich_3930, rich_3934, rich_4006, rich_4077, rich_4079

Gold-valid (75): fastapi_11194, fastapi_13537, fastapi_13920, fastapi_14077, fastapi_14258, fastapi_14301, fastapi_14306, fastapi_14372, fastapi_14419, fastapi_14448, fastapi_14458, fastapi_14463, fastapi_14479, fastapi_14487, fastapi_14492, fastapi_14616, fastapi_14786, fastapi_14794, fastapi_14851, fastapi_14873, fastapi_14986, fastapi_15280, fastapi_15588, fastapi_15589, fastapi_15661, fastapi_15800, fastapi_5077, fastapi_5624, fastapi_9425, fastapi_9555, fastapi_9753, requests_6644, rich_2725, rich_2943, rich_3006, rich_3043, rich_3052, rich_3061, rich_3063, rich_3067, rich_3105, rich_3180, rich_3278, rich_3454, rich_3468, rich_3470, rich_3471, rich_3472, rich_3480, rich_3506, rich_3518, rich_3521, rich_3535, rich_3675, rich_3676, rich_3718, rich_3772, rich_3777, rich_3782, rich_3882, rich_3894, rich_3905, rich_3930, rich_3934, rich_3935, rich_3938, rich_3942, rich_3944, rich_3953, rich_4006, rich_4070, rich_4075, rich_4076, rich_4077, rich_4079

Discriminating (72): fastapi_11194, fastapi_13537, fastapi_13920, fastapi_14258, fastapi_14301, fastapi_14306, fastapi_14372, fastapi_14419, fastapi_14448, fastapi_14458, fastapi_14463, fastapi_14479, fastapi_14487, fastapi_14492, fastapi_14616, fastapi_14786, fastapi_14794, fastapi_14873, fastapi_14986, fastapi_15280, fastapi_15588, fastapi_15589, fastapi_15661, fastapi_15800, fastapi_5077, fastapi_5624, fastapi_9425, fastapi_9555, fastapi_9753, rich_2725, rich_2943, rich_3006, rich_3043, rich_3052, rich_3061, rich_3063, rich_3067, rich_3105, rich_3180, rich_3278, rich_3454, rich_3468, rich_3470, rich_3471, rich_3472, rich_3480, rich_3506, rich_3518, rich_3521, rich_3535, rich_3675, rich_3676, rich_3718, rich_3772, rich_3777, rich_3782, rich_3882, rich_3894, rich_3905, rich_3930, rich_3934, rich_3935, rich_3938, rich_3942, rich_3944, rich_3953, rich_4006, rich_4070, rich_4075, rich_4076, rich_4077, rich_4079

**Correction (11.11.2026).** `tools/make_devset.py` excluded `rich_3468` (`EXCLUDE`) before stratification, so the development set was drawn from 74 of the 75 gold-valid tasks, not from all 75. The reason was a forum report (thread 744259) that the task passes with an empty patch; in our Kaggle-notebook path it did not. The lists above are unchanged.
