# Revision run log

One entry per run or analysis: date, task, command, config, git commit, seeds, output path.

| Date | Task | Command | Commit | Seeds | Output |
|---|---|---|---|---|---|
| 2026-11-14 | 0c audit (analysis, no training) | `btp7thSem/bin/python revision/audit/diag_2021_hidden.py` | d93e2a7 | seed-0 score files | `revision/audit/diag_2021_hidden.txt` |
| 2026-11-14 | 1a cluster bootstrap | `btp7thSem/bin/python revision/step1/paired_bootstrap.py` (B=1000, rng 20261114) | f26a7af (+ uncommitted step1 scripts, committed next) | all seeds of each system | `revision/step1/paired.{md,json}` |
| 2026-11-14 | 1b min t-DCF | `btp7thSem/bin/python revision/step1/tdcf_tables.py` | same | all seeds | `revision/step1/tdcf.{md,json}` |
| 2026-11-14 | 1d ReMASC without TTS | `btp7thSem/bin/python revision/step1/remasc_tts.py` | same | all seeds | `revision/step1/remasc_tts.{md,json}` |
| 2026-11-14 | 1f device R² per subset | `btp7thSem/bin/python revision/step1/device_r2.py` | same | seed means | `revision/step1/device_r2.{md,json}` |
| 2026-11-14 | 1g RLS responses figure | `btp7thSem/bin/python revision/step1/rls_response_figure.py` | same | generator seed 0 | `revision/step1/rls_responses.{pdf,png}` |
