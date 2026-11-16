# Review round 2 run log

| Date | Item | Command | Commit | Seeds / inputs | Outputs |
|---|---|---|---|---|---|
| 2026-11-16 | Part A fact checks (no run) | sources listed in PART_A.md | 4080d95 | n/a | `revision2/PART_A.md` |
| 2026-11-16 | B3 ReMASC Eval with/without TTS, all Table 3/5 rows (local) | `btp7thSem/bin/python revision2/b3/remasc_tts2.py` | this commit | all seeds | `revision2/b3/remasc_tts.{md,json}` |
| 2026-11-16 | B4 min t-DCF, all Table 3/5 rows (local) | `btp7thSem/bin/python revision2/b4/tdcf2.py` | this commit | all seeds | `revision2/b4/tdcf.{md,json}` |
| 2026-11-16 | B2 matched operating points + 2017 sweep (local) | `btp7thSem/bin/python revision2/b2/matched_thresholds.py` | this commit | 3 seeds × 4 detectors; thresholds from 2017 V2 Dev genuine clips | `revision2/b2/{B2.md,thresholds_dev9x.json,per_attack_dev9x.json,sweep_2017.{pdf,png,json}}` |
| 2026-11-16 | B5 response figure with ranges (local) | `btp7thSem/bin/python revision2/b5/rls_responses_ranges.py` | this commit | generator seed 0 | `revision2/b5/rls_responses_ranges.{pdf,png}` |
| 2026-11-16 | E2/E6 static source checks (local) | `btp7thSem/bin/python revision2/e2/check_source.py` | this commit | n/a | `revision2/e2/findings.md` (1 false positive: `\cmidrule{4-7}`) |
| 2026-11-16 | E5 number audit (local) | `btp7thSem/bin/python revision2/e5/number_audit.py` | this commit | n/a | `revision2/e5/audit.md` |
| pending | B1 2017 V2 Eval scores for the single-device ReMASC detectors (server, inference, ~10 min) | `./revision2/b1/score_playback_subsets.sh` | | 12 checkpoints | `revision2/b1/scores`, `eval_2017.json` |
