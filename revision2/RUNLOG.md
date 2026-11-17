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
| 2026-11-16 | B1 2017 V2 Eval scores for the single-device ReMASC detectors (server, inference) | `./revision2/b1/score_playback_subsets.sh` | f7d219d | 4 surviving checkpoints, seed 0 each (`checkpoint_seeds.txt`) | `revision2/b1/scores`, `eval_2017.json`, `score.log` |
| 2026-11-16 | B1 per-group analysis (local) | `btp7thSem/bin/python revision2/b1/b1_analysis.py` | this commit | 1 seed per device | `revision2/b1/paired.{md,json}` |
| 2026-11-16 | E1 compile check (user's Overleaf log, pdfTeX 14:08) | n/a | bd7d62c | n/a | no undefined refs/cites, no float warnings; one overfull hbox 1.15 pt (Table 3); 12 pages |
| 2026-11-16 | C1b scoring, 2021 PA eval 10 % draw (server) | `./revision2/c1b/run_c1b.sh` | 77b8ded | draw seed 20261116; 12 checkpoints | `revision2/c1b/{list,meta}.txt`, `scores`, `eval.json`, `run_c1b.log` |
| 2026-11-17 | C1b analysis (local) | `btp7thSem/bin/python revision2/c1b/c1b_analysis.py` | this commit | 3 seeds per detector | `revision2/c1b/c1b.{md,json}` |
| 2026-11-17 | Part D draft + trims to fit 12 pages (user's compile of bdbaddd: 13 pages) | edits to `paper/main.tex` | this commit | n/a | `revision2/D_draft.diff` (first draft) |
