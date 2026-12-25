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
| 2026-11-14 | 1e/1g audio stats (server, CPU) | `./revision/step1/run_server_audio_stats.sh` | see server/audio_stats.log | n/a | `revision/step1/server/audio_stats.json` |
| 2026-11-14 | 1g figure with ReMASC estimates | `btp7thSem/bin/python revision/step1/rls_response_figure.py` | 000aa74 | generator seed 0 | `revision/step1/rls_responses.{pdf,png}` |
| 2026-11-14 | P3 2017 Dev + calibration scoring (server) | `./revision/p3/run_p3.sh` | 69f3ecd | checkpoints of seeds 0-2; calibration generator seed 999 | `revision/p3/scores`, `revision/p3/eval_2017dev.json` (as of 5701732: 12/12 Dev files, 2/12 calibration files; log stops at the 3rd calibration model) |
| 2026-11-14 | P5 matched-budget 2017 V2 models (server) | `./revision/p5/run_p5.sh` | 69f3ecd | 0, 1, 2 | `revision/p5/results.json`, `revision/p5/scores`, `revision/p5/run_p5.log` |
| 2026-11-15 | P5 paired bootstrap (analysis) | `btp7thSem/bin/python revision/p5/p5_analysis.py` (B=1000, rng 20261114) | 5701732 (+ this script) | all 3 seeds | `revision/p5/paired.{md,json}` |
| 2026-11-15 | P3 calibration rerun (server; the first run froze at model 3/12 and was stopped with Ctrl-C, status 130) | `python revision/p3/score_calibration.py --num_workers 4 ...` (12 checkpoints) | 69f3ecd | calibration generator seed 999 | `revision/p3/scores/*__rls_calibration.txt` (12), `revision/p3/run_p3_calib.log`; the 2 models scored in the first run reproduced their medians exactly |
| 2026-11-15 | P3 fixed-threshold cascade analysis (local) | `btp7thSem/bin/python revision/p3/fixed_thresholds.py` (sasv_per_attack.py with `--thresholds_from`; default output checked identical to `outputs/sasv_per_attack.json`) | 5701732 + this commit | 3 seeds per detector | `revision/p3/thresholds_{calib,dev2017}.json`, `per_attack_{paper,calib,dev2017}.json`, `P3_REPORT.md` |
| 2026-11-15 | P10 WavLM layer probes (server, inference only) | `./revision/p10/run_p10.sh` | c89e39e | generator seed 777, 5-fold KFold seed 777 | `revision/p10/probe.{json,md}`, `r2_bands.png`, `targets.csv`, `run_p10.log` |
| 2026-11-15 | P10 report fix (local): the band-R2 table printed its columns in the order genuine/nohop/full under the header nohop/full/genuine; probe.json and the figure were correct | `PYTHONPATH=src btp7thSem/bin/python revision/p10/probe_layers.py --pa2019_dir unused --report_only` | this commit | n/a | `revision/p10/probe.md`, `r2_bands.png` (regenerated from probe.json; scalar and detection tables unchanged) |
| 2026-11-15 | P2 RLS sub-components (server) | `./revision/p2/run_p2.sh` | 1f75fb3 | 0, 1, 2 | `revision/p2/results.json`, `revision/p2/scores`, `revision/p2/run_p2.log` |
| 2026-11-15 | P2 paired bootstrap (analysis) | `btp7thSem/bin/python revision/p2/p2_analysis.py` (B=1000, rng 20261114) | this commit | all 3 seeds | `revision/p2/paired.{md,json}` |
| 2026-11-15 | P6 silence-matched / random-control 2019 PA training (server) | `./revision/p6/run_p6.sh` | efc91c8 | 0, 1, 2 | `revision/p6/results.json`, `eval_2019dev_full.json`, `scores`, `summary.json`, `keep_*.txt`, `silence_*.tsv`; `run_p6.log` stops in seed 1 on the server too ("Nothing new to push" on 2026-11-15); the six results and the full-Dev scores are complete |
| 2026-11-15 | P6 paired bootstrap (analysis) | `btp7thSem/bin/python revision/p6/p6_analysis.py` (B=1000, rng 20261114) | this commit | all seeds | `revision/p6/paired.{md,json}` |
| 2026-11-15 | P11 measured headphones (server; AutoEq oratory1990 over-ear 7ae0f56, 515 kept, 7 test-corpus models excluded) | `./revision/p11/run_p11.sh` | c3672e7 | 0, 1, 2 | `revision/p11/results.json`, `scores`, `bank_summary.json`, `run_p11.log` |
| 2026-11-15 | P11 paired bootstrap incl. headphone-only subsets (analysis) | `btp7thSem/bin/python revision/p11/p11_analysis.py` | this commit | all seeds | `revision/p11/paired.{md,json}` |
| 2026-11-15 | P4 small vs large loudspeaker ranges (server) | `./revision/p4/run_p4.sh` | 34dd2da | 0, 1, 2 | `revision/p4/results.json`, `scores`, `run_p4.log` (runs ~35 min each beside P1 and another user's job) |
| 2026-11-15 | P4 paired bootstrap incl. per-device-group bootstrap (analysis). Deviation from the plan: per-group threshold-free EERs instead of acceptance at the P3 2017 V2 Dev thresholds, because the P4 runs have no 2017 V2 Dev scores | `btp7thSem/bin/python revision/p4/p4_analysis.py` | this commit | all seeds | `revision/p4/paired.{md,json}` |
| 2026-11-15/16 | P1 RLS range sensitivity (server) | `./revision/p1/run_p1.sh` | 34dd2da | 0, 1, 2 | `revision/p1/results.json` (8 configurations × 3 seeds, complete), `scores`; `run_p1.log` stops at treble_double seed 0 (same partial-log issue as P6) |
| 2026-11-16 | P1 paired bootstrap (analysis) | `btp7thSem/bin/python revision/p1/p1_analysis.py` | this commit | all seeds | `revision/p1/paired.{md,json}` |
| 2026-11-15/16 | P12 worst-case loudspeakers (server) | `./revision/p12/run_p12.sh` | 59c167b | 0, 1, 2 | `revision/p12/results.json`, `scores`, `run_p12.log` (complete; ~52 min per run beside P1) |
| 2026-11-16 | P12 paired bootstrap (analysis) | `btp7thSem/bin/python revision/p12/p12_analysis.py` | this commit | all seeds | `revision/p12/paired.{md,json}` |
| 2026-11-16 | P7 layer ablation under ReMASC and RLS (server) | `./revision/p7/run_p7.sh` | 52cf181 | 0, 1, 2 | `revision/p7/results.json` (12 runs), `scores`, `run_p7.log` |
| 2026-11-16 | P8a single-seed Table 3 rows (server) | `./revision/p8/run_p8.sh a` | 52cf181 | 1, 2 (seed 0 from outputs/ecapa_results.json) | `revision/p8/results.json` (4 runs), `scores`; bi-resolution LCNN seeds 1-2 FAILED: outputs/cqt_cache no longer exists on the server; row stays a single run |
| 2026-11-16 | P8b device ablation to 3 seeds (server) | `./revision/p8/run_p8.sh b` | 52cf181 | 1, 2 (+ 0 for the two added pairs) | `revision/p8/ablation_results.{json,csv}` (80 runs, 0 failed) |
| 2026-11-16 | P8b analysis (local): merged ablation, R², figure | `btp7thSem/bin/python revision/p8/p8b_analysis.py` | this commit | all seeds | `revision/p8/ablation_merged.csv`, `p8b.{md,json}`, `paper/figures/diversity_ablation.png` (reference line for 2017 V2 train fixed from 23.18 to the Table 4 value 21.54) |
| 2026-11-16 | P9 wider RLS (server) | `./revision/p9/run_p9.sh` | 52cf181 | 0, 1, 2 | `revision/p9/results.json` (6 runs), `scores`, `run_p9.log` |
| 2026-11-16 | P7 and P9 paired bootstrap (analysis) | `btp7thSem/bin/python revision/p7/p7_analysis.py`; `... revision/p9/p9_analysis.py` | this commit | all seeds | `revision/p7/paired.{md,json}`, `revision/p9/paired.{md,json}` |
