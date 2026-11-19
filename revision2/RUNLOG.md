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

## 2026-11-17 C1a stage 1 finished, stage 2 written
- Stage 1 (server, 10:28:29): ReplayDF commit 7e9b4124, 26,400 bona fide replay files (`benign/`), 52,910 meta.csv lines over all setups, `wav/` 11 GB. Listings in `revision2/c1a/listing/`. meta.csv (`|`-separated) gives `original_file` (the M-AILABS path, e.g. `de_DE/by_book/...`) for every replay, so the pairing replay <-> original is exact, not inferred.
- Stage 2 scripts: `revision2/c1a/prepare_c1a.py` (plan / extract / convert) and `revision2/c1a/run_c1a.sh` (plus scoring of the same 12 checkpoints as C1b, `--extra_test replaydf_bonafide`). M-AILABS archives are streamed and only the needed originals are written; both classes are converted to 16 kHz mono; any missing or unreadable file stops the run (the scorer would otherwise silently score zeros). Tested on a 2-file fake set on the Mac (plan, extract from a .tgz, 48 kHz stereo -> 16 kHz mono, resume). Not run on real data yet.

## 2026-11-17/18 C1a stage 2, first run (server, commit d7c0470)
- Pairing: 26,400 bona fide replays, 109 setups (240-480 replays each), 13,398 unique originals (each replayed in 1-10 setups); 4,400 replays per language (de, en, es, fr, it, pl); 33 loudspeakers, 30 microphones. Archive sizes (bytes): de_DE 21.18e9, en_UK 3.72e9, en_US 8.02e9, es_ES 8.87e9, fr_FR 15.87e9, it_IT 10.17e9, pl_PL 4.56e9.
- de_DE, en_UK, en_US, es_ES: all needed originals found by path (curl exit 23 after the early stop is expected). fr_FR: 0 of 2,266 found by path after reading all 90,438 members, so the run stopped as designed.
- Fix: a second match on the file name (only names unique among the needed files), NFC-normalised on both sides, with every match and how it was made written to `revision2/c1a/matched_<LANG>.tsv`. Rerun resumes at fr_FR.
- Second run (f219b92, 2026-11-18 12:09): fr_FR stream broke (curl 18, connection closed with 0.70 GB of 15.87 GB left; tarfile ReadError), so it is unknown whether the file-name match found anything. Change: remaining archives are downloaded to disk with resume (curl -C -, up to 20 tries, size checked against Content-Length), read from the file, deleted after; the extractor prints archive path examples as soon as it starts and its summary survives a truncated archive.
- Third run (eb63f67, 2026-11-18 17:30 to 11-19 ~01:25): fr_FR downloaded to disk (one drop, resumed); 2,152 of 2,266 fr_FR originals were already on disk from the broken second run (written before the stream died, so not in matched_fr_FR.tsv), the remaining 114 matched by file name. The fr_FR archive has no by_book/ level (e.g. `fr_FR/mix/sous_les_mers/wavs/...`), so all fr_FR matches are by file name, restricted to names unique among the needed files. it_IT (2,347) and pl_PL (2,238) matched by path. Convert then stopped at "duplicate file ids" before converting anything: replay ids were `replay/<uid>/<file name>`.
- Fix: replay ids are the full ReplayDF path (`replay/<uid>/benign/<lang>/<name>`); exact duplicate meta.csv rows are kept once with the count logged; the same recording with conflicting rows stops the run.
