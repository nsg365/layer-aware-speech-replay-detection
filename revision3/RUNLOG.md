# Review round 3: run log

| Date | Experiment | Command | Commit | Seeds | Wall time | Output |
|---|---|---|---|---|---|---|

## Code (2026-11-19, before any run)
- E1 `revision3/e1/make_acoustic_genuine.py`, `run_e1.sh`: second hop (augment.rls.apply_channel) on the 13,398 ReplayDF originals, generator seed 20261119; 15 checkpoints scored; M-AILABS format counts.
- E2 `revision3/e2/keep_train_q{A,B,C}.txt` (5,400 genuine + 16,200 replays of one quality class each; counts per attack: AA/BA/CA 7,144/3,856/5,200, likewise B and C), `run_e2.sh` (25 epochs = 540,000 examples, full 2019 PA Dev selection).
- E3 `codebase_wavelm/augment/rls.py`: `spectral_deviation`, `spline_logmag`, part `spline` (+ `--rls_spline_targets` in train_ecapa.py); existing parts untouched (no extra random draws). `revision3/e3/deviation.py` (dry run on the Mac without the measured bank: RLS linear response median 2.34 dB, IQR [1.70, 3.12]; bass roll-off only 0.06: most of its cut-offs lie below the 300 Hz edge of the band), `run_e3.sh`. Unit test: spline filters land on their target deviations exactly.
- E4 `run_e4.sh` (seeds 1, 2 of pb1-pb4 retrained with the seed-0 settings), `estimate_2017_groups.py`.
- E5 `codebase_wavelm/train_baseline.py`: `--rls only` (AASIST on the GPU batch; LCNN per clip in the workers before the CQT, per-instance seed), `--extra_test`, `--score_only`; `run_e5.sh`. Unit test of the LCNN path with 2 workers on fake clips.
- `revision3/common.sh` logs GPU utilisation every 30 s to revision3/gpu_*.csv; `revision3/gpu_summary.sh` summarises.
- Precision: fp16 autocast for the frozen WavLM, as in every earlier run (decision 1); RLS in fp32.
