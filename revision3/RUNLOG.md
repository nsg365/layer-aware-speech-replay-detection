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
| 2026-11-19 | E3 | `ecapa_wavlm_L0-4_c512_trim40_rlsonly_spl` | d0b3bb9 | 0 | 30 min | revision3/e3/ |
| 2026-11-19 | E3 | `ecapa_wavlm_L0-4_c512_trim40_rlsonly_spl_seed1` | d0b3bb9 | 1 | 43 min | revision3/e3/ |
| 2026-11-19 | E2 | `ecapa_wavlm_L0-4_c512_trim40_e2qC` | d0b3bb9 | 0 | 66 min | revision3/e2/ |
| 2026-11-19 | E3 | `ecapa_wavlm_L0-4_c512_trim40_rlsonly_spl_seed2` | d0b3bb9 | 2 | 50 min | revision3/e3/ |
| 2026-11-19 | E4 | `trainremasc_ecapa_sb_wavlm_L0-4_c512_trim40_pb1_n1300_seed1` | d0b3bb9 | 1 | 4 min | revision3/e4/ |
| 2026-11-19 | E4 | `trainremasc_ecapa_sb_wavlm_L0-4_c512_trim40_pb1_n1300_seed2` | d0b3bb9 | 2 | 4 min | revision3/e4/ |
| 2026-11-19 | E4 | `trainremasc_ecapa_sb_wavlm_L0-4_c512_trim40_pb2_n1300_seed1` | d0b3bb9 | 1 | 4 min | revision3/e4/ |
| 2026-11-19 | E4 | `trainremasc_ecapa_sb_wavlm_L0-4_c512_trim40_pb2_n1300_seed2` | d0b3bb9 | 2 | 4 min | revision3/e4/ |
| 2026-11-19 | E4 | `trainremasc_ecapa_sb_wavlm_L0-4_c512_trim40_pb3_n1300_seed1` | d0b3bb9 | 1 | 4 min | revision3/e4/ |
| 2026-11-19 | E4 | `trainremasc_ecapa_sb_wavlm_L0-4_c512_trim40_pb3_n1300_seed2` | d0b3bb9 | 2 | 4 min | revision3/e4/ |
| 2026-11-19 | E4 | `trainremasc_ecapa_sb_wavlm_L0-4_c512_trim40_pb4_n1300_seed1` | d0b3bb9 | 1 | 4 min | revision3/e4/ |
| 2026-11-19 | E4 | `trainremasc_ecapa_sb_wavlm_L0-4_c512_trim40_pb4_n1300_seed2` | d0b3bb9 | 2 | 4 min | revision3/e4/ |
| 2026-11-19 | E2 | `ecapa_wavlm_L0-4_c512_trim40_e2qC_seed1` | d0b3bb9 | 1 | 76 min | revision3/e2/ |
| 2026-11-19 | E2 | `ecapa_wavlm_L0-4_c512_trim40_e2qC_seed2` | d0b3bb9 | 2 | 57 min | revision3/e2/ |
| 2026-11-19 | E5 | `lcnn_trim40_rlsonly` | d0b3bb9 | 0 | 114 min | revision3/e5/ |
| 2026-11-19 | E2 | `ecapa_wavlm_L0-4_c512_trim40_e2qB` | d0b3bb9 | 0 | 65 min | revision3/e2/ |
| 2026-11-19 | E2 | `ecapa_wavlm_L0-4_c512_trim40_e2qB_seed1` | d0b3bb9 | 1 | 65 min | revision3/e2/ |
| 2026-11-19 | E5 | `lcnn_trim40_rlsonly_seed1` | d0b3bb9 | 1 | 113 min | revision3/e5/ |
| 2026-11-19 | E2 | `ecapa_wavlm_L0-4_c512_trim40_e2qB_seed2` | d0b3bb9 | 2 | 52 min | revision3/e2/ |
| 2026-11-19 | E2 | `ecapa_wavlm_L0-4_c512_trim40_e2qA` | d0b3bb9 | 0 | 72 min | revision3/e2/ |
| 2026-11-20 | E2 | `ecapa_wavlm_L0-4_c512_trim40_e2qA_seed1` | d0b3bb9 | 1 | 75 min | revision3/e2/ |
| 2026-11-20 | E2 | `ecapa_wavlm_L0-4_c512_trim40_e2qA_seed2` | d0b3bb9 | 2 | 75 min | revision3/e2/ |
| 2026-11-20 | E5 | `aasist_trim40_rlsonly` | d0b3bb9 | 0 | 210 min | revision3/e5/ |
| 2026-11-20 | E5 | `aasist_trim40_rlsonly_seed1` | d0b3bb9 | 1 | 97 min | revision3/e5/ |
| 2026-11-20 | E5 | `aasist_trim40_rlsonly_seed2` | d0b3bb9 | 2 | 97 min | revision3/e5/ |

## 2026-11-20 checks after the first pass
- **E3 failed (not a result):** all three spline-control runs diverged (layer weights NaN, every EER 100.00 = NaN scores). Cause, reproduced on the Mac: natural cubic splines through nearly coincident random knots gave spikes up to ~1e6 dB in a few draws (1 in 2,000 non-finite after the minimum-phase step). Fix (before any usable E3 number existed): knot positions as uniform order statistics in ln-frequency with a minimum spacing of 0.1 (~1/7 octave), result clipped to [-120, +30] dB; 5,000 test draws: none non-finite, 30 (0.6 %) touch a clip limit (almost all outside 300-7000 Hz), every in-band deviation equals its target. Failed outputs kept in revision3/e3/failed_nan/. The deviation table (E3a) is unaffected.
- **E5 LCNN seed 2 killed** (`Killed`, run_e5_lcnn.log, 2026-11-19 ~22:45, during 2019 PA Dev scoring of an early epoch; most likely host memory with E2 running beside it). Rerun.
- GPU utilisation (revision3/gpu_*.csv): 94-100 % mean in every script, so the two streams shared the GPU rather than adding throughput (wall times per run roughly doubled: E2 52-76 min vs ~37 estimated).
| 2026-11-20 | E3 | `ecapa_wavlm_L0-4_c512_trim40_rlsonly_spl` | ccbae54 | 0 | 16 min | revision3/e3/ |
| 2026-11-20 | E3 | `ecapa_wavlm_L0-4_c512_trim40_rlsonly_spl_seed1` | ccbae54 | 1 | 16 min | revision3/e3/ |
| 2026-11-20 | E3 | `ecapa_wavlm_L0-4_c512_trim40_rlsonly_spl_seed2` | ccbae54 | 2 | 16 min | revision3/e3/ |
| 2026-11-20 | E5 | `lcnn_trim40_rlsonly_seed2` | ccbae54 | 2 | 96 min | revision3/e5/ |

## 2026-11-20 analyses (local; Mac, analysis only)
- E1 `revision3/e1/e1_analysis.py` -> e1.md/json. Replay scores identical to C1a (max diff 0.0; control 0.0012 = scoring noise). Acoustic genuine: 2019 PA 9.51 ± 0.53, 2017 V2 15.05, ReMASC 14.16, RLS 12.09 ± 2.08, second-hop control 79.50. Rule A triggered mechanically (control - RLS +67.41 [+63.08, +71.93]); the control is below chance because the genuine clips now carry the exact synthetic hop it learned as replay evidence. RLS - 2019 PA +2.58 [+0.74, +4.47]: with acoustic genuine clips 2019 PA, not RLS, is best. M-AILABS originals: WAV PCM_16 (13,292 at 16 kHz, 57 at 22.05 kHz, 49 at 44.1 kHz).
- E2 `revision3/e2/e2_analysis.py` -> e2.md/json. 2017 V2: A 34.13, B 23.45, C 22.32 (RLS 15.41, 2019 PA 34.21). C - RLS +6.91 [-0.78, +16.42] (not significant): rule "close" triggered (wide interval).
- E4 `revision3/e4/e4_analysis.py` -> e4.md/json. Spearman distance vs per-group EER rho -0.268 [-0.544, +0.140], permutation p 0.258 (20 points): phrase removed.
- E6 `revision3/e6/literature.md` (numbers from the papers' own tables).
- (after the 12:26 pull: E3 rerun, LCNN seed 2)
- E3 `revision3/e3/e3_analysis.py` -> e3.md/json, e3_deviation_eer.{pdf,png}. Spline control 28.79 ± 2.05 on 2017 V2 vs linear response only 17.17 ± 1.14: +11.62 [-0.18, +22.90], p 0.056; ReMASC +4.66 [-1.21, +11.88]. Neither branch of the rule (>= 5 points but not significant): the "loudspeaker-like shape" claim does not stand as written.
- E5 `revision3/e5/e5_analysis.py` -> e5.md/json, final (3 seeds each). 2017 V2: AASIST -3.07 [-9.65, +3.53], LCNN -3.60 [-12.59, +4.54]; neither significantly better on 2017 V2, none significantly worse anywhere: advice scoped to the learned front-ends tested.
