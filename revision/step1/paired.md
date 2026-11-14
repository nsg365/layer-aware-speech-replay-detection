# Paired comparisons, cluster bootstrap (1000 resamples; speakers; speakers x replay configurations on 2017_eval; seeds pooled)

| A | B | Test | EER A | EER B | A - B | 95% CI | p | Claim in paper |
|---|---|---|---|---|---|---|---|---|
| ECAPA-SB ReMASC Core (3) | ECAPA-SB 2017 V2 train (3) | 2017_eval | 15.20 | 21.54 | -6.35 | [-12.56, -1.08] | 0.018 | Sec. 5 text, Table 4 |
| ECAPA-SB ReMASC Core (3) | ECAPA-SB 2017 V2 train (3) | remasc_eval | 14.47 | 37.64 | -23.17 | [-38.65, -16.11] | < 0.002 | Sec. 5 text, Table 4 |
| ECAPA-SB ReMASC Core (3) | ECAPA-SB 2017 V2 train (3) | 2021pa_hidden_trim | 25.74 | 29.40 | -3.67 | [-5.48, -1.82] | 0.002 | Sec. 5 text, Table 4 |
| ECAPA-SB ReMASC Core (3) | ECAPA-SB 2017 V2 train (3) | 2021pa_hidden_notrim | 24.38 | 27.82 | -3.44 | [-5.08, -1.92] | < 0.002 | Sec. 5 text, Table 4 |
| ECAPA-SB ReMASC Core (3) | ECAPA-SB 2019 PA (5) (5) | 2017_eval | 15.20 | 34.32 | -19.12 | [-29.36, -10.46] | < 0.002 | Sec. 5 text, Table 4 |
| ECAPA-SB ReMASC Core (3) | ECAPA-SB 2019 PA (5) (5) | remasc_eval | 14.47 | 37.40 | -22.92 | [-28.39, -20.14] | < 0.002 | Sec. 5 text, Table 4 |
| ECAPA-SB ReMASC Core (3) | ECAPA-SB 2019 PA (5) (5) | 2021pa_hidden_trim | 25.74 | 45.88 | -20.15 | [-22.40, -18.00] | < 0.002 | Sec. 5 text, Table 4 |
| ECAPA-SB ReMASC Core (3) | ECAPA-SB 2019 PA (5) (5) | 2021pa_hidden_notrim | 24.38 | 48.69 | -24.31 | [-26.16, -22.70] | < 0.002 | Sec. 5 text, Table 4 |
| ECAPA-SB ReMASC 3k (3) | ECAPA-SB 2017 V2 train (3) | 2017_eval | 16.16 | 21.54 | -5.39 | [-11.53, +0.30] | 0.070 | Sec. 5 text (size-matched) |
| AASIST ReMASC Core (3) | AASIST 2017 V2 train (3) | 2017_eval | 20.91 | 27.55 | -6.64 | [-14.03, +0.64] | 0.068 | Table 4, abstract |
| LCNN ReMASC Core (3) | LCNN 2017 V2 train (3) | 2017_eval | 44.07 | 30.77 | +13.30 | [+5.06, +22.40] | < 0.002 | Table 4, abstract |
| GMM ReMASC Core (3) | GMM 2017 V2 train (3) | 2017_eval | 26.87 | 13.98 | +12.89 | [+6.50, +17.48] | 0.002 | Table 4, abstract |
| RLS only (3) | Ours 2019 PA (3) | 2017_eval | 15.41 | 34.21 | -18.80 | [-30.52, -8.89] | < 0.002 | Sec. 6, abstract |
| RLS only (3) | Ours 2019 PA (3) | remasc_eval | 34.51 | 37.58 | -3.08 | [-14.44, +4.73] | 0.524 | Sec. 6, abstract |
| RLS only (3) | Ours 2019 PA (3) | 2021pa_hidden_trim | 39.43 | 46.35 | -6.92 | [-9.19, -4.57] | < 0.002 | Sec. 6, abstract |
| RLS only (3) | Ours 2019 PA (3) | 2021pa_hidden_notrim | 39.40 | 48.63 | -9.23 | [-11.26, -7.33] | < 0.002 | Sec. 6, abstract |
| RLS only (3) | Ours ReMASC Core (3) | 2017_eval | 15.41 | 16.63 | -1.22 | [-5.55, +3.49] | 0.674 | Sec. 6 ('as good as') |
| RLS only (3) | Ours ReMASC Core (3) | remasc_eval | 34.51 | 15.68 | +18.83 | [+10.39, +27.55] | < 0.002 | Sec. 6 ('as good as') |
| RLS only (3) | Ours ReMASC Core (3) | 2021pa_hidden_trim | 39.43 | 26.37 | +13.06 | [+11.57, +14.74] | < 0.002 | Sec. 6 ('as good as') |
| RLS only (3) | ECAPA-SB 2017 V2 train (3) | 2017_eval | 15.41 | 21.54 | -6.13 | [-13.70, +1.08] | 0.108 | Sec. 6 (different implementations) |
| RLS hop only (control) (3) | Ours 2019 PA (3) | 2017_eval | 38.04 | 34.21 | +3.82 | [-13.54, +18.47] | 0.692 | Sec. 6 ('no better than 2019 PA') |
| RLS linear only (3) | RLS only (3) | 2017_eval | 17.17 | 15.41 | +1.76 | [-4.61, +8.09] | 0.714 | Sec. 6 component ablation |
| RLS linear + non-linear (3) | RLS only (3) | 2017_eval | 15.69 | 15.41 | +0.28 | [-3.41, +3.85] | 0.972 | Sec. 6 component ablation |
| RawBoost pseudo-replays (3) | RLS only (3) | 2017_eval | 37.13 | 15.41 | +21.72 | [+14.00, +28.97] | < 0.002 | Sec. 6 RawBoost |
| RawBoost pseudo-replays (3) | RLS only (3) | remasc_eval | 51.87 | 34.51 | +17.36 | [+2.29, +28.42] | 0.008 | Sec. 6 RawBoost |
| RawBoost pseudo-replays (3) | Ours 2019 PA (3) | 2017_eval | 37.13 | 34.21 | +2.92 | [-6.39, +10.81] | 0.554 | Sec. 6 ('no better than 2019 PA') |
| 2019 PA + RawBoost aug (3) | 2019 PA + RLS (3) | 2017_eval | 28.86 | 28.38 | +0.49 | [-8.96, +7.79] | 0.886 | Sec. 6 RawBoost |
| 2019 PA + RawBoost aug (3) | 2019 PA + RLS (3) | remasc_eval | 27.59 | 35.73 | -8.14 | [-11.16, -2.87] | 0.002 | Sec. 6 RawBoost |
| 2019 PA + RawBoost aug (3) | 2019 PA + RLS (3) | 2021pa_hidden_trim | 45.18 | 36.62 | +8.56 | [+7.25, +10.03] | < 0.002 | Sec. 6 RawBoost |
| 2019 PA + RLS (3) | Ours 2019 PA (3) | 2017_eval | 28.38 | 34.21 | -5.84 | [-10.60, -1.92] | 0.008 | Sec. 6 (2019 PA Dev scores not saved for RLS runs) |
| 2019 PA + RLS (3) | Ours 2019 PA (3) | remasc_eval | 35.73 | 37.58 | -1.86 | [-5.18, +1.17] | 0.252 | Sec. 6 (2019 PA Dev scores not saved for RLS runs) |
| 2019 PA + RLS (3) | Ours 2019 PA (3) | 2021pa_hidden_trim | 36.62 | 46.35 | -9.73 | [-11.02, -8.38] | < 0.002 | Sec. 6 (2019 PA Dev scores not saved for RLS runs) |
| 2019 PA + RLS (3) | Ours 2019 PA (3) | 2021pa_hidden_notrim | 36.14 | 48.63 | -12.49 | [-13.72, -11.19] | < 0.002 | Sec. 6 (2019 PA Dev scores not saved for RLS runs) |
| ReMASC Core + RLS (3) | Ours ReMASC Core (3) | 2017_eval | 13.92 | 16.63 | -2.71 | [-5.68, +0.33] | 0.100 | Sec. 6, contributions |
| ReMASC Core + RLS (3) | Ours ReMASC Core (3) | remasc_eval | 13.43 | 15.68 | -2.25 | [-4.27, +0.34] | 0.116 | Sec. 6, contributions |
| ReMASC Core + RLS (3) | Ours ReMASC Core (3) | 2021pa_hidden_trim | 27.74 | 26.37 | +1.37 | [+0.71, +2.00] | < 0.002 | Sec. 6, contributions |
| ReMASC Core + RLS (3) | Ours ReMASC Core (3) | 2021pa_hidden_notrim | 29.54 | 24.99 | +4.55 | [+3.95, +5.25] | < 0.002 | Sec. 6, contributions |
| RLS only from ReMASC genuine (3) | RLS only (3) | 2017_eval | 20.57 | 15.41 | +5.16 | [-0.54, +10.34] | 0.072 | Sec. 6 (step F) |
| RLS only from ReMASC genuine (3) | RLS only (3) | remasc_eval | 33.08 | 34.51 | -1.43 | [-8.90, +13.18] | 0.958 | Sec. 6 (step F) |
| RLS only from ReMASC genuine (3) | RLS only (3) | 2021pa_hidden_trim | 31.43 | 39.43 | -8.01 | [-9.88, -5.98] | < 0.002 | Sec. 6 (step F) |
| RLS only, K=256 (3) | RLS only (3) | 2017_eval | 15.94 | 15.41 | +0.53 | [-0.33, +1.35] | 0.172 | Sec. 6 number of loudspeakers |
| RLS only, K=1 (3) | RLS only, K=256 (3) | 2017_eval | 35.58 | 15.94 | +19.64 | [+12.08, +29.16] | < 0.002 | Sec. 6 number of loudspeakers |
