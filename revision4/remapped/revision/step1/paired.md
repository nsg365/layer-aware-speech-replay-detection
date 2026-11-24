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
| RLS only (3) | Ours 2019 PA (3) | 2017_eval | 14.15 | 35.21 | -21.06 | [-31.40, -11.93] | < 0.002 | Sec. 6, abstract |
| RLS only (3) | Ours 2019 PA (3) | remasc_eval | 34.27 | 37.46 | -3.19 | [-14.29, +4.67] | 0.564 | Sec. 6, abstract |
| RLS only (3) | Ours 2019 PA (3) | 2021pa_hidden_trim | 36.08 | 46.26 | -10.18 | [-12.46, -8.00] | < 0.002 | Sec. 6, abstract |
| RLS only (3) | Ours 2019 PA (3) | 2021pa_hidden_notrim | 39.22 | 49.06 | -9.84 | [-11.88, -7.91] | < 0.002 | Sec. 6, abstract |
| RLS only (3) | Ours ReMASC Core (3) | 2017_eval | 14.15 | 15.20 | -1.05 | [-4.44, +3.19] | 0.736 | Sec. 6 ('as good as') |
| RLS only (3) | Ours ReMASC Core (3) | remasc_eval | 34.27 | 14.47 | +19.79 | [+11.64, +27.83] | < 0.002 | Sec. 6 ('as good as') |
| RLS only (3) | Ours ReMASC Core (3) | 2021pa_hidden_trim | 36.08 | 25.74 | +10.35 | [+8.84, +12.01] | < 0.002 | Sec. 6 ('as good as') |
| RLS only (3) | ECAPA-SB 2017 V2 train (3) | 2017_eval | 14.15 | 21.54 | -7.39 | [-14.78, -0.11] | 0.046 | Sec. 6 (different implementations) |
| RLS hop only (control) (3) | Ours 2019 PA (3) | 2017_eval | 37.77 | 35.21 | +2.56 | [-14.54, +17.52] | 0.824 | Sec. 6 ('no better than 2019 PA') |
| RLS linear only (3) | RLS only (3) | 2017_eval | 16.95 | 14.15 | +2.80 | [-3.45, +7.40] | 0.478 | Sec. 6 component ablation |
| RLS linear + non-linear (3) | RLS only (3) | 2017_eval | 14.62 | 14.15 | +0.47 | [-2.93, +4.05] | 0.916 | Sec. 6 component ablation |
| RawBoost pseudo-replays (3) | RLS only (3) | 2017_eval | 36.68 | 14.15 | +22.53 | [+15.07, +29.46] | < 0.002 | Sec. 6 RawBoost |
| RawBoost pseudo-replays (3) | RLS only (3) | remasc_eval | 50.72 | 34.27 | +16.45 | [+0.99, +27.78] | 0.024 | Sec. 6 RawBoost |
| RawBoost pseudo-replays (3) | Ours 2019 PA (3) | 2017_eval | 36.68 | 35.21 | +1.47 | [-6.51, +9.59] | 0.738 | Sec. 6 ('no better than 2019 PA') |
| 2019 PA + RawBoost aug (3) | 2019 PA + RLS (3) | 2017_eval | 27.66 | 32.66 | -5.00 | [-13.23, +2.61] | 0.266 | Sec. 6 RawBoost |
| 2019 PA + RawBoost aug (3) | 2019 PA + RLS (3) | remasc_eval | 28.20 | 38.10 | -9.90 | [-14.14, -2.85] | 0.006 | Sec. 6 RawBoost |
| 2019 PA + RawBoost aug (3) | 2019 PA + RLS (3) | 2021pa_hidden_trim | 44.68 | 39.96 | +4.72 | [+3.40, +6.19] | < 0.002 | Sec. 6 RawBoost |
| 2019 PA + RLS (3) | Ours 2019 PA (3) | 2017_eval | 32.66 | 35.21 | -2.54 | [-6.74, +1.75] | 0.242 | Sec. 6 (2019 PA Dev scores not saved for RLS runs) |
| 2019 PA + RLS (3) | Ours 2019 PA (3) | remasc_eval | 38.10 | 37.46 | +0.64 | [-3.90, +6.30] | 0.710 | Sec. 6 (2019 PA Dev scores not saved for RLS runs) |
| 2019 PA + RLS (3) | Ours 2019 PA (3) | 2021pa_hidden_trim | 39.96 | 46.26 | -6.30 | [-7.66, -5.14] | < 0.002 | Sec. 6 (2019 PA Dev scores not saved for RLS runs) |
| 2019 PA + RLS (3) | Ours 2019 PA (3) | 2021pa_hidden_notrim | 38.01 | 49.06 | -11.05 | [-12.24, -9.86] | < 0.002 | Sec. 6 (2019 PA Dev scores not saved for RLS runs) |
| ReMASC Core + RLS (3) | Ours ReMASC Core (3) | 2017_eval | 14.00 | 15.20 | -1.19 | [-3.75, +1.41] | 0.394 | Sec. 6, contributions |
| ReMASC Core + RLS (3) | Ours ReMASC Core (3) | remasc_eval | 13.66 | 14.47 | -0.81 | [-1.76, +0.74] | 0.356 | Sec. 6, contributions |
| ReMASC Core + RLS (3) | Ours ReMASC Core (3) | 2021pa_hidden_trim | 26.74 | 25.74 | +1.01 | [+0.35, +1.56] | 0.006 | Sec. 6, contributions |
| ReMASC Core + RLS (3) | Ours ReMASC Core (3) | 2021pa_hidden_notrim | 27.27 | 24.38 | +2.89 | [+2.22, +3.52] | < 0.002 | Sec. 6, contributions |
| RLS only from ReMASC genuine (3) | RLS only (3) | 2017_eval | 19.88 | 14.15 | +5.73 | [+0.57, +10.20] | 0.028 | Sec. 6 (step F) |
| RLS only from ReMASC genuine (3) | RLS only (3) | remasc_eval | 33.81 | 34.27 | -0.46 | [-9.14, +14.40] | 0.764 | Sec. 6 (step F) |
| RLS only from ReMASC genuine (3) | RLS only (3) | 2021pa_hidden_trim | 31.68 | 36.08 | -4.40 | [-6.05, -2.78] | < 0.002 | Sec. 6 (step F) |
| RLS only, K=256 (3) | RLS only (3) | 2017_eval | 15.15 | 14.15 | +1.00 | [+0.07, +1.97] | 0.036 | Sec. 6 number of loudspeakers |
| RLS only, K=1 (3) | RLS only, K=256 (3) | 2017_eval | 36.00 | 15.15 | +20.85 | [+13.58, +29.59] | < 0.002 | Sec. 6 number of loudspeakers |
