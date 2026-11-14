# ReMASC Eval EER (%) with and without the TTS speaker's replays

2118 genuine; 14162 replayed, 5306 without speaker 0.

| System | Seeds | All replays | Without TTS speaker | Change |
|---|---|---|---|---|
| ECAPA | 2019 PA | 5 | 37.40 ± 1.98 | 32.64 ± 0.87 | -4.76 |
| ECAPA | 2017 V2 train | 3 | 37.64 ± 1.77 | 32.99 ± 0.88 | -4.65 |
| ECAPA | ReMASC, 3k | 3 | 19.83 ± 3.34 | 12.32 ± 1.72 | -7.51 |
| ECAPA | ReMASC Core | 3 | 14.47 ± 0.49 | 8.72 ± 1.62 | -5.75 |
| AASIST | 2019 PA | 3 | 52.70 ± 1.63 | 40.95 ± 0.64 | -11.75 |
| AASIST | 2017 V2 train | 3 | 45.58 ± 0.86 | 38.36 ± 1.83 | -7.22 |
| AASIST | ReMASC, 3k | 3 | 20.90 ± 1.00 | 13.95 ± 0.64 | -6.95 |
| AASIST | ReMASC Core | 3 | 17.99 ± 0.43 | 11.04 ± 0.83 | -6.95 |
| LCNN | 2019 PA | 3 | 51.35 ± 4.46 | 49.13 ± 2.41 | -2.22 |
| LCNN | 2017 V2 train | 3 | 46.47 ± 0.73 | 35.63 ± 1.73 | -10.84 |
| LCNN | ReMASC, 3k | 3 | 18.85 ± 0.80 | 12.17 ± 0.82 | -6.68 |
| LCNN | ReMASC Core | 3 | 18.16 ± 0.93 | 9.16 ± 0.13 | -9.00 |
| GMM | 2019 PA | 3 | 47.73 ± 2.71 | 45.58 ± 2.04 | -2.15 |
| GMM | 2017 V2 train | 3 | 42.11 ± 2.45 | 39.45 ± 0.74 | -2.66 |
| GMM | ReMASC, 3k | 3 | 29.65 ± 1.85 | 30.68 ± 1.43 | +1.03 |
| GMM | ReMASC Core | 3 | 29.13 ± 0.13 | 27.83 ± 0.26 | -1.30 |
| Table 6 | Reference: 2019 PA | 3 | 37.58 ± 1.83 | 34.50 ± 1.80 | -3.08 |
| Table 6 | Reference: ReMASC Core | 3 | 15.68 ± 0.42 | 8.85 ± 1.05 | -6.83 |
| Table 6 | Second hop only (control) | 3 | 40.81 ± 3.07 | 46.07 ± 1.07 | +5.26 |
| Table 6 | Non-linearity only | 3 | 47.37 ± 1.24 | 46.43 ± 0.73 | -0.94 |
| Table 6 | Linear response only | 3 | 36.48 ± 0.55 | 32.77 ± 1.70 | -3.71 |
| Table 6 | Linear + non-linearity | 3 | 34.89 ± 0.71 | 33.13 ± 0.50 | -1.76 |
| Table 6 | Full RLS | 3 | 34.51 ± 1.56 | 32.80 ± 1.12 | -1.71 |
| Table 6 | RawBoost instead of the loudspeaker | 3 | 51.87 ± 0.42 | 40.98 ± 0.45 | -10.89 |
| Table 6 | 2019 PA + RawBoost augmentation | 3 | 27.59 ± 1.61 | 27.65 ± 1.65 | +0.06 |
| Table 6 | 2019 PA + RLS | 3 | 35.73 ± 2.30 | 33.49 ± 1.78 | -2.24 |
| Table 6 | ReMASC Core + RLS | 3 | 13.43 ± 1.37 | 8.13 ± 0.37 | -5.30 |
| Table 6 | RLS only from ReMASC genuine | 3 | 33.08 ± 0.99 | 40.78 ± 0.98 | +7.70 |
