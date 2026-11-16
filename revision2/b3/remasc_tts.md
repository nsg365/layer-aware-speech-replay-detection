# B3: ReMASC Eval EER (%) with and without the TTS speaker's replays (2,118 genuine; 14,162 / 5,306 replays)

| Table | System | Seeds | All replays | Without TTS | Change |
|---|---|---|---|---|---|
| Table 3 | ECAPA | 2019 PA | 5 | 37.40 ± 1.98 | 32.64 ± 0.87 | -4.76 |
| Table 3 | ECAPA | 2017 V2 train | 3 | 37.64 ± 1.77 | 32.99 ± 0.88 | -4.65 |
| Table 3 | ECAPA | ReMASC, 3k | 3 | 19.83 ± 3.34 | 12.32 ± 1.72 | -7.51 |
| Table 3 | ECAPA | ReMASC Core | 3 | 14.47 ± 0.49 | 8.72 ± 1.62 | -5.75 |
| Table 3 | AASIST | 2019 PA | 3 | 52.70 ± 1.63 | 40.95 ± 0.64 | -11.75 |
| Table 3 | AASIST | 2017 V2 train | 3 | 45.58 ± 0.86 | 38.36 ± 1.83 | -7.22 |
| Table 3 | AASIST | ReMASC, 3k | 3 | 20.90 ± 1.00 | 13.95 ± 0.64 | -6.95 |
| Table 3 | AASIST | ReMASC Core | 3 | 17.99 ± 0.43 | 11.04 ± 0.83 | -6.95 |
| Table 3 | LCNN | 2019 PA | 3 | 51.35 ± 4.46 | 49.13 ± 2.41 | -2.22 |
| Table 3 | LCNN | 2017 V2 train | 3 | 46.47 ± 0.73 | 35.63 ± 1.73 | -10.84 |
| Table 3 | LCNN | ReMASC, 3k | 3 | 18.85 ± 0.80 | 12.17 ± 0.82 | -6.68 |
| Table 3 | LCNN | ReMASC Core | 3 | 18.16 ± 0.93 | 9.16 ± 0.13 | -9.00 |
| Table 3 | GMM | 2019 PA | 3 | 47.73 ± 2.71 | 45.58 ± 2.04 | -2.15 |
| Table 3 | GMM | 2017 V2 train | 3 | 42.11 ± 2.45 | 39.45 ± 0.74 | -2.66 |
| Table 3 | GMM | ReMASC, 3k | 3 | 29.65 ± 1.85 | 30.68 ± 1.43 | +1.03 |
| Table 3 | GMM | ReMASC Core | 3 | 29.13 ± 0.13 | 27.83 ± 0.26 | -1.30 |
| Table 5 | Reference: 2019 PA | 3 | 37.58 ± 1.83 | 34.50 ± 1.80 | -3.08 |
| Table 5 | Reference: ReMASC Core | 3 | 15.68 ± 0.42 | 8.85 ± 1.05 | -6.83 |
| Table 5 | Reference: 2017 V2 train (360k) | 3 | 38.68 ± 1.87 | 34.06 ± 1.57 | -4.62 |
| Table 5 | Reference: 2017 V2 train + dev (360k) | 3 | 35.18 ± 0.99 | 36.00 ± 1.20 | +0.82 |
| Table 5 | Second hop only (control) | 3 | 40.81 ± 3.07 | 46.07 ± 1.07 | +5.26 |
| Table 5 | Non-linearity only | 3 | 47.37 ± 1.24 | 46.43 ± 0.73 | -0.94 |
| Table 5 | Linear response only | 3 | 36.48 ± 0.55 | 32.77 ± 1.70 | -3.71 |
| Table 5 | bass roll-off only | 3 | 47.49 ± 0.65 | 46.21 ± 0.96 | -1.28 |
| Table 5 | treble roll-off only | 3 | 45.66 ± 0.37 | 45.50 ± 0.55 | -0.16 |
| Table 5 | resonances only | 3 | 39.20 ± 1.23 | 34.65 ± 2.49 | -4.55 |
| Table 5 | bass + treble roll-off | 3 | 45.83 ± 0.41 | 43.38 ± 1.28 | -2.45 |
| Table 5 | control: first-order high-pass | 3 | 47.66 ± 1.74 | 46.22 ± 1.47 | -1.44 |
| Table 5 | Linear + non-linearity | 3 | 34.89 ± 0.71 | 33.13 ± 0.50 | -1.76 |
| Table 5 | Full RLS | 3 | 34.51 ± 1.56 | 32.80 ± 1.12 | -1.71 |
| Table 5 | RawBoost instead of the loudspeaker | 3 | 51.87 ± 0.42 | 40.98 ± 0.45 | -10.89 |
| Table 5 | Measured headphones instead of the loudspeaker | 3 | 42.44 ± 2.49 | 39.09 ± 0.90 | -3.35 |
| Table 5 | Half measured headphones, half RLS | 3 | 45.78 ± 1.30 | 42.48 ± 1.20 | -3.30 |
| Table 5 | Small-loudspeaker ranges only | 3 | 41.19 ± 0.85 | 36.72 ± 1.00 | -4.47 |
| Table 5 | Large-loudspeaker ranges only | 3 | 35.44 ± 0.88 | 39.37 ± 0.33 | +3.93 |
| Table 5 | Full RLS, half worst-case | 3 | 32.03 ± 1.79 | 30.39 ± 0.62 | -1.64 |
| Table 5 | Wider: bass to 40 Hz, treble rise | 3 | 39.20 ± 1.41 | 37.26 ± 2.18 | -1.94 |
| Table 5 | Wider + far-field room | 3 | 40.50 ± 0.67 | 36.56 ± 1.20 | -3.94 |
| Table 5 | 2019 PA + RawBoost augmentation | 3 | 27.59 ± 1.61 | 27.65 ± 1.65 | +0.06 |
| Table 5 | 2019 PA + RLS (added) | 3 | 35.73 ± 2.30 | 33.49 ± 1.78 | -2.24 |
| Table 5 | ReMASC Core + RLS (added) | 3 | 13.43 ± 1.37 | 8.13 ± 0.37 | -5.30 |
| Table 5 | Simulation only from ReMASC Core genuine clips | 3 | 33.08 ± 0.99 | 40.78 ± 0.98 | +7.70 |
