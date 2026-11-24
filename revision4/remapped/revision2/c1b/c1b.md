# C1b: ASVspoof 2021 PA full evaluation set, 10 % stratified draw (72132 clips, 67 speakers; real replays)

| Detector | EER mean ± sd | seeds | D1 | D2 | D3 | D4 | D5 | D6 | all except D4 |
|---|---|---|---|---|---|---|---|---|---|
| 2019 PA | 50.11 ± 1.87 | 49.74, 48.45, 52.14 | 42.58 | 46.59 | 56.42 | 48.79 | 54.86 | 45.34 | 49.44 |
| 2017 V2 train | 37.39 ± 0.24 | 37.13, 37.43, 37.61 | 38.82 | 40.43 | 34.55 | 30.63 | 35.78 | 40.05 | 38.39 |
| ReMASC Core | 29.97 ± 0.59 | 29.29, 30.20, 30.41 | 31.86 | 30.25 | 29.48 | 27.70 | 28.78 | 29.00 | 30.08 |
| RLS (simulation only) | 40.15 ± 0.75 | 40.61, 39.29, 40.56 | 38.12 | 43.54 | 37.52 | 38.91 | 38.88 | 40.65 | 40.28 |

## Paired differences (cluster bootstrap over speakers, seeds pooled)

| A | B | A - B | 95% CI | p |
|---|---|---|---|---|
| RLS (simulation only) | 2019 PA | -9.96 | [-12.06, -8.03] | < 0.002 |
| RLS (simulation only) | 2017 V2 train | +2.76 | [+0.99, +4.71] | 0.004 |
| RLS (simulation only) | ReMASC Core | +10.18 | [+8.67, +11.87] | < 0.002 |
| ReMASC Core | 2017 V2 train | -7.42 | [-9.21, -5.67] | < 0.002 |
| ReMASC Core | 2019 PA | -20.14 | [-21.90, -18.54] | < 0.002 |
