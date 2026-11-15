# P5: paired comparisons, cluster bootstrap (1000 resamples, seeds pooled)

## Mean EER (%) over 3 seeds

| System | 2017_eval | remasc_eval | 2021pa_hidden_trim | 2021pa_hidden_notrim |
|---|---|---|---|---|
| Ours 2017 train, 360k (P5) | 19.48 | 38.68 | 23.55 | 22.97 |
| Ours 2017 train+dev, 360k (P5) | 9.99 | 35.18 | 30.30 | 30.20 |
| ECAPA-SB 2017 train, 90k (paper) | 21.54 | 37.64 | 29.40 | 27.82 |
| RLS only | 15.41 | 34.51 | 39.43 | 39.40 |
| Ours ReMASC Core | 16.63 | 15.68 | 26.37 | 24.99 |
| Ours 2019 PA | 34.21 | 37.58 | 46.35 | 48.63 |

## Paired differences

| A | B | Test | EER A | EER B | A - B | 95% CI | p |
|---|---|---|---|---|---|---|---|
| RLS only | Ours 2017 train, 360k (P5) | 2017_eval | 15.41 | 19.48 | -4.07 | [-12.03, +2.81] | 0.298 |
| RLS only | Ours 2017 train, 360k (P5) | remasc_eval | 34.51 | 38.68 | -4.18 | [-24.37, +8.01] | 0.668 |
| RLS only | Ours 2017 train, 360k (P5) | 2021pa_hidden_trim | 39.43 | 23.55 | +15.88 | [+14.39, +17.44] | < 0.002 |
| RLS only | Ours 2017 train, 360k (P5) | 2021pa_hidden_notrim | 39.40 | 22.97 | +16.43 | [+14.81, +18.20] | < 0.002 |
| RLS only | Ours 2017 train+dev, 360k (P5) | 2017_eval | 15.41 | 9.99 | +5.42 | [+0.27, +10.17] | 0.038 |
| RLS only | Ours 2017 train+dev, 360k (P5) | remasc_eval | 34.51 | 35.18 | -0.67 | [-19.52, +11.14] | 0.824 |
| RLS only | Ours 2017 train+dev, 360k (P5) | 2021pa_hidden_trim | 39.43 | 30.30 | +9.13 | [+7.48, +10.92] | < 0.002 |
| RLS only | Ours 2017 train+dev, 360k (P5) | 2021pa_hidden_notrim | 39.40 | 30.20 | +9.20 | [+7.65, +10.88] | < 0.002 |
| Ours 2017 train, 360k (P5) | ECAPA-SB 2017 train, 90k (paper) | 2017_eval | 19.48 | 21.54 | -2.06 | [-3.87, -0.06] | 0.048 |
| Ours 2017 train, 360k (P5) | ECAPA-SB 2017 train, 90k (paper) | remasc_eval | 38.68 | 37.64 | +1.04 | [-3.52, +3.57] | 0.728 |
| Ours 2017 train, 360k (P5) | ECAPA-SB 2017 train, 90k (paper) | 2021pa_hidden_trim | 23.55 | 29.40 | -5.85 | [-7.11, -4.62] | < 0.002 |
| Ours 2017 train, 360k (P5) | ECAPA-SB 2017 train, 90k (paper) | 2021pa_hidden_notrim | 22.97 | 27.82 | -4.84 | [-5.54, -4.16] | < 0.002 |
| Ours ReMASC Core | Ours 2017 train, 360k (P5) | 2017_eval | 16.63 | 19.48 | -2.85 | [-9.05, +2.26] | 0.314 |
| Ours ReMASC Core | Ours 2017 train, 360k (P5) | remasc_eval | 15.68 | 38.68 | -23.01 | [-35.19, -15.82] | < 0.002 |
| Ours ReMASC Core | Ours 2017 train, 360k (P5) | 2021pa_hidden_trim | 26.37 | 23.55 | +2.82 | [+1.75, +3.80] | < 0.002 |
| Ours ReMASC Core | Ours 2017 train, 360k (P5) | 2021pa_hidden_notrim | 24.99 | 22.97 | +2.01 | [+0.89, +3.05] | < 0.002 |
| Ours ReMASC Core | Ours 2017 train+dev, 360k (P5) | 2017_eval | 16.63 | 9.99 | +6.64 | [+0.47, +11.95] | 0.030 |
| Ours ReMASC Core | Ours 2017 train+dev, 360k (P5) | remasc_eval | 15.68 | 35.18 | -19.50 | [-33.81, -12.00] | < 0.002 |
| Ours ReMASC Core | Ours 2017 train+dev, 360k (P5) | 2021pa_hidden_trim | 26.37 | 30.30 | -3.93 | [-5.40, -2.63] | < 0.002 |
| Ours ReMASC Core | Ours 2017 train+dev, 360k (P5) | 2021pa_hidden_notrim | 24.99 | 30.20 | -5.22 | [-6.54, -3.95] | < 0.002 |
