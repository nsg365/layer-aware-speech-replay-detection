# P5: paired comparisons, cluster bootstrap (1000 resamples, seeds pooled)

## Mean EER (%) over 3 seeds

| System | 2017_eval | remasc_eval | 2021pa_hidden_trim | 2021pa_hidden_notrim |
|---|---|---|---|---|
| Ours 2017 train, 360k (P5) | 21.89 | 36.59 | 28.70 | 27.53 |
| Ours 2017 train+dev, 360k (P5) | 9.84 | 34.83 | 32.36 | 31.88 |
| ECAPA-SB 2017 train, 90k (paper) | 21.54 | 37.64 | 29.40 | 27.82 |
| RLS only | 14.15 | 34.27 | 36.08 | 39.22 |
| Ours ReMASC Core | 15.20 | 14.47 | 25.74 | 24.38 |
| Ours 2019 PA | 35.21 | 37.46 | 46.26 | 49.06 |

## Paired differences

| A | B | Test | EER A | EER B | A - B | 95% CI | p |
|---|---|---|---|---|---|---|---|
| RLS only | Ours 2017 train, 360k (P5) | 2017_eval | 14.15 | 21.89 | -7.74 | [-15.86, -0.50] | 0.032 |
| RLS only | Ours 2017 train, 360k (P5) | remasc_eval | 34.27 | 36.59 | -2.33 | [-19.44, +7.42] | 0.768 |
| RLS only | Ours 2017 train, 360k (P5) | 2021pa_hidden_trim | 36.08 | 28.70 | +7.38 | [+5.61, +9.41] | < 0.002 |
| RLS only | Ours 2017 train, 360k (P5) | 2021pa_hidden_notrim | 39.22 | 27.53 | +11.69 | [+9.77, +13.71] | < 0.002 |
| RLS only | Ours 2017 train+dev, 360k (P5) | 2017_eval | 14.15 | 9.84 | +4.31 | [-0.26, +8.91] | 0.074 |
| RLS only | Ours 2017 train+dev, 360k (P5) | remasc_eval | 34.27 | 34.83 | -0.56 | [-19.12, +10.44] | 0.812 |
| RLS only | Ours 2017 train+dev, 360k (P5) | 2021pa_hidden_trim | 36.08 | 32.36 | +3.72 | [+2.20, +5.34] | < 0.002 |
| RLS only | Ours 2017 train+dev, 360k (P5) | 2021pa_hidden_notrim | 39.22 | 31.88 | +7.34 | [+5.63, +8.99] | < 0.002 |
| Ours 2017 train, 360k (P5) | ECAPA-SB 2017 train, 90k (paper) | 2017_eval | 21.89 | 21.54 | +0.35 | [-2.33, +3.21] | 0.818 |
| Ours 2017 train, 360k (P5) | ECAPA-SB 2017 train, 90k (paper) | remasc_eval | 36.59 | 37.64 | -1.05 | [-6.49, +3.06] | 0.636 |
| Ours 2017 train, 360k (P5) | ECAPA-SB 2017 train, 90k (paper) | 2021pa_hidden_trim | 28.70 | 29.40 | -0.71 | [-1.67, +0.18] | 0.116 |
| Ours 2017 train, 360k (P5) | ECAPA-SB 2017 train, 90k (paper) | 2021pa_hidden_notrim | 27.53 | 27.82 | -0.29 | [-1.07, +0.53] | 0.538 |
| Ours ReMASC Core | Ours 2017 train, 360k (P5) | 2017_eval | 15.20 | 21.89 | -6.69 | [-13.69, -1.00] | 0.006 |
| Ours ReMASC Core | Ours 2017 train, 360k (P5) | remasc_eval | 14.47 | 36.59 | -22.12 | [-32.37, -16.42] | < 0.002 |
| Ours ReMASC Core | Ours 2017 train, 360k (P5) | 2021pa_hidden_trim | 25.74 | 28.70 | -2.96 | [-4.34, -1.51] | 0.002 |
| Ours ReMASC Core | Ours 2017 train, 360k (P5) | 2021pa_hidden_notrim | 24.38 | 27.53 | -3.15 | [-4.71, -1.68] | < 0.002 |
| Ours ReMASC Core | Ours 2017 train+dev, 360k (P5) | 2017_eval | 15.20 | 9.84 | +5.36 | [+0.44, +9.97] | 0.032 |
| Ours ReMASC Core | Ours 2017 train+dev, 360k (P5) | remasc_eval | 14.47 | 34.83 | -20.35 | [-34.56, -13.27] | < 0.002 |
| Ours ReMASC Core | Ours 2017 train+dev, 360k (P5) | 2021pa_hidden_trim | 25.74 | 32.36 | -6.62 | [-8.14, -5.19] | < 0.002 |
| Ours ReMASC Core | Ours 2017 train+dev, 360k (P5) | 2021pa_hidden_notrim | 24.38 | 31.88 | -7.50 | [-9.24, -5.86] | < 0.002 |
