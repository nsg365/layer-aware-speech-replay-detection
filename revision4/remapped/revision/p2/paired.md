# P2: paired comparisons, cluster bootstrap (1000 resamples, seeds pooled)

## Mean EER (%) over 3 seeds

| System | 2017_eval | remasc_eval | 2021pa_hidden_trim | 2021pa_hidden_notrim |
|---|---|---|---|---|
| Bass only | 23.18 | 46.57 | 54.19 | 59.96 |
| Treble only | 46.44 | 45.63 | 48.42 | 39.29 |
| Resonances only | 29.17 | 38.09 | 44.84 | 44.07 |
| Bass + treble | 25.57 | 46.44 | 54.58 | 42.46 |
| High-pass control | 32.85 | 54.00 | 56.12 | 57.94 |
| Linear only (all three) | 16.95 | 36.86 | 46.82 | 41.58 |
| Full RLS | 14.15 | 34.27 | 36.08 | 39.22 |
| Ours 2019 PA | 35.21 | 37.46 | 46.26 | 49.06 |

## Paired differences

| A | B | Test | EER A | EER B | A - B | 95% CI | p |
|---|---|---|---|---|---|---|---|
| Bass only | Linear only (all three) | 2017_eval | 23.18 | 16.95 | +6.23 | [+1.36, +14.83] | 0.018 |
| Bass only | Linear only (all three) | remasc_eval | 46.57 | 36.86 | +9.71 | [+4.65, +21.52] | < 0.002 |
| Bass only | Linear only (all three) | 2021pa_hidden_trim | 54.19 | 46.82 | +7.38 | [+5.71, +9.09] | < 0.002 |
| Bass only | Linear only (all three) | 2021pa_hidden_notrim | 59.96 | 41.58 | +18.38 | [+16.81, +20.14] | < 0.002 |
| Treble only | Linear only (all three) | 2017_eval | 46.44 | 16.95 | +29.49 | [+17.85, +41.71] | < 0.002 |
| Treble only | Linear only (all three) | remasc_eval | 45.63 | 36.86 | +8.77 | [+4.09, +18.02] | < 0.002 |
| Treble only | Linear only (all three) | 2021pa_hidden_trim | 48.42 | 46.82 | +1.60 | [-1.09, +4.31] | 0.220 |
| Treble only | Linear only (all three) | 2021pa_hidden_notrim | 39.29 | 41.58 | -2.29 | [-4.22, -0.51] | 0.012 |
| Resonances only | Linear only (all three) | 2017_eval | 29.17 | 16.95 | +12.22 | [+3.16, +22.59] | 0.006 |
| Resonances only | Linear only (all three) | remasc_eval | 38.09 | 36.86 | +1.23 | [-4.72, +8.23] | 0.732 |
| Resonances only | Linear only (all three) | 2021pa_hidden_trim | 44.84 | 46.82 | -1.98 | [-3.62, -0.06] | 0.044 |
| Resonances only | Linear only (all three) | 2021pa_hidden_notrim | 44.07 | 41.58 | +2.49 | [+1.00, +4.20] | 0.002 |
| Bass + treble | Linear only (all three) | 2017_eval | 25.57 | 16.95 | +8.62 | [+5.61, +12.56] | < 0.002 |
| Bass + treble | Linear only (all three) | remasc_eval | 46.44 | 36.86 | +9.58 | [+6.69, +15.06] | < 0.002 |
| Bass + treble | Linear only (all three) | 2021pa_hidden_trim | 54.58 | 46.82 | +7.76 | [+6.24, +9.19] | < 0.002 |
| Bass + treble | Linear only (all three) | 2021pa_hidden_notrim | 42.46 | 41.58 | +0.88 | [-0.03, +1.86] | 0.064 |
| High-pass control | Linear only (all three) | 2017_eval | 32.85 | 16.95 | +15.90 | [+8.64, +23.33] | < 0.002 |
| High-pass control | Linear only (all three) | remasc_eval | 54.00 | 36.86 | +17.14 | [+9.38, +31.39] | < 0.002 |
| High-pass control | Linear only (all three) | 2021pa_hidden_trim | 56.12 | 46.82 | +9.31 | [+6.78, +12.01] | < 0.002 |
| High-pass control | Linear only (all three) | 2021pa_hidden_notrim | 57.94 | 41.58 | +16.36 | [+14.54, +18.40] | < 0.002 |
| High-pass control | Bass only | 2017_eval | 32.85 | 23.18 | +9.66 | [+0.30, +15.94] | 0.046 |
| High-pass control | Bass only | remasc_eval | 54.00 | 46.57 | +7.43 | [+2.57, +14.75] | 0.002 |
| High-pass control | Bass only | 2021pa_hidden_trim | 56.12 | 54.19 | +1.93 | [-0.17, +4.19] | 0.072 |
| High-pass control | Bass only | 2021pa_hidden_notrim | 57.94 | 59.96 | -2.02 | [-3.01, -0.89] | < 0.002 |
| Bass only | Ours 2019 PA | 2017_eval | 23.18 | 35.21 | -12.02 | [-26.13, +4.91] | 0.186 |
| Bass only | Ours 2019 PA | remasc_eval | 46.57 | 37.46 | +9.11 | [+5.97, +16.05] | < 0.002 |
| Bass only | Ours 2019 PA | 2021pa_hidden_trim | 54.19 | 46.26 | +7.93 | [+6.12, +9.58] | < 0.002 |
| Bass only | Ours 2019 PA | 2021pa_hidden_notrim | 59.96 | 49.06 | +10.90 | [+9.59, +12.28] | < 0.002 |
| Resonances only | Ours 2019 PA | 2017_eval | 29.17 | 35.21 | -6.04 | [-12.29, -0.43] | 0.040 |
| Resonances only | Ours 2019 PA | remasc_eval | 38.09 | 37.46 | +0.63 | [-8.57, +7.93] | 0.896 |
| Resonances only | Ours 2019 PA | 2021pa_hidden_trim | 44.84 | 46.26 | -1.43 | [-3.17, +0.34] | 0.112 |
| Resonances only | Ours 2019 PA | 2021pa_hidden_notrim | 44.07 | 49.06 | -4.99 | [-6.52, -3.25] | < 0.002 |
