# P2: paired comparisons, cluster bootstrap (1000 resamples, seeds pooled)

## Mean EER (%) over 3 seeds

| System | 2017_eval | remasc_eval | 2021pa_hidden_trim | 2021pa_hidden_notrim |
|---|---|---|---|---|
| Bass only | 23.45 | 47.49 | 58.23 | 57.46 |
| Treble only | 46.75 | 45.66 | 48.39 | 39.21 |
| Resonances only | 27.32 | 39.20 | 44.56 | 42.61 |
| Bass + treble | 24.68 | 45.83 | 55.12 | 42.07 |
| High-pass control | 31.08 | 47.66 | 56.12 | 59.38 |
| Linear only (all three) | 17.17 | 36.48 | 49.45 | 40.76 |
| Full RLS | 15.41 | 34.51 | 39.43 | 39.40 |
| Ours 2019 PA | 34.21 | 37.58 | 46.35 | 48.63 |

## Paired differences

| A | B | Test | EER A | EER B | A - B | 95% CI | p |
|---|---|---|---|---|---|---|---|
| Bass only | Linear only (all three) | 2017_eval | 23.45 | 17.17 | +6.28 | [+1.42, +13.25] | 0.016 |
| Bass only | Linear only (all three) | remasc_eval | 47.49 | 36.48 | +11.01 | [+5.73, +22.91] | < 0.002 |
| Bass only | Linear only (all three) | 2021pa_hidden_trim | 58.23 | 49.45 | +8.78 | [+7.01, +10.51] | < 0.002 |
| Bass only | Linear only (all three) | 2021pa_hidden_notrim | 57.46 | 40.76 | +16.70 | [+15.11, +18.48] | < 0.002 |
| Treble only | Linear only (all three) | 2017_eval | 46.75 | 17.17 | +29.58 | [+16.64, +42.27] | < 0.002 |
| Treble only | Linear only (all three) | remasc_eval | 45.66 | 36.48 | +9.18 | [+4.51, +17.96] | < 0.002 |
| Treble only | Linear only (all three) | 2021pa_hidden_trim | 48.39 | 49.45 | -1.06 | [-3.64, +1.51] | 0.380 |
| Treble only | Linear only (all three) | 2021pa_hidden_notrim | 39.21 | 40.76 | -1.55 | [-3.40, +0.18] | 0.074 |
| Resonances only | Linear only (all three) | 2017_eval | 27.32 | 17.17 | +10.14 | [-0.43, +21.73] | 0.066 |
| Resonances only | Linear only (all three) | remasc_eval | 39.20 | 36.48 | +2.72 | [-3.87, +9.71] | 0.506 |
| Resonances only | Linear only (all three) | 2021pa_hidden_trim | 44.56 | 49.45 | -4.89 | [-6.68, -2.95] | < 0.002 |
| Resonances only | Linear only (all three) | 2021pa_hidden_notrim | 42.61 | 40.76 | +1.86 | [+0.30, +3.55] | 0.024 |
| Bass + treble | Linear only (all three) | 2017_eval | 24.68 | 17.17 | +7.51 | [+4.47, +11.52] | < 0.002 |
| Bass + treble | Linear only (all three) | remasc_eval | 45.83 | 36.48 | +9.35 | [+6.56, +14.67] | < 0.002 |
| Bass + treble | Linear only (all three) | 2021pa_hidden_trim | 55.12 | 49.45 | +5.67 | [+4.11, +7.07] | < 0.002 |
| Bass + treble | Linear only (all three) | 2021pa_hidden_notrim | 42.07 | 40.76 | +1.31 | [+0.30, +2.20] | 0.018 |
| High-pass control | Linear only (all three) | 2017_eval | 31.08 | 17.17 | +13.91 | [+5.84, +22.50] | < 0.002 |
| High-pass control | Linear only (all three) | remasc_eval | 47.66 | 36.48 | +11.17 | [+5.99, +22.89] | < 0.002 |
| High-pass control | Linear only (all three) | 2021pa_hidden_trim | 56.12 | 49.45 | +6.67 | [+3.92, +9.60] | < 0.002 |
| High-pass control | Linear only (all three) | 2021pa_hidden_notrim | 59.38 | 40.76 | +18.62 | [+16.58, +20.81] | < 0.002 |
| High-pass control | Bass only | 2017_eval | 31.08 | 23.45 | +7.63 | [-0.66, +11.42] | 0.064 |
| High-pass control | Bass only | remasc_eval | 47.66 | 47.49 | +0.16 | [-1.24, +1.62] | 0.918 |
| High-pass control | Bass only | 2021pa_hidden_trim | 56.12 | 58.23 | -2.11 | [-4.17, -0.02] | 0.048 |
| High-pass control | Bass only | 2021pa_hidden_notrim | 59.38 | 57.46 | +1.92 | [+0.66, +2.99] | 0.002 |
| Bass only | Ours 2019 PA | 2017_eval | 23.45 | 34.21 | -10.77 | [-26.56, +5.54] | 0.202 |
| Bass only | Ours 2019 PA | remasc_eval | 47.49 | 37.58 | +9.91 | [+7.19, +14.96] | < 0.002 |
| Bass only | Ours 2019 PA | 2021pa_hidden_trim | 58.23 | 46.35 | +11.88 | [+10.26, +13.51] | < 0.002 |
| Bass only | Ours 2019 PA | 2021pa_hidden_notrim | 57.46 | 48.63 | +8.82 | [+7.61, +10.12] | < 0.002 |
| Resonances only | Ours 2019 PA | 2017_eval | 27.32 | 34.21 | -6.90 | [-14.79, -0.65] | 0.026 |
| Resonances only | Ours 2019 PA | remasc_eval | 39.20 | 37.58 | +1.62 | [-7.57, +7.25] | 0.834 |
| Resonances only | Ours 2019 PA | 2021pa_hidden_trim | 44.56 | 46.35 | -1.79 | [-3.72, +0.25] | 0.100 |
| Resonances only | Ours 2019 PA | 2021pa_hidden_notrim | 42.61 | 48.63 | -6.02 | [-7.61, -4.18] | < 0.002 |
