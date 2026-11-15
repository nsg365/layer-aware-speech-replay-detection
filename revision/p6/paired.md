# P6: paired comparisons, cluster bootstrap (1000 resamples, seeds pooled)

## Mean EER (%) over 3 seeds

| System | 2017_eval | remasc_eval | 2021pa_hidden_trim | 2021pa_hidden_notrim |
|---|---|---|---|---|
| Silence-matched | 34.23 | 29.56 | 34.61 | 36.34 |
| Random control | 31.21 | 30.33 | 39.69 | 38.84 |
| Trimmed baseline (5) | 34.32 | 37.40 | 45.88 | 48.69 |

## Paired differences

| A | B | Test | EER A | EER B | A - B | 95% CI | p |
|---|---|---|---|---|---|---|---|
| Silence-matched | Random control | 2017_eval | 34.23 | 31.21 | +3.02 | [+0.42, +5.73] | 0.022 |
| Silence-matched | Random control | remasc_eval | 29.56 | 30.33 | -0.77 | [-2.39, +2.08] | 0.458 |
| Silence-matched | Random control | 2021pa_hidden_trim | 34.61 | 39.69 | -5.09 | [-6.40, -3.65] | < 0.002 |
| Silence-matched | Random control | 2021pa_hidden_notrim | 36.34 | 38.84 | -2.50 | [-3.71, -1.18] | < 0.002 |
| Silence-matched | Trimmed baseline (5) | 2017_eval | 34.23 | 34.32 | -0.08 | [-6.00, +6.53] | 0.936 |
| Silence-matched | Trimmed baseline (5) | remasc_eval | 29.56 | 37.40 | -7.84 | [-13.10, -1.15] | 0.022 |
| Silence-matched | Trimmed baseline (5) | 2021pa_hidden_trim | 34.61 | 45.88 | -11.28 | [-12.99, -9.55] | < 0.002 |
| Silence-matched | Trimmed baseline (5) | 2021pa_hidden_notrim | 36.34 | 48.69 | -12.35 | [-14.16, -10.37] | < 0.002 |
| Random control | Trimmed baseline (5) | 2017_eval | 31.21 | 34.32 | -3.11 | [-9.22, +3.55] | 0.388 |
| Random control | Trimmed baseline (5) | remasc_eval | 30.33 | 37.40 | -7.07 | [-11.43, -2.17] | 0.002 |
| Random control | Trimmed baseline (5) | 2021pa_hidden_trim | 39.69 | 45.88 | -6.19 | [-7.69, -4.73] | < 0.002 |
| Random control | Trimmed baseline (5) | 2021pa_hidden_notrim | 38.84 | 48.69 | -9.85 | [-11.64, -8.10] | < 0.002 |
