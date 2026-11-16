# P1: paired comparisons, cluster bootstrap (1000 resamples, seeds pooled)

## Mean EER (%) over 3 seeds

| System | 2017_eval | remasc_eval | 2021pa_hidden_trim | 2021pa_hidden_notrim |
|---|---|---|---|---|
| bass_half | 18.10 | 37.35 | 35.78 | 41.72 |
| bass_double | 15.58 | 32.91 | 41.10 | 37.40 |
| treble_half | 15.21 | 34.22 | 39.41 | 39.45 |
| treble_double | 15.36 | 34.86 | 38.74 | 38.89 |
| peaks_half | 19.39 | 36.84 | 42.88 | 40.36 |
| peaks_double | 15.28 | 34.78 | 34.61 | 37.72 |
| nonlin_half | 15.17 | 33.96 | 39.81 | 39.44 |
| nonlin_double | 17.03 | 36.46 | 37.99 | 38.42 |
| Full RLS | 15.41 | 34.51 | 39.43 | 39.40 |

## Paired differences

| A | B | Test | EER A | EER B | A - B | 95% CI | p |
|---|---|---|---|---|---|---|---|
| bass_half | Full RLS | 2017_eval | 18.10 | 15.41 | +2.69 | [-0.18, +5.52] | 0.070 |
| bass_half | Full RLS | remasc_eval | 37.35 | 34.51 | +2.84 | [-0.73, +6.07] | 0.178 |
| bass_half | Full RLS | 2021pa_hidden_trim | 35.78 | 39.43 | -3.65 | [-4.41, -2.90] | < 0.002 |
| bass_half | Full RLS | 2021pa_hidden_notrim | 41.72 | 39.40 | +2.32 | [+1.55, +3.12] | < 0.002 |
| bass_double | Full RLS | 2017_eval | 15.58 | 15.41 | +0.17 | [-2.62, +3.21] | 0.844 |
| bass_double | Full RLS | remasc_eval | 32.91 | 34.51 | -1.60 | [-3.69, +0.81] | 0.286 |
| bass_double | Full RLS | 2021pa_hidden_trim | 41.10 | 39.43 | +1.67 | [+1.10, +2.15] | < 0.002 |
| bass_double | Full RLS | 2021pa_hidden_notrim | 37.40 | 39.40 | -2.00 | [-2.58, -1.56] | < 0.002 |
| treble_half | Full RLS | 2017_eval | 15.21 | 15.41 | -0.20 | [-0.89, +0.51] | 0.566 |
| treble_half | Full RLS | remasc_eval | 34.22 | 34.51 | -0.29 | [-0.62, +0.55] | 0.700 |
| treble_half | Full RLS | 2021pa_hidden_trim | 39.41 | 39.43 | -0.02 | [-0.32, +0.24] | 0.750 |
| treble_half | Full RLS | 2021pa_hidden_notrim | 39.45 | 39.40 | +0.05 | [-0.18, +0.24] | 0.680 |
| treble_double | Full RLS | 2017_eval | 15.36 | 15.41 | -0.05 | [-0.39, +0.72] | 0.660 |
| treble_double | Full RLS | remasc_eval | 34.86 | 34.51 | +0.35 | [-0.36, +0.99] | 0.476 |
| treble_double | Full RLS | 2021pa_hidden_trim | 38.74 | 39.43 | -0.69 | [-1.11, -0.35] | < 0.002 |
| treble_double | Full RLS | 2021pa_hidden_notrim | 38.89 | 39.40 | -0.51 | [-0.70, -0.19] | < 0.002 |
| peaks_half | Full RLS | 2017_eval | 19.39 | 15.41 | +3.98 | [+1.62, +5.61] | < 0.002 |
| peaks_half | Full RLS | remasc_eval | 36.84 | 34.51 | +2.33 | [+0.51, +5.80] | 0.012 |
| peaks_half | Full RLS | 2021pa_hidden_trim | 42.88 | 39.43 | +3.45 | [+2.61, +4.06] | < 0.002 |
| peaks_half | Full RLS | 2021pa_hidden_notrim | 40.36 | 39.40 | +0.96 | [+0.35, +1.40] | < 0.002 |
| peaks_double | Full RLS | 2017_eval | 15.28 | 15.41 | -0.13 | [-1.70, +1.48] | 0.904 |
| peaks_double | Full RLS | remasc_eval | 34.78 | 34.51 | +0.27 | [-3.57, +2.53] | 0.850 |
| peaks_double | Full RLS | 2021pa_hidden_trim | 34.61 | 39.43 | -4.82 | [-5.59, -4.15] | < 0.002 |
| peaks_double | Full RLS | 2021pa_hidden_notrim | 37.72 | 39.40 | -1.68 | [-2.39, -0.96] | < 0.002 |
| nonlin_half | Full RLS | 2017_eval | 15.17 | 15.41 | -0.24 | [-1.14, +0.57] | 0.560 |
| nonlin_half | Full RLS | remasc_eval | 33.96 | 34.51 | -0.55 | [-1.01, +0.20] | 0.160 |
| nonlin_half | Full RLS | 2021pa_hidden_trim | 39.81 | 39.43 | +0.37 | [-0.14, +0.73] | 0.180 |
| nonlin_half | Full RLS | 2021pa_hidden_notrim | 39.44 | 39.40 | +0.04 | [-0.26, +0.32] | 0.824 |
| nonlin_double | Full RLS | 2017_eval | 17.03 | 15.41 | +1.62 | [+0.54, +2.29] | 0.004 |
| nonlin_double | Full RLS | remasc_eval | 36.46 | 34.51 | +1.95 | [+0.68, +3.12] | < 0.002 |
| nonlin_double | Full RLS | 2021pa_hidden_trim | 37.99 | 39.43 | -1.44 | [-1.94, -1.08] | < 0.002 |
| nonlin_double | Full RLS | 2021pa_hidden_notrim | 38.42 | 39.40 | -0.98 | [-1.29, -0.70] | < 0.002 |
