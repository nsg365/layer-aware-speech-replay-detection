# P1: paired comparisons, cluster bootstrap (1000 resamples, seeds pooled)

## Mean EER (%) over 3 seeds

| System | 2017_eval | remasc_eval | 2021pa_hidden_trim | 2021pa_hidden_notrim |
|---|---|---|---|---|
| bass_half | 17.28 | 36.19 | 33.59 | 41.23 |
| bass_double | 14.76 | 33.27 | 38.09 | 35.66 |
| treble_half | 13.70 | 33.50 | 37.03 | 38.39 |
| treble_double | 13.81 | 33.87 | 37.74 | 38.86 |
| peaks_half | 18.00 | 35.82 | 40.80 | 40.56 |
| peaks_double | 14.79 | 32.84 | 32.93 | 38.14 |
| nonlin_half | 13.48 | 32.79 | 36.81 | 38.19 |
| nonlin_double | 14.23 | 34.75 | 34.85 | 38.62 |
| Full RLS | 14.15 | 34.27 | 36.08 | 39.22 |

## Paired differences

| A | B | Test | EER A | EER B | A - B | 95% CI | p |
|---|---|---|---|---|---|---|---|
| bass_half | Full RLS | 2017_eval | 17.28 | 14.15 | +3.13 | [-0.06, +5.99] | 0.064 |
| bass_half | Full RLS | remasc_eval | 36.19 | 34.27 | +1.92 | [-2.22, +5.68] | 0.522 |
| bass_half | Full RLS | 2021pa_hidden_trim | 33.59 | 36.08 | -2.49 | [-3.05, -1.92] | < 0.002 |
| bass_half | Full RLS | 2021pa_hidden_notrim | 41.23 | 39.22 | +2.01 | [+1.05, +2.87] | < 0.002 |
| bass_double | Full RLS | 2017_eval | 14.76 | 14.15 | +0.61 | [-1.58, +3.04] | 0.568 |
| bass_double | Full RLS | remasc_eval | 33.27 | 34.27 | -1.00 | [-2.70, +1.05] | 0.478 |
| bass_double | Full RLS | 2021pa_hidden_trim | 38.09 | 36.08 | +2.01 | [+1.40, +2.63] | < 0.002 |
| bass_double | Full RLS | 2021pa_hidden_notrim | 35.66 | 39.22 | -3.55 | [-4.15, -3.02] | < 0.002 |
| treble_half | Full RLS | 2017_eval | 13.70 | 14.15 | -0.45 | [-1.03, +0.12] | 0.124 |
| treble_half | Full RLS | remasc_eval | 33.50 | 34.27 | -0.76 | [-1.10, -0.16] | 0.012 |
| treble_half | Full RLS | 2021pa_hidden_trim | 37.03 | 36.08 | +0.94 | [+0.64, +1.23] | < 0.002 |
| treble_half | Full RLS | 2021pa_hidden_notrim | 38.39 | 39.22 | -0.83 | [-1.09, -0.61] | < 0.002 |
| treble_double | Full RLS | 2017_eval | 13.81 | 14.15 | -0.34 | [-0.95, +0.46] | 0.452 |
| treble_double | Full RLS | remasc_eval | 33.87 | 34.27 | -0.39 | [-1.06, +0.42] | 0.440 |
| treble_double | Full RLS | 2021pa_hidden_trim | 37.74 | 36.08 | +1.66 | [+1.29, +1.98] | < 0.002 |
| treble_double | Full RLS | 2021pa_hidden_notrim | 38.86 | 39.22 | -0.36 | [-0.54, -0.14] | 0.002 |
| peaks_half | Full RLS | 2017_eval | 18.00 | 14.15 | +3.85 | [+1.81, +5.52] | < 0.002 |
| peaks_half | Full RLS | remasc_eval | 35.82 | 34.27 | +1.55 | [-0.03, +4.80] | 0.058 |
| peaks_half | Full RLS | 2021pa_hidden_trim | 40.80 | 36.08 | +4.71 | [+4.02, +5.41] | < 0.002 |
| peaks_half | Full RLS | 2021pa_hidden_notrim | 40.56 | 39.22 | +1.34 | [+0.80, +1.82] | < 0.002 |
| peaks_double | Full RLS | 2017_eval | 14.79 | 14.15 | +0.64 | [-1.25, +2.87] | 0.586 |
| peaks_double | Full RLS | remasc_eval | 32.84 | 34.27 | -1.42 | [-4.70, +1.10] | 0.266 |
| peaks_double | Full RLS | 2021pa_hidden_trim | 32.93 | 36.08 | -3.15 | [-3.90, -2.42] | < 0.002 |
| peaks_double | Full RLS | 2021pa_hidden_notrim | 38.14 | 39.22 | -1.08 | [-2.00, -0.18] | 0.022 |
| nonlin_half | Full RLS | 2017_eval | 13.48 | 14.15 | -0.67 | [-1.47, -0.09] | 0.026 |
| nonlin_half | Full RLS | remasc_eval | 32.79 | 34.27 | -1.47 | [-1.83, -0.84] | < 0.002 |
| nonlin_half | Full RLS | 2021pa_hidden_trim | 36.81 | 36.08 | +0.73 | [+0.24, +1.15] | 0.004 |
| nonlin_half | Full RLS | 2021pa_hidden_notrim | 38.19 | 39.22 | -1.03 | [-1.38, -0.65] | < 0.002 |
| nonlin_double | Full RLS | 2017_eval | 14.23 | 14.15 | +0.08 | [-0.80, +0.78] | 0.756 |
| nonlin_double | Full RLS | remasc_eval | 34.75 | 34.27 | +0.48 | [-0.40, +1.99] | 0.244 |
| nonlin_double | Full RLS | 2021pa_hidden_trim | 34.85 | 36.08 | -1.23 | [-1.76, -0.71] | < 0.002 |
| nonlin_double | Full RLS | 2021pa_hidden_notrim | 38.62 | 39.22 | -0.60 | [-0.83, -0.30] | < 0.002 |
