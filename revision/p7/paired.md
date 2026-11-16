# P7: paired comparisons, cluster bootstrap (1000 resamples, seeds pooled)

## Mean EER (%) over 3 seeds

| System | 2017_eval | remasc_eval | 2021pa_hidden_trim | 2021pa_hidden_notrim |
|---|---|---|---|---|
| ReMASC, layers 0-4 | 15.20 | 14.47 | 25.74 | 24.38 |
| ReMASC, layers 0-12 | 17.88 | 15.05 | 25.66 | 25.63 |
| ReMASC, layer 0 | 16.61 | 13.49 | 31.83 | 30.85 |
| RLS, layers 0-4 | 15.41 | 34.51 | 39.43 | 39.40 |
| RLS, layers 0-12 | 16.51 | 33.91 | 37.81 | 40.13 |
| RLS, layer 0 | 16.06 | 37.57 | 41.64 | 40.84 |

## Paired differences

| A | B | Test | EER A | EER B | A - B | 95% CI | p |
|---|---|---|---|---|---|---|---|
| ReMASC, layers 0-12 | ReMASC, layers 0-4 | 2017_eval | 17.88 | 15.20 | +2.68 | [+1.60, +4.43] | < 0.002 |
| ReMASC, layers 0-12 | ReMASC, layers 0-4 | remasc_eval | 15.05 | 14.47 | +0.58 | [-1.00, +1.42] | 0.654 |
| ReMASC, layers 0-12 | ReMASC, layers 0-4 | 2021pa_hidden_trim | 25.66 | 25.74 | -0.07 | [-0.67, +0.41] | 0.724 |
| ReMASC, layers 0-12 | ReMASC, layers 0-4 | 2021pa_hidden_notrim | 25.63 | 24.38 | +1.25 | [+0.76, +1.71] | < 0.002 |
| ReMASC, layer 0 | ReMASC, layers 0-4 | 2017_eval | 16.61 | 15.20 | +1.41 | [-1.38, +5.98] | 0.384 |
| ReMASC, layer 0 | ReMASC, layers 0-4 | remasc_eval | 13.49 | 14.47 | -0.99 | [-2.41, +0.55] | 0.324 |
| ReMASC, layer 0 | ReMASC, layers 0-4 | 2021pa_hidden_trim | 31.83 | 25.74 | +6.09 | [+4.91, +7.14] | < 0.002 |
| ReMASC, layer 0 | ReMASC, layers 0-4 | 2021pa_hidden_notrim | 30.85 | 24.38 | +6.47 | [+5.46, +7.44] | < 0.002 |
| RLS, layers 0-12 | RLS, layers 0-4 | 2017_eval | 16.51 | 15.41 | +1.10 | [+0.13, +2.03] | 0.024 |
| RLS, layers 0-12 | RLS, layers 0-4 | remasc_eval | 33.91 | 34.51 | -0.60 | [-2.68, +1.70] | 0.450 |
| RLS, layers 0-12 | RLS, layers 0-4 | 2021pa_hidden_trim | 37.81 | 39.43 | -1.62 | [-2.52, -0.84] | < 0.002 |
| RLS, layers 0-12 | RLS, layers 0-4 | 2021pa_hidden_notrim | 40.13 | 39.40 | +0.73 | [+0.23, +1.21] | < 0.002 |
| RLS, layer 0 | RLS, layers 0-4 | 2017_eval | 16.06 | 15.41 | +0.65 | [-2.03, +3.37] | 0.654 |
| RLS, layer 0 | RLS, layers 0-4 | remasc_eval | 37.57 | 34.51 | +3.06 | [+1.69, +4.54] | < 0.002 |
| RLS, layer 0 | RLS, layers 0-4 | 2021pa_hidden_trim | 41.64 | 39.43 | +2.20 | [+0.89, +3.28] | < 0.002 |
| RLS, layer 0 | RLS, layers 0-4 | 2021pa_hidden_notrim | 40.84 | 39.40 | +1.44 | [+0.36, +2.40] | 0.014 |
