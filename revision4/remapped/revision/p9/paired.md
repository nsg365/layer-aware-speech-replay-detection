# P9: paired comparisons, cluster bootstrap (1000 resamples, seeds pooled)

## Mean EER (%) over 3 seeds

| System | 2017_eval | remasc_eval | 2021pa_hidden_trim | 2021pa_hidden_notrim |
|---|---|---|---|---|
| Wide | 19.39 | 41.60 | 39.67 | 47.63 |
| Wide + far-field room | 20.93 | 42.13 | 35.86 | 46.98 |
| Full RLS | 14.15 | 34.27 | 36.08 | 39.22 |

## Paired differences

| A | B | Test | EER A | EER B | A - B | 95% CI | p |
|---|---|---|---|---|---|---|---|
| Wide | Full RLS | 2017_eval | 19.39 | 14.15 | +5.24 | [+1.57, +8.99] | 0.010 |
| Wide | Full RLS | remasc_eval | 41.60 | 34.27 | +7.33 | [+2.42, +10.49] | 0.004 |
| Wide | Full RLS | 2021pa_hidden_trim | 39.67 | 36.08 | +3.58 | [+2.46, +4.61] | < 0.002 |
| Wide | Full RLS | 2021pa_hidden_notrim | 47.63 | 39.22 | +8.41 | [+7.16, +9.62] | < 0.002 |
| Wide + far-field room | Full RLS | 2017_eval | 20.93 | 14.15 | +6.78 | [+2.71, +10.57] | 0.002 |
| Wide + far-field room | Full RLS | remasc_eval | 42.13 | 34.27 | +7.87 | [+0.84, +10.96] | 0.020 |
| Wide + far-field room | Full RLS | 2021pa_hidden_trim | 35.86 | 36.08 | -0.22 | [-1.59, +0.91] | 0.654 |
| Wide + far-field room | Full RLS | 2021pa_hidden_notrim | 46.98 | 39.22 | +7.76 | [+6.53, +8.99] | < 0.002 |
| Wide + far-field room | Wide | 2017_eval | 20.93 | 19.39 | +1.54 | [+0.08, +3.24] | 0.032 |
| Wide + far-field room | Wide | remasc_eval | 42.13 | 41.60 | +0.53 | [-3.68, +2.53] | 0.842 |
| Wide + far-field room | Wide | 2021pa_hidden_trim | 35.86 | 39.67 | -3.80 | [-4.49, -3.16] | < 0.002 |
| Wide + far-field room | Wide | 2021pa_hidden_notrim | 46.98 | 47.63 | -0.65 | [-1.37, -0.03] | 0.036 |
