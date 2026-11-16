# P9: paired comparisons, cluster bootstrap (1000 resamples, seeds pooled)

## Mean EER (%) over 3 seeds

| System | 2017_eval | remasc_eval | 2021pa_hidden_trim | 2021pa_hidden_notrim |
|---|---|---|---|---|
| Wide | 17.20 | 39.20 | 40.71 | 47.05 |
| Wide + far-field room | 18.44 | 40.50 | 36.16 | 48.93 |
| Full RLS | 15.41 | 34.51 | 39.43 | 39.40 |

## Paired differences

| A | B | Test | EER A | EER B | A - B | 95% CI | p |
|---|---|---|---|---|---|---|---|
| Wide | Full RLS | 2017_eval | 17.20 | 15.41 | +1.79 | [-0.11, +4.14] | 0.064 |
| Wide | Full RLS | remasc_eval | 39.20 | 34.51 | +4.70 | [+0.75, +7.49] | 0.008 |
| Wide | Full RLS | 2021pa_hidden_trim | 40.71 | 39.43 | +1.28 | [+0.24, +2.23] | 0.012 |
| Wide | Full RLS | 2021pa_hidden_notrim | 47.05 | 39.40 | +7.65 | [+6.60, +8.68] | < 0.002 |
| Wide + far-field room | Full RLS | 2017_eval | 18.44 | 15.41 | +3.03 | [+0.27, +5.90] | 0.030 |
| Wide + far-field room | Full RLS | remasc_eval | 40.50 | 34.51 | +5.99 | [+0.85, +8.94] | 0.016 |
| Wide + far-field room | Full RLS | 2021pa_hidden_trim | 36.16 | 39.43 | -3.27 | [-4.31, -2.23] | < 0.002 |
| Wide + far-field room | Full RLS | 2021pa_hidden_notrim | 48.93 | 39.40 | +9.53 | [+8.36, +10.72] | < 0.002 |
| Wide + far-field room | Wide | 2017_eval | 18.44 | 17.20 | +1.24 | [-0.15, +2.75] | 0.098 |
| Wide + far-field room | Wide | remasc_eval | 40.50 | 39.20 | +1.30 | [-1.46, +2.90] | 0.572 |
| Wide + far-field room | Wide | 2021pa_hidden_trim | 36.16 | 40.71 | -4.55 | [-5.20, -3.77] | < 0.002 |
| Wide + far-field room | Wide | 2021pa_hidden_notrim | 48.93 | 47.05 | +1.88 | [+1.33, +2.37] | < 0.002 |
