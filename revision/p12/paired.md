# P12: paired comparisons, cluster bootstrap (1000 resamples, seeds pooled)

## Mean EER (%) over 3 seeds

| System | 2017_eval | remasc_eval | 2021pa_hidden_trim | 2021pa_hidden_notrim |
|---|---|---|---|---|
| Worst-case loudspeakers (0.5) | 14.67 | 32.03 | 40.18 | 40.68 |
| Full RLS | 15.41 | 34.51 | 39.43 | 39.40 |

## Paired differences

| A | B | Test | EER A | EER B | A - B | 95% CI | p |
|---|---|---|---|---|---|---|---|
| Worst-case loudspeakers (0.5) | Full RLS | 2017_eval | 14.67 | 15.41 | -0.74 | [-2.25, +0.83] | 0.332 |
| Worst-case loudspeakers (0.5) | Full RLS | remasc_eval | 32.03 | 34.51 | -2.48 | [-4.34, -1.04] | < 0.002 |
| Worst-case loudspeakers (0.5) | Full RLS | 2021pa_hidden_trim | 40.18 | 39.43 | +0.75 | [+0.08, +1.27] | 0.028 |
| Worst-case loudspeakers (0.5) | Full RLS | 2021pa_hidden_notrim | 40.68 | 39.40 | +1.28 | [+0.80, +1.73] | < 0.002 |
