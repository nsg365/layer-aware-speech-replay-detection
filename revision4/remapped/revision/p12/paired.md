# P12: paired comparisons, cluster bootstrap (1000 resamples, seeds pooled)

## Mean EER (%) over 3 seeds

| System | 2017_eval | remasc_eval | 2021pa_hidden_trim | 2021pa_hidden_notrim |
|---|---|---|---|---|
| Worst-case loudspeakers (0.5) | 15.92 | 31.57 | 39.44 | 40.93 |
| Full RLS | 14.15 | 34.27 | 36.08 | 39.22 |

## Paired differences

| A | B | Test | EER A | EER B | A - B | 95% CI | p |
|---|---|---|---|---|---|---|---|
| Worst-case loudspeakers (0.5) | Full RLS | 2017_eval | 15.92 | 14.15 | +1.77 | [-0.33, +4.63] | 0.108 |
| Worst-case loudspeakers (0.5) | Full RLS | remasc_eval | 31.57 | 34.27 | -2.69 | [-4.37, -0.58] | 0.002 |
| Worst-case loudspeakers (0.5) | Full RLS | 2021pa_hidden_trim | 39.44 | 36.08 | +3.36 | [+2.56, +4.05] | < 0.002 |
| Worst-case loudspeakers (0.5) | Full RLS | 2021pa_hidden_notrim | 40.93 | 39.22 | +1.71 | [+1.17, +2.32] | < 0.002 |
