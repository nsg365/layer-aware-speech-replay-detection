# P4: paired comparisons, cluster bootstrap (1000 resamples, seeds pooled)

## Mean EER (%) over 3 seeds

| System | 2017_eval | remasc_eval | 2021pa_hidden_trim | 2021pa_hidden_notrim |
|---|---|---|---|---|
| Small loudspeakers | 29.85 | 41.19 | 36.73 | 45.82 |
| Large loudspeakers | 29.50 | 35.44 | 48.05 | 39.71 |
| Full RLS | 15.41 | 34.51 | 39.43 | 39.40 |

## Paired differences

| A | B | Test | EER A | EER B | A - B | 95% CI | p |
|---|---|---|---|---|---|---|---|
| Small loudspeakers | Full RLS | 2017_eval | 29.85 | 15.41 | +14.44 | [+5.31, +26.09] | < 0.002 |
| Small loudspeakers | Full RLS | remasc_eval | 41.19 | 34.51 | +6.68 | [+0.79, +13.37] | 0.014 |
| Small loudspeakers | Full RLS | 2021pa_hidden_trim | 36.73 | 39.43 | -2.70 | [-4.44, -0.91] | < 0.002 |
| Small loudspeakers | Full RLS | 2021pa_hidden_notrim | 45.82 | 39.40 | +6.42 | [+4.52, +8.59] | < 0.002 |
| Large loudspeakers | Full RLS | 2017_eval | 29.50 | 15.41 | +14.09 | [+8.17, +20.49] | < 0.002 |
| Large loudspeakers | Full RLS | remasc_eval | 35.44 | 34.51 | +0.93 | [-3.12, +9.55] | 0.588 |
| Large loudspeakers | Full RLS | 2021pa_hidden_trim | 48.05 | 39.43 | +8.62 | [+7.16, +9.94] | < 0.002 |
| Large loudspeakers | Full RLS | 2021pa_hidden_notrim | 39.71 | 39.40 | +0.30 | [-1.02, +1.41] | 0.682 |
| Small loudspeakers | Large loudspeakers | 2017_eval | 29.85 | 29.50 | +0.34 | [-13.68, +15.61] | 0.976 |
| Small loudspeakers | Large loudspeakers | remasc_eval | 41.19 | 35.44 | +5.75 | [-5.95, +13.73] | 0.550 |
| Small loudspeakers | Large loudspeakers | 2021pa_hidden_trim | 36.73 | 48.05 | -11.31 | [-14.02, -8.47] | < 0.002 |
| Small loudspeakers | Large loudspeakers | 2021pa_hidden_notrim | 45.82 | 39.71 | +6.12 | [+3.49, +9.13] | < 0.002 |

## 2017 V2 Eval EER (%) per playback-device group (all genuine clips against the group's replays; mean over seeds)

| System | Studio monitors | PC / multimedia speakers | Laptop / tablet / phone speakers | Headphones | Line output |
|---|---|---|---|---|---|
| Small loudspeakers | 47.89 | 7.04 | 5.36 | 36.73 | 53.29 |
| Large loudspeakers | 18.72 | 21.01 | 38.45 | 34.41 | 36.34 |
| Full RLS | 15.92 | 8.33 | 10.68 | 25.71 | 42.13 |

## Per-group paired cluster bootstrap on 2017 V2 Eval (speakers x configurations, 1,000 resamples)

| A | B | Group | EER A | EER B | A - B | 95% CI | p |
|---|---|---|---|---|---|---|---|
| Small loudspeakers | Full RLS | Studio monitors | 47.89 | 15.92 | +31.97 | [+17.91, +44.57] | < 0.002 |
| Large loudspeakers | Full RLS | Studio monitors | 18.72 | 15.92 | +2.80 | [-1.68, +7.49] | 0.226 |
| Small loudspeakers | Full RLS | PC / multimedia speakers | 7.04 | 8.33 | -1.29 | [-5.02, +1.44] | 0.266 |
| Large loudspeakers | Full RLS | PC / multimedia speakers | 21.01 | 8.33 | +12.68 | [+7.46, +18.61] | < 0.002 |
| Small loudspeakers | Full RLS | Laptop / tablet / phone speakers | 5.36 | 10.68 | -5.32 | [-8.75, -2.93] | < 0.002 |
| Large loudspeakers | Full RLS | Laptop / tablet / phone speakers | 38.45 | 10.68 | +27.77 | [+20.16, +33.99] | < 0.002 |
| Small loudspeakers | Full RLS | Headphones | 36.73 | 25.71 | +11.02 | [+2.40, +29.18] | 0.010 |
| Large loudspeakers | Full RLS | Headphones | 34.41 | 25.71 | +8.70 | [+0.31, +16.07] | 0.042 |
| Small loudspeakers | Full RLS | Line output | 53.29 | 42.13 | +11.16 | [+3.42, +21.52] | 0.002 |
| Large loudspeakers | Full RLS | Line output | 36.34 | 42.13 | -5.79 | [-11.37, -1.00] | 0.014 |
