# P4: paired comparisons, cluster bootstrap (1000 resamples, seeds pooled)

## Mean EER (%) over 3 seeds

| System | 2017_eval | remasc_eval | 2021pa_hidden_trim | 2021pa_hidden_notrim |
|---|---|---|---|---|
| Small loudspeakers | 30.87 | 41.82 | 36.43 | 46.27 |
| Large loudspeakers | 30.03 | 35.40 | 48.29 | 40.07 |
| Full RLS | 14.15 | 34.27 | 36.08 | 39.22 |

## Paired differences

| A | B | Test | EER A | EER B | A - B | 95% CI | p |
|---|---|---|---|---|---|---|---|
| Small loudspeakers | Full RLS | 2017_eval | 30.87 | 14.15 | +16.72 | [+7.48, +28.39] | < 0.002 |
| Small loudspeakers | Full RLS | remasc_eval | 41.82 | 34.27 | +7.55 | [+0.81, +14.32] | 0.018 |
| Small loudspeakers | Full RLS | 2021pa_hidden_trim | 36.43 | 36.08 | +0.35 | [-1.02, +1.90] | 0.656 |
| Small loudspeakers | Full RLS | 2021pa_hidden_notrim | 46.27 | 39.22 | +7.06 | [+5.33, +8.94] | < 0.002 |
| Large loudspeakers | Full RLS | 2017_eval | 30.03 | 14.15 | +15.88 | [+10.06, +22.15] | < 0.002 |
| Large loudspeakers | Full RLS | remasc_eval | 35.40 | 34.27 | +1.13 | [-2.88, +9.39] | 0.492 |
| Large loudspeakers | Full RLS | 2021pa_hidden_trim | 48.29 | 36.08 | +12.21 | [+10.67, +13.60] | < 0.002 |
| Large loudspeakers | Full RLS | 2021pa_hidden_notrim | 40.07 | 39.22 | +0.85 | [-0.40, +2.00] | 0.216 |
| Small loudspeakers | Large loudspeakers | 2017_eval | 30.87 | 30.03 | +0.84 | [-13.60, +16.66] | 0.898 |
| Small loudspeakers | Large loudspeakers | remasc_eval | 41.82 | 35.40 | +6.42 | [-6.29, +15.15] | 0.568 |
| Small loudspeakers | Large loudspeakers | 2021pa_hidden_trim | 36.43 | 48.29 | -11.86 | [-14.31, -9.36] | < 0.002 |
| Small loudspeakers | Large loudspeakers | 2021pa_hidden_notrim | 46.27 | 40.07 | +6.20 | [+3.85, +8.98] | < 0.002 |

## 2017 V2 Eval EER (%) per playback-device group (all genuine clips against the group's replays; mean over seeds)

| System | Studio monitors | PC / multimedia speakers | Laptop / tablet / phone speakers | Headphones | Line output |
|---|---|---|---|---|---|
| Small loudspeakers | 50.28 | 7.02 | 5.21 | 37.14 | 53.22 |
| Large loudspeakers | 18.85 | 21.51 | 39.31 | 34.60 | 36.41 |
| Full RLS | 14.41 | 7.61 | 9.48 | 26.44 | 40.32 |

## Per-group paired cluster bootstrap on 2017 V2 Eval (speakers x configurations, 1,000 resamples)

| A | B | Group | EER A | EER B | A - B | 95% CI | p |
|---|---|---|---|---|---|---|---|
| Small loudspeakers | Full RLS | Studio monitors | 50.28 | 14.41 | +35.88 | [+22.05, +48.49] | < 0.002 |
| Large loudspeakers | Full RLS | Studio monitors | 18.85 | 14.41 | +4.44 | [-0.21, +9.02] | 0.066 |
| Small loudspeakers | Full RLS | PC / multimedia speakers | 7.02 | 7.61 | -0.59 | [-4.49, +2.91] | 0.618 |
| Large loudspeakers | Full RLS | PC / multimedia speakers | 21.51 | 7.61 | +13.90 | [+8.28, +19.29] | < 0.002 |
| Small loudspeakers | Full RLS | Laptop / tablet / phone speakers | 5.21 | 9.48 | -4.27 | [-7.44, -2.02] | < 0.002 |
| Large loudspeakers | Full RLS | Laptop / tablet / phone speakers | 39.31 | 9.48 | +29.84 | [+22.68, +36.09] | < 0.002 |
| Small loudspeakers | Full RLS | Headphones | 37.14 | 26.44 | +10.69 | [+1.90, +34.20] | 0.018 |
| Large loudspeakers | Full RLS | Headphones | 34.60 | 26.44 | +8.15 | [+2.53, +14.38] | 0.006 |
| Small loudspeakers | Full RLS | Line output | 53.22 | 40.32 | +12.89 | [+6.96, +22.53] | < 0.002 |
| Large loudspeakers | Full RLS | Line output | 36.41 | 40.32 | -3.92 | [-9.21, +0.71] | 0.096 |
