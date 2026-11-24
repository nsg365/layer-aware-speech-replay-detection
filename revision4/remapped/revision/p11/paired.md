# P11: paired comparisons, cluster bootstrap (1000 resamples, seeds pooled)

## Mean EER (%) over 3 seeds

| System | 2017_eval | remasc_eval | 2021pa_hidden_trim | 2021pa_hidden_notrim |
|---|---|---|---|---|
| Measured headphones only | 28.84 | 43.28 | 42.88 | 53.20 |
| Half headphones, half parametric | 19.69 | 43.00 | 40.39 | 46.91 |
| Full RLS (parametric) | 14.15 | 34.27 | 36.08 | 39.22 |
| Ours 2019 PA | 35.21 | 37.46 | 46.26 | 49.06 |

## Paired differences

| A | B | Test | EER A | EER B | A - B | 95% CI | p |
|---|---|---|---|---|---|---|---|
| Measured headphones only | Full RLS (parametric) | 2017_eval | 28.84 | 14.15 | +14.69 | [+7.78, +20.98] | < 0.002 |
| Measured headphones only | Full RLS (parametric) | remasc_eval | 43.28 | 34.27 | +9.01 | [+1.26, +16.60] | 0.028 |
| Measured headphones only | Full RLS (parametric) | 2021pa_hidden_trim | 42.88 | 36.08 | +6.80 | [+5.18, +8.34] | < 0.002 |
| Measured headphones only | Full RLS (parametric) | 2021pa_hidden_notrim | 53.20 | 39.22 | +13.99 | [+11.86, +16.07] | < 0.002 |
| Half headphones, half parametric | Full RLS (parametric) | 2017_eval | 19.69 | 14.15 | +5.54 | [+2.09, +8.93] | 0.002 |
| Half headphones, half parametric | Full RLS (parametric) | remasc_eval | 43.00 | 34.27 | +8.73 | [+3.70, +13.29] | 0.002 |
| Half headphones, half parametric | Full RLS (parametric) | 2021pa_hidden_trim | 40.39 | 36.08 | +4.30 | [+3.02, +5.40] | < 0.002 |
| Half headphones, half parametric | Full RLS (parametric) | 2021pa_hidden_notrim | 46.91 | 39.22 | +7.69 | [+6.50, +8.94] | < 0.002 |
| Measured headphones only | Ours 2019 PA | 2017_eval | 28.84 | 35.21 | -6.37 | [-18.72, +4.34] | 0.260 |
| Measured headphones only | Ours 2019 PA | remasc_eval | 43.28 | 37.46 | +5.82 | [-0.09, +12.40] | 0.054 |
| Measured headphones only | Ours 2019 PA | 2021pa_hidden_trim | 42.88 | 46.26 | -3.38 | [-6.07, -0.69] | 0.008 |
| Measured headphones only | Ours 2019 PA | 2021pa_hidden_notrim | 53.20 | 49.06 | +4.15 | [+2.01, +6.46] | < 0.002 |
| Half headphones, half parametric | Ours 2019 PA | 2017_eval | 19.69 | 35.21 | -15.51 | [-27.35, -4.86] | < 0.002 |
| Half headphones, half parametric | Ours 2019 PA | remasc_eval | 43.00 | 37.46 | +5.54 | [-4.90, +12.75] | 0.174 |
| Half headphones, half parametric | Ours 2019 PA | 2021pa_hidden_trim | 40.39 | 46.26 | -5.88 | [-8.46, -3.60] | < 0.002 |
| Half headphones, half parametric | Ours 2019 PA | 2021pa_hidden_notrim | 46.91 | 49.06 | -2.15 | [-4.03, -0.17] | 0.030 |

## EER (%) on headphone replays only (all genuine clips against 2017 V2 P05/P26 or ReMASC ATH-AD700X replays; mean over seeds)

| System | 2017 V2 headphones | ReMASC headphones |
|---|---|---|
| Measured headphones only | 21.87 | 25.94 |
| Half headphones, half parametric | 20.90 | 30.83 |
| Full RLS (parametric) | 26.44 | 41.29 |
| Ours 2019 PA | 48.06 | 33.12 |

## Headphone-only subsets, paired cluster bootstrap (same resampling as above)

| A | B | Subset | EER A | EER B | A - B | 95% CI | p |
|---|---|---|---|---|---|---|---|
| Measured headphones only | Full RLS (parametric) | 2017_eval headphones | 21.87 | 26.44 | -4.57 | [-12.21, +5.34] | 0.448 |
| Half headphones, half parametric | Full RLS (parametric) | 2017_eval headphones | 20.90 | 26.44 | -5.54 | [-10.13, +2.40] | 0.240 |
| Measured headphones only | Full RLS (parametric) | remasc_eval headphones | 25.94 | 41.29 | -15.35 | [-23.50, -3.88] | 0.016 |
| Half headphones, half parametric | Full RLS (parametric) | remasc_eval headphones | 30.83 | 41.29 | -10.45 | [-17.04, +0.71] | 0.060 |
