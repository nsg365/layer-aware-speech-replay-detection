# P11: paired comparisons, cluster bootstrap (1000 resamples, seeds pooled)

## Mean EER (%) over 3 seeds

| System | 2017_eval | remasc_eval | 2021pa_hidden_trim | 2021pa_hidden_notrim |
|---|---|---|---|---|
| Measured headphones only | 28.06 | 42.44 | 46.31 | 52.30 |
| Half headphones, half parametric | 18.16 | 45.78 | 40.77 | 46.34 |
| Full RLS (parametric) | 15.41 | 34.51 | 39.43 | 39.40 |
| Ours 2019 PA | 34.21 | 37.58 | 46.35 | 48.63 |

## Paired differences

| A | B | Test | EER A | EER B | A - B | 95% CI | p |
|---|---|---|---|---|---|---|---|
| Measured headphones only | Full RLS (parametric) | 2017_eval | 28.06 | 15.41 | +12.65 | [+5.87, +19.54] | < 0.002 |
| Measured headphones only | Full RLS (parametric) | remasc_eval | 42.44 | 34.51 | +7.93 | [-0.39, +14.37] | 0.060 |
| Measured headphones only | Full RLS (parametric) | 2021pa_hidden_trim | 46.31 | 39.43 | +6.88 | [+5.17, +8.48] | < 0.002 |
| Measured headphones only | Full RLS (parametric) | 2021pa_hidden_notrim | 52.30 | 39.40 | +12.90 | [+11.08, +14.83] | < 0.002 |
| Half headphones, half parametric | Full RLS (parametric) | 2017_eval | 18.16 | 15.41 | +2.75 | [-0.85, +5.88] | 0.106 |
| Half headphones, half parametric | Full RLS (parametric) | remasc_eval | 45.78 | 34.51 | +11.27 | [+4.89, +15.16] | 0.002 |
| Half headphones, half parametric | Full RLS (parametric) | 2021pa_hidden_trim | 40.77 | 39.43 | +1.34 | [+0.30, +2.18] | 0.008 |
| Half headphones, half parametric | Full RLS (parametric) | 2021pa_hidden_notrim | 46.34 | 39.40 | +6.93 | [+5.84, +8.04] | < 0.002 |
| Measured headphones only | Ours 2019 PA | 2017_eval | 28.06 | 34.21 | -6.15 | [-19.36, +4.77] | 0.314 |
| Measured headphones only | Ours 2019 PA | remasc_eval | 42.44 | 37.58 | +4.86 | [-2.75, +9.62] | 0.196 |
| Measured headphones only | Ours 2019 PA | 2021pa_hidden_trim | 46.31 | 46.35 | -0.04 | [-2.76, +2.61] | 0.998 |
| Measured headphones only | Ours 2019 PA | 2021pa_hidden_notrim | 52.30 | 48.63 | +3.67 | [+1.61, +5.90] | < 0.002 |
| Half headphones, half parametric | Ours 2019 PA | 2017_eval | 18.16 | 34.21 | -16.05 | [-28.32, -5.60] | < 0.002 |
| Half headphones, half parametric | Ours 2019 PA | remasc_eval | 45.78 | 37.58 | +8.20 | [-2.23, +13.92] | 0.088 |
| Half headphones, half parametric | Ours 2019 PA | 2021pa_hidden_trim | 40.77 | 46.35 | -5.58 | [-7.97, -3.25] | < 0.002 |
| Half headphones, half parametric | Ours 2019 PA | 2021pa_hidden_notrim | 46.34 | 48.63 | -2.30 | [-4.31, -0.41] | 0.018 |

## EER (%) on headphone replays only (all genuine clips against 2017 V2 P05/P26 or ReMASC ATH-AD700X replays; mean over seeds)

| System | 2017 V2 headphones | ReMASC headphones |
|---|---|---|
| Measured headphones only | 22.02 | 26.00 |
| Half headphones, half parametric | 19.51 | 31.66 |
| Full RLS (parametric) | 25.71 | 41.15 |
| Ours 2019 PA | 45.11 | 34.53 |

## Headphone-only subsets, paired cluster bootstrap (same resampling as above)

| A | B | Subset | EER A | EER B | A - B | 95% CI | p |
|---|---|---|---|---|---|---|---|
| Measured headphones only | Full RLS (parametric) | 2017_eval headphones | 22.02 | 25.71 | -3.69 | [-11.40, +3.12] | 0.368 |
| Half headphones, half parametric | Full RLS (parametric) | 2017_eval headphones | 19.51 | 25.71 | -6.20 | [-11.67, -0.55] | 0.032 |
| Measured headphones only | Full RLS (parametric) | remasc_eval headphones | 26.00 | 41.15 | -15.15 | [-22.12, -5.92] | < 0.002 |
| Half headphones, half parametric | Full RLS (parametric) | remasc_eval headphones | 31.66 | 41.15 | -9.49 | [-18.92, +1.19] | 0.098 |
