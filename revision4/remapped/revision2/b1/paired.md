# B1: per-playback-group EERs, cluster bootstrap (1000 resamples, seeds pooled)

## Mean EER (%) over 3 seeds

| System | 2017_eval |
|---|---|
| ReMASC headphones only (1 seed) | 42.91 |
| ReMASC iPod only (1 seed) | 38.14 |
| ReMASC SRS-X11 only (1 seed) | 26.67 |
| ReMASC SRS-X5 only (1 seed) | 21.03 |
| Small loudspeakers | 30.87 |
| Large loudspeakers | 30.03 |
| Full RLS | 14.15 |

## Paired differences

| A | B | Test | EER A | EER B | A - B | 95% CI | p |
|---|---|---|---|---|---|---|---|
| ReMASC headphones only (1 seed) | Small loudspeakers | 2017_eval | 42.91 | 30.87 | +12.05 | [+0.30, +21.38] | 0.044 |
| ReMASC iPod only (1 seed) | Small loudspeakers | 2017_eval | 38.14 | 30.87 | +7.28 | [-0.16, +14.52] | 0.060 |
| ReMASC SRS-X11 only (1 seed) | Small loudspeakers | 2017_eval | 26.67 | 30.87 | -4.19 | [-13.44, +4.61] | 0.370 |
| ReMASC SRS-X5 only (1 seed) | Small loudspeakers | 2017_eval | 21.03 | 30.87 | -9.83 | [-22.13, +2.26] | 0.112 |

## 2017 V2 Eval EER (%) per playback-device group (all genuine clips against the group's replays; mean over seeds)

| System | Studio monitors | PC / multimedia speakers | Laptop / tablet / phone speakers | Headphones | Line output |
|---|---|---|---|---|---|
| ReMASC headphones only (1 seed) | 53.78 | 39.44 | 29.34 | 55.85 | 50.29 |
| ReMASC iPod only (1 seed) | 51.23 | 37.35 | 8.18 | 60.89 | 50.80 |
| ReMASC SRS-X11 only (1 seed) | 25.42 | 2.85 | 27.66 | 44.05 | 46.60 |
| ReMASC SRS-X5 only (1 seed) | 16.95 | 7.48 | 23.97 | 40.22 | 37.58 |
| Small loudspeakers | 50.28 | 7.02 | 5.21 | 37.14 | 53.22 |
| Large loudspeakers | 18.85 | 21.51 | 39.31 | 34.60 | 36.41 |
| Full RLS | 14.41 | 7.61 | 9.48 | 26.44 | 40.32 |

## Per-group paired cluster bootstrap on 2017 V2 Eval (speakers x configurations, 1,000 resamples)

| A | B | Group | EER A | EER B | A - B | 95% CI | p |
|---|---|---|---|---|---|---|---|
| ReMASC headphones only (1 seed) | Small loudspeakers | Studio monitors | 53.78 | 50.28 | +3.50 | [-13.48, +23.58] | 0.648 |
| ReMASC iPod only (1 seed) | Small loudspeakers | Studio monitors | 51.23 | 50.28 | +0.95 | [-10.30, +16.94] | 0.748 |
| ReMASC SRS-X11 only (1 seed) | Small loudspeakers | Studio monitors | 25.42 | 50.28 | -24.86 | [-32.50, -17.65] | < 0.002 |
| ReMASC SRS-X5 only (1 seed) | Small loudspeakers | Studio monitors | 16.95 | 50.28 | -33.34 | [-46.31, -20.09] | < 0.002 |
| ReMASC headphones only (1 seed) | Small loudspeakers | PC / multimedia speakers | 39.44 | 7.02 | +32.43 | [+25.15, +40.82] | < 0.002 |
| ReMASC iPod only (1 seed) | Small loudspeakers | PC / multimedia speakers | 37.35 | 7.02 | +30.33 | [+22.92, +40.04] | < 0.002 |
| ReMASC SRS-X11 only (1 seed) | Small loudspeakers | PC / multimedia speakers | 2.85 | 7.02 | -4.16 | [-9.16, -0.22] | 0.040 |
| ReMASC SRS-X5 only (1 seed) | Small loudspeakers | PC / multimedia speakers | 7.48 | 7.02 | +0.46 | [-4.73, +5.51] | 0.780 |
| ReMASC headphones only (1 seed) | Small loudspeakers | Laptop / tablet / phone speakers | 29.34 | 5.21 | +24.13 | [+11.11, +34.18] | < 0.002 |
| ReMASC iPod only (1 seed) | Small loudspeakers | Laptop / tablet / phone speakers | 8.18 | 5.21 | +2.97 | [-2.22, +7.78] | 0.296 |
| ReMASC SRS-X11 only (1 seed) | Small loudspeakers | Laptop / tablet / phone speakers | 27.66 | 5.21 | +22.45 | [+14.15, +31.45] | < 0.002 |
| ReMASC SRS-X5 only (1 seed) | Small loudspeakers | Laptop / tablet / phone speakers | 23.97 | 5.21 | +18.76 | [+11.37, +27.29] | < 0.002 |
| ReMASC headphones only (1 seed) | Small loudspeakers | Headphones | 55.85 | 37.14 | +18.71 | [-12.58, +37.62] | 0.604 |
| ReMASC iPod only (1 seed) | Small loudspeakers | Headphones | 60.89 | 37.14 | +23.75 | [+13.54, +31.31] | < 0.002 |
| ReMASC SRS-X11 only (1 seed) | Small loudspeakers | Headphones | 44.05 | 37.14 | +6.91 | [-6.06, +15.58] | 0.288 |
| ReMASC SRS-X5 only (1 seed) | Small loudspeakers | Headphones | 40.22 | 37.14 | +3.08 | [-14.22, +11.29] | 0.758 |
| ReMASC headphones only (1 seed) | Small loudspeakers | Line output | 50.29 | 53.22 | -2.92 | [-8.95, +2.23] | 0.258 |
| ReMASC iPod only (1 seed) | Small loudspeakers | Line output | 50.80 | 53.22 | -2.42 | [-8.22, +2.30] | 0.322 |
| ReMASC SRS-X11 only (1 seed) | Small loudspeakers | Line output | 46.60 | 53.22 | -6.61 | [-13.42, -2.80] | < 0.002 |
| ReMASC SRS-X5 only (1 seed) | Small loudspeakers | Line output | 37.58 | 53.22 | -15.63 | [-22.21, -10.91] | < 0.002 |
