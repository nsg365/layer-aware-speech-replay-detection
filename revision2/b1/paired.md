# B1: per-playback-group EERs, cluster bootstrap (1000 resamples, seeds pooled)

## Mean EER (%) over 3 seeds

| System | 2017_eval |
|---|---|
| ReMASC headphones only (1 seed) | 42.91 |
| ReMASC iPod only (1 seed) | 38.14 |
| ReMASC SRS-X11 only (1 seed) | 26.67 |
| ReMASC SRS-X5 only (1 seed) | 21.03 |
| Small loudspeakers | 29.85 |
| Large loudspeakers | 29.50 |
| Full RLS | 15.41 |

## Paired differences

| A | B | Test | EER A | EER B | A - B | 95% CI | p |
|---|---|---|---|---|---|---|---|
| ReMASC headphones only (1 seed) | Small loudspeakers | 2017_eval | 42.91 | 29.85 | +13.07 | [+1.76, +22.44] | 0.028 |
| ReMASC iPod only (1 seed) | Small loudspeakers | 2017_eval | 38.14 | 29.85 | +8.30 | [+0.74, +15.84] | 0.036 |
| ReMASC SRS-X11 only (1 seed) | Small loudspeakers | 2017_eval | 26.67 | 29.85 | -3.17 | [-11.85, +5.23] | 0.448 |
| ReMASC SRS-X5 only (1 seed) | Small loudspeakers | 2017_eval | 21.03 | 29.85 | -8.81 | [-20.58, +2.86] | 0.136 |

## 2017 V2 Eval EER (%) per playback-device group (all genuine clips against the group's replays; mean over seeds)

| System | Studio monitors | PC / multimedia speakers | Laptop / tablet / phone speakers | Headphones | Line output |
|---|---|---|---|---|---|
| ReMASC headphones only (1 seed) | 53.78 | 39.44 | 29.34 | 55.85 | 50.29 |
| ReMASC iPod only (1 seed) | 51.23 | 37.35 | 8.18 | 60.89 | 50.80 |
| ReMASC SRS-X11 only (1 seed) | 25.42 | 2.85 | 27.66 | 44.05 | 46.60 |
| ReMASC SRS-X5 only (1 seed) | 16.95 | 7.48 | 23.97 | 40.22 | 37.58 |
| Small loudspeakers | 47.89 | 7.04 | 5.36 | 36.73 | 53.29 |
| Large loudspeakers | 18.72 | 21.01 | 38.45 | 34.41 | 36.34 |
| Full RLS | 15.92 | 8.33 | 10.68 | 25.71 | 42.13 |

## Per-group paired cluster bootstrap on 2017 V2 Eval (speakers x configurations, 1,000 resamples)

| A | B | Group | EER A | EER B | A - B | 95% CI | p |
|---|---|---|---|---|---|---|---|
| ReMASC headphones only (1 seed) | Small loudspeakers | Studio monitors | 53.78 | 47.89 | +5.89 | [-10.24, +26.01] | 0.478 |
| ReMASC iPod only (1 seed) | Small loudspeakers | Studio monitors | 51.23 | 47.89 | +3.34 | [-6.92, +19.15] | 0.482 |
| ReMASC SRS-X11 only (1 seed) | Small loudspeakers | Studio monitors | 25.42 | 47.89 | -22.47 | [-29.50, -15.83] | < 0.002 |
| ReMASC SRS-X5 only (1 seed) | Small loudspeakers | Studio monitors | 16.95 | 47.89 | -30.95 | [-43.57, -17.65] | < 0.002 |
| ReMASC headphones only (1 seed) | Small loudspeakers | PC / multimedia speakers | 39.44 | 7.04 | +32.40 | [+25.13, +41.12] | < 0.002 |
| ReMASC iPod only (1 seed) | Small loudspeakers | PC / multimedia speakers | 37.35 | 7.04 | +30.31 | [+23.25, +40.70] | < 0.002 |
| ReMASC SRS-X11 only (1 seed) | Small loudspeakers | PC / multimedia speakers | 2.85 | 7.04 | -4.19 | [-8.86, +0.17] | 0.068 |
| ReMASC SRS-X5 only (1 seed) | Small loudspeakers | PC / multimedia speakers | 7.48 | 7.04 | +0.44 | [-4.39, +5.71] | 0.722 |
| ReMASC headphones only (1 seed) | Small loudspeakers | Laptop / tablet / phone speakers | 29.34 | 5.36 | +23.98 | [+10.64, +34.35] | < 0.002 |
| ReMASC iPod only (1 seed) | Small loudspeakers | Laptop / tablet / phone speakers | 8.18 | 5.36 | +2.82 | [-2.72, +7.81] | 0.352 |
| ReMASC SRS-X11 only (1 seed) | Small loudspeakers | Laptop / tablet / phone speakers | 27.66 | 5.36 | +22.30 | [+14.24, +31.15] | < 0.002 |
| ReMASC SRS-X5 only (1 seed) | Small loudspeakers | Laptop / tablet / phone speakers | 23.97 | 5.36 | +18.61 | [+11.42, +26.99] | < 0.002 |
| ReMASC headphones only (1 seed) | Small loudspeakers | Headphones | 55.85 | 36.73 | +19.11 | [-11.17, +37.72] | 0.586 |
| ReMASC iPod only (1 seed) | Small loudspeakers | Headphones | 60.89 | 36.73 | +24.16 | [+13.88, +32.15] | < 0.002 |
| ReMASC SRS-X11 only (1 seed) | Small loudspeakers | Headphones | 44.05 | 36.73 | +7.32 | [-3.50, +15.85] | 0.186 |
| ReMASC SRS-X5 only (1 seed) | Small loudspeakers | Headphones | 40.22 | 36.73 | +3.49 | [-11.58, +11.54] | 0.658 |
| ReMASC headphones only (1 seed) | Small loudspeakers | Line output | 50.29 | 53.29 | -2.99 | [-8.75, +2.57] | 0.318 |
| ReMASC iPod only (1 seed) | Small loudspeakers | Line output | 50.80 | 53.29 | -2.49 | [-8.09, +3.00] | 0.396 |
| ReMASC SRS-X11 only (1 seed) | Small loudspeakers | Line output | 46.60 | 53.29 | -6.68 | [-13.02, -2.16] | 0.004 |
| ReMASC SRS-X5 only (1 seed) | Small loudspeakers | Line output | 37.58 | 53.29 | -15.70 | [-21.79, -10.21] | < 0.002 |

## Per-group paired cluster bootstrap on 2017 V2 Eval (speakers x configurations, 1,000 resamples)

| A | B | Group | EER A | EER B | A - B | 95% CI | p |
|---|---|---|---|---|---|---|---|
| ReMASC headphones only (1 seed) | Small loudspeakers | Studio monitors | 53.78 | 47.89 | +5.89 | [-10.24, +26.01] | 0.478 |
| ReMASC iPod only (1 seed) | Small loudspeakers | Studio monitors | 51.23 | 47.89 | +3.34 | [-6.92, +19.15] | 0.482 |
| ReMASC SRS-X11 only (1 seed) | Small loudspeakers | Studio monitors | 25.42 | 47.89 | -22.47 | [-29.50, -15.83] | < 0.002 |
| ReMASC SRS-X5 only (1 seed) | Small loudspeakers | Studio monitors | 16.95 | 47.89 | -30.95 | [-43.57, -17.65] | < 0.002 |
| ReMASC headphones only (1 seed) | Small loudspeakers | PC / multimedia speakers | 39.44 | 7.04 | +32.40 | [+25.13, +41.12] | < 0.002 |
| ReMASC iPod only (1 seed) | Small loudspeakers | PC / multimedia speakers | 37.35 | 7.04 | +30.31 | [+23.25, +40.70] | < 0.002 |
| ReMASC SRS-X11 only (1 seed) | Small loudspeakers | PC / multimedia speakers | 2.85 | 7.04 | -4.19 | [-8.86, +0.17] | 0.068 |
| ReMASC SRS-X5 only (1 seed) | Small loudspeakers | PC / multimedia speakers | 7.48 | 7.04 | +0.44 | [-4.39, +5.71] | 0.722 |
| ReMASC headphones only (1 seed) | Small loudspeakers | Laptop / tablet / phone speakers | 29.34 | 5.36 | +23.98 | [+10.64, +34.35] | < 0.002 |
| ReMASC iPod only (1 seed) | Small loudspeakers | Laptop / tablet / phone speakers | 8.18 | 5.36 | +2.82 | [-2.72, +7.81] | 0.352 |
| ReMASC SRS-X11 only (1 seed) | Small loudspeakers | Laptop / tablet / phone speakers | 27.66 | 5.36 | +22.30 | [+14.24, +31.15] | < 0.002 |
| ReMASC SRS-X5 only (1 seed) | Small loudspeakers | Laptop / tablet / phone speakers | 23.97 | 5.36 | +18.61 | [+11.42, +26.99] | < 0.002 |
| ReMASC headphones only (1 seed) | Small loudspeakers | Headphones | 55.85 | 36.73 | +19.11 | [-11.17, +37.72] | 0.586 |
| ReMASC iPod only (1 seed) | Small loudspeakers | Headphones | 60.89 | 36.73 | +24.16 | [+13.88, +32.15] | < 0.002 |
| ReMASC SRS-X11 only (1 seed) | Small loudspeakers | Headphones | 44.05 | 36.73 | +7.32 | [-3.50, +15.85] | 0.186 |
| ReMASC SRS-X5 only (1 seed) | Small loudspeakers | Headphones | 40.22 | 36.73 | +3.49 | [-11.58, +11.54] | 0.658 |
| ReMASC headphones only (1 seed) | Small loudspeakers | Line output | 50.29 | 53.29 | -2.99 | [-8.75, +2.57] | 0.318 |
| ReMASC iPod only (1 seed) | Small loudspeakers | Line output | 50.80 | 53.29 | -2.49 | [-8.09, +3.00] | 0.396 |
| ReMASC SRS-X11 only (1 seed) | Small loudspeakers | Line output | 46.60 | 53.29 | -6.68 | [-13.02, -2.16] | 0.004 |
| ReMASC SRS-X5 only (1 seed) | Small loudspeakers | Line output | 37.58 | 53.29 | -15.70 | [-21.79, -10.21] | < 0.002 |
