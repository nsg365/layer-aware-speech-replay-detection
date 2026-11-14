# Playback-device ablation: R² of three models for the 2017 V2 Eval EER

Per run: 27 points (paper). Per subset: 15 points, seed means.

| Model | R² per run | adj. R² per run | R² per subset | adj. R² per subset |
|---|---|---|---|---|
| count | 0.308 | 0.281 | 0.351 | 0.301 |
| identity | 0.675 | 0.616 | 0.613 | 0.458 |
| sony | 0.798 | 0.790 | 0.860 | 0.849 |

Per-subset coefficients (se):

- count: intercept +37.25 (5.90), k -6.77 (2.56)
- identity: intercept +37.25 (5.20), ATH-AD700X headphones -2.03 (4.02), iPod Touch -2.39 (4.02), Sony SRS-X11 -8.40 (4.02), Sony SRS-X5 -14.27 (4.02)
- sony: intercept +41.56 (2.35), any Sony kept -23.45 (2.62)

| Subset | Seeds | 2017 V2 Eval EER (mean) |
|---|---|---|
| ATH-AD700X headphones | 3 | 41.20 |
| iPod Touch | 3 | 47.58 |
| Sony SRS-X11 | 3 | 26.17 |
| Sony SRS-X5 | 3 | 18.59 |
| ATH-AD700X headphones + iPod Touch | 3 | 35.90 |
| ATH-AD700X headphones + Sony SRS-X11 | 1 | 21.41 |
| ATH-AD700X headphones + Sony SRS-X5 | 1 | 15.88 |
| iPod Touch + Sony SRS-X11 | 1 | 18.02 |
| iPod Touch + Sony SRS-X5 | 1 | 12.63 |
| Sony SRS-X11 + Sony SRS-X5 | 1 | 21.41 |
| ATH-AD700X headphones + iPod Touch + Sony SRS-X11 | 1 | 19.19 |
| ATH-AD700X headphones + iPod Touch + Sony SRS-X5 | 1 | 14.18 |
| ATH-AD700X headphones + Sony SRS-X11 + Sony SRS-X5 | 1 | 17.27 |
| iPod Touch + Sony SRS-X11 + Sony SRS-X5 | 1 | 16.10 |
| ATH-AD700X headphones + iPod Touch + Sony SRS-X11 + Sony SRS-X5 | 3 | 16.46 |
