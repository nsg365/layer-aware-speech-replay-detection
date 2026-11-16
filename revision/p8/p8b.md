# P8b: device ablation with 3 seeds (58 original + 80 new runs)

Seeds per subset (excluding the size run): {3: 45}

## Mean 2017 V2 Eval EER by axis and values kept

| Axis | k | EER | runs |
|---|---|---|---|
| env | 1 | 29.23 | 12 |
| env | 2 | 23.45 | 18 |
| env | 3 | 19.76 | 12 |
| env | 4 | 18.24 | 3 |
| playback | 1 | 33.38 | 12 |
| playback | 2 | 21.33 | 18 |
| playback | 3 | 17.02 | 12 |
| playback | 4 | 16.46 | 3 |
| recorder | 1 | 22.09 | 12 |
| recorder | 2 | 18.59 | 18 |
| recorder | 3 | 17.00 | 12 |
| recorder | 4 | 17.48 | 3 |
| size | 0 | 16.15 | 3 |

## Playback models, R² (Step 1f models)

| Model | per run | per subset |
|---|---|---|
| count | 0.331 | 0.357 |
| identity | 0.605 | 0.652 |
| sony | 0.804 | 0.867 |

| Playback subset | Seeds | EER |
|---|---|---|
| ATH-AD700X headphones | 3 | 41.20 |
| iPod Touch | 3 | 47.58 |
| Sony SRS-X11 | 3 | 26.17 |
| Sony SRS-X5 | 3 | 18.59 |
| ATH-AD700X headphones + iPod Touch | 3 | 35.90 |
| ATH-AD700X headphones + Sony SRS-X11 | 3 | 20.92 |
| ATH-AD700X headphones + Sony SRS-X5 | 3 | 15.61 |
| iPod Touch + Sony SRS-X11 | 3 | 21.09 |
| iPod Touch + Sony SRS-X5 | 3 | 13.95 |
| Sony SRS-X11 + Sony SRS-X5 | 3 | 20.54 |
| ATH-AD700X headphones + iPod Touch + Sony SRS-X11 | 3 | 19.57 |
| ATH-AD700X headphones + iPod Touch + Sony SRS-X5 | 3 | 14.90 |
| ATH-AD700X headphones + Sony SRS-X11 + Sony SRS-X5 | 3 | 16.86 |
| iPod Touch + Sony SRS-X11 + Sony SRS-X5 | 3 | 16.77 |
| ATH-AD700X headphones + iPod Touch + Sony SRS-X11 + Sony SRS-X5 | 3 | 16.46 |
