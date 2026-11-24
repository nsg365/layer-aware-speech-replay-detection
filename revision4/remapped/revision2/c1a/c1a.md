# C1a: ReplayDF bona fide replays vs their M-AILABS originals (13398 genuine, 26160 replays, 109 setups)

| Detector | EER mean ± sd | seeds | de | en | es | fr | it | pl |
|---|---|---|---|---|---|---|---|---|
| 2019 PA | 15.66 ± 0.93 | 15.90, 16.46, 14.63 | 16.30 | 9.95 | 15.69 | 13.71 | 17.40 | 15.65 |
| 2017 V2 train | 8.37 ± 0.69 | 8.72, 7.58, 8.82 | 8.59 | 6.57 | 10.13 | 9.14 | 8.85 | 4.66 |
| ReMASC Core | 7.78 ± 0.70 | 8.48, 7.76, 7.09 | 10.45 | 7.32 | 5.09 | 6.46 | 10.04 | 3.83 |
| RLS (simulation only) | 3.76 ± 0.28 | 4.01, 3.81, 3.46 | 6.14 | 3.43 | 2.91 | 2.79 | 5.20 | 1.43 |
| RLS: second hop only (control) | 25.36 ± 1.46 | 23.85, 26.77, 25.46 | 27.51 | 26.42 | 23.89 | 36.30 | 24.36 | 15.55 |
| RLS: non-linearity only | 30.26 ± 2.14 | 30.89, 27.88, 32.01 | 30.05 | 35.39 | 26.81 | 32.48 | 28.38 | 27.87 |
| RLS: linear response only | 12.15 ± 1.19 | 11.14, 11.85, 13.46 | 11.33 | 9.86 | 10.63 | 11.31 | 12.97 | 14.20 |

## Per setup (EER of that setup's replays against their own originals; seeds averaged)

| Detector | min | Q1 | median | Q3 | max | setups > 30 % |
|---|---|---|---|---|---|---|
| 2019 PA | 1.11 | 7.64 | 12.36 | 17.50 | 65.97 | 7 |
| 2017 V2 train | 0.00 | 1.25 | 3.06 | 6.94 | 57.78 | 2 |
| ReMASC Core | 0.14 | 1.67 | 3.19 | 6.11 | 50.00 | 2 |
| RLS (simulation only) | 0.00 | 0.56 | 1.39 | 3.06 | 24.86 | 0 |
| RLS: second hop only (control) | 0.00 | 8.89 | 20.56 | 31.53 | 62.78 | 32 |
| RLS: non-linearity only | 9.31 | 18.89 | 27.50 | 37.22 | 81.94 | 47 |
| RLS: linear response only | 0.00 | 1.25 | 3.61 | 10.42 | 45.28 | 7 |

RLS below ReMASC Core on 87 of 109 setups.

## Paired differences (cluster bootstrap over setups, seeds pooled)

| A | B | A - B | 95% CI | p |
|---|---|---|---|---|
| RLS (simulation only) | 2019 PA | -11.90 | [-13.55, -10.32] | < 0.002 |
| RLS (simulation only) | 2017 V2 train | -4.61 | [-6.27, -3.00] | < 0.002 |
| RLS (simulation only) | ReMASC Core | -4.02 | [-5.29, -2.73] | < 0.002 |
| ReMASC Core | 2017 V2 train | -0.59 | [-1.98, +1.00] | 0.414 |
| ReMASC Core | 2019 PA | -7.88 | [-9.71, -6.00] | < 0.002 |
| RLS (simulation only) | RLS: second hop only (control) | -21.60 | [-24.50, -18.99] | < 0.002 |
| RLS: linear response only | RLS: second hop only (control) | -13.21 | [-17.51, -9.03] | < 0.002 |
| RLS (simulation only) | RLS: linear response only | -8.39 | [-10.71, -5.87] | < 0.002 |

## Clip properties as scores (EER %, both directions)

| property | high = genuine | low = genuine |
|---|---|---|
| duration | 54.15 | 45.85 |
| rms_db | 51.73 | 48.27 |
| peak_db | 53.04 | 46.96 |
| noise_floor_db | 57.68 | 42.32 |

## Setups where RLS is worst

| setup | loudspeaker | microphone | 2019 PA | 2017 V2 train | ReMASC Core | RLS (simulation only) |
|---|---|---|---|---|---|---|
| 0afe9a9f46a3 | Built-in speaker MacBook Air 2011 | Sennheiser Momentum 2 mic | 65.97 | 57.78 | 42.50 | 24.86 |
| 848b3883f811 | SteelSeries Arctis 3 2019 Headset | SteelSeries Arctis 3 2019 Headset | 50.83 | 27.64 | 50.00 | 17.50 |
| 41fe2dd222e1 | MacBook Pro 13 2017 built-in speakers | AudioTechnica capacitor AT4033a | 10.69 | 5.42 | 4.31 | 12.22 |
| f8d8b766284b | MacBook Pro 13 2017 built-in speakers | AudioTechnica AT2022 | 10.56 | 7.64 | 10.56 | 11.81 |
| 8f4967522fa6 | Mackie MR5 | AudioTechnica AT2022 | 21.39 | 33.06 | 17.08 | 11.67 |
| dc573e363937 | Mackie MR5 | AudioTechnica AT4033a | 21.81 | 19.03 | 13.89 | 8.89 |
| d154dc243923 | Sound Intone MS200 Headphones | Yeti USB | 15.97 | 27.08 | 23.75 | 7.36 |
| c5b702c6639c | S2-010 | MacBook Pro 13 2020 Microphone | 25.00 | 3.75 | 5.42 | 7.22 |
