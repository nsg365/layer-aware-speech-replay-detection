# C1a: ReplayDF bona fide replays vs their M-AILABS originals (13398 genuine, 26160 replays, 109 setups)

| Detector | EER mean ± sd | seeds | de | en | es | fr | it | pl |
|---|---|---|---|---|---|---|---|---|
| 2019 PA | 15.66 ± 0.93 | 15.90, 16.46, 14.63 | 16.30 | 9.95 | 15.69 | 13.71 | 17.40 | 15.65 |
| 2017 V2 train | 8.37 ± 0.69 | 8.72, 7.58, 8.82 | 8.59 | 6.57 | 10.13 | 9.14 | 8.85 | 4.66 |
| ReMASC Core | 7.78 ± 0.70 | 8.48, 7.76, 7.09 | 10.45 | 7.32 | 5.09 | 6.46 | 10.04 | 3.83 |
| RLS (simulation only) | 4.78 ± 0.37 | 4.37, 4.89, 5.08 | 7.58 | 3.77 | 4.15 | 3.53 | 6.74 | 2.22 |
| RLS: second hop only (control) | 24.25 ± 1.29 | 25.35, 24.58, 22.83 | 26.15 | 28.37 | 20.55 | 34.50 | 24.19 | 14.35 |
| RLS: non-linearity only | 28.13 ± 3.87 | 24.95, 27.00, 32.45 | 27.06 | 33.28 | 25.26 | 28.29 | 26.53 | 27.54 |
| RLS: linear response only | 12.55 ± 1.20 | 13.92, 12.03, 11.70 | 11.77 | 10.24 | 11.16 | 11.28 | 12.82 | 15.16 |

## Per setup (EER of that setup's replays against their own originals; seeds averaged)

| Detector | min | Q1 | median | Q3 | max | setups > 30 % |
|---|---|---|---|---|---|---|
| 2019 PA | 1.11 | 7.64 | 12.36 | 17.50 | 65.97 | 7 |
| 2017 V2 train | 0.00 | 1.25 | 3.06 | 6.94 | 57.78 | 2 |
| ReMASC Core | 0.14 | 1.67 | 3.19 | 6.11 | 50.00 | 2 |
| RLS (simulation only) | 0.00 | 1.11 | 2.22 | 3.89 | 21.53 | 0 |
| RLS: second hop only (control) | 0.00 | 7.08 | 17.78 | 30.14 | 71.39 | 29 |
| RLS: non-linearity only | 8.47 | 19.31 | 25.97 | 33.89 | 79.44 | 42 |
| RLS: linear response only | 0.00 | 1.25 | 4.03 | 11.67 | 47.08 | 7 |

RLS below ReMASC Core on 70 of 109 setups.

## Paired differences (cluster bootstrap over setups, seeds pooled)

| A | B | A - B | 95% CI | p |
|---|---|---|---|---|
| RLS (simulation only) | 2019 PA | -10.88 | [-12.71, -9.19] | < 0.002 |
| RLS (simulation only) | 2017 V2 train | -3.59 | [-5.30, -1.98] | < 0.002 |
| RLS (simulation only) | ReMASC Core | -3.00 | [-4.33, -1.71] | < 0.002 |
| ReMASC Core | 2017 V2 train | -0.59 | [-1.98, +1.00] | 0.414 |
| ReMASC Core | 2019 PA | -7.88 | [-9.71, -6.00] | < 0.002 |
| RLS (simulation only) | RLS: second hop only (control) | -19.47 | [-22.23, -17.01] | < 0.002 |
| RLS: linear response only | RLS: second hop only (control) | -11.70 | [-16.01, -7.74] | < 0.002 |
| RLS (simulation only) | RLS: linear response only | -7.77 | [-10.14, -5.38] | < 0.002 |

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
| 848b3883f811 | SteelSeries Arctis 3 2019 Headset | SteelSeries Arctis 3 2019 Headset | 50.83 | 27.64 | 50.00 | 21.53 |
| 0afe9a9f46a3 | Built-in speaker MacBook Air 2011 | Sennheiser Momentum 2 mic | 65.97 | 57.78 | 42.50 | 21.25 |
| f8d8b766284b | MacBook Pro 13 2017 built-in speakers | AudioTechnica AT2022 | 10.56 | 7.64 | 10.56 | 14.44 |
| 8f4967522fa6 | Mackie MR5 | AudioTechnica AT2022 | 21.39 | 33.06 | 17.08 | 13.47 |
| c5b702c6639c | S2-010 | MacBook Pro 13 2020 Microphone | 25.00 | 3.75 | 5.42 | 13.19 |
| d154dc243923 | Sound Intone MS200 Headphones | Yeti USB | 15.97 | 27.08 | 23.75 | 12.92 |
| 41fe2dd222e1 | MacBook Pro 13 2017 built-in speakers | AudioTechnica capacitor AT4033a | 10.69 | 5.42 | 4.31 | 12.78 |
| dc573e363937 | Mackie MR5 | AudioTechnica AT4033a | 21.81 | 19.03 | 13.89 | 12.36 |
