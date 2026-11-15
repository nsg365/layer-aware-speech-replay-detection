# P3: cascade acceptance with CM thresholds fixed without test data

ASV threshold 0.356652 (held-out ReMASC Core speakers) in every case. CM thresholds: **paper** = the score below which 10% of the test set's genuine target trials fall (set with test labels; Tables 8-9); **calib** = EER point on 2019 PA Dev genuine + RLS pseudo-replays (seed 999); **dev2017** = EER point on 2017 V2 Dev. Shares in %, mean over 3 seeds per detector.

## Thresholds per run (log-odds) and the EER of the run on the calibration set

| Run | calib threshold | calib-set EER | dev2017 threshold | 2017 Dev EER |
|---|---|---|---|---|
| ecapa_sb_wavlm_L0-4_c512_trim40 | -0.800 | 37.44 | -4.086 | 27.88 |
| ecapa_sb_wavlm_L0-4_c512_trim40_seed1 | -1.186 | 36.89 | -3.273 | 30.29 |
| ecapa_sb_wavlm_L0-4_c512_trim40_seed2 | -1.388 | 37.02 | -4.192 | 29.53 |
| train2017_ecapa_sb_wavlm_L0-4_c512_trim40 | 9.170 | 39.56 | 15.164 | 20.70 |
| train2017_ecapa_sb_wavlm_L0-4_c512_trim40_seed1 | 7.517 | 40.05 | 16.475 | 19.76 |
| train2017_ecapa_sb_wavlm_L0-4_c512_trim40_seed2 | 6.703 | 39.29 | 15.331 | 22.51 |
| trainremasc_ecapa_sb_wavlm_L0-4_c512_trim40 | -8.667 | 34.54 | 0.879 | 21.75 |
| trainremasc_ecapa_sb_wavlm_L0-4_c512_trim40_seed1 | -7.816 | 35.03 | -0.072 | 17.83 |
| trainremasc_ecapa_sb_wavlm_L0-4_c512_trim40_seed2 | -6.183 | 35.44 | 2.606 | 18.89 |
| ecapa_wavlm_L0-4_c512_trim40_rlsonly | 0.730 | 4.35 | -3.925 | 19.12 |
| ecapa_wavlm_L0-4_c512_trim40_rlsonly_seed1 | 0.349 | 4.94 | -3.211 | 20.64 |
| ecapa_wavlm_L0-4_c512_trim40_rlsonly_seed2 | 0.397 | 4.59 | -4.026 | 18.83 |

## Overall acceptance per test set: real users (targets), impostors (non-targets), replays

### 2017 V2 Eval

| Detector | Scheme | Targets accepted | Non-targets accepted | Replays accepted |
|---|---|---|---|---|
| ASV alone | - | 99.4 | 1.7 | 90.5 |
| 2019 PA | paper | 89.5 | 1.5 | 66.7 |
| 2019 PA | calib | 19.4 | 0.2 | 3.5 |
| 2019 PA | dev2017 | 47.9 | 0.8 | 16.7 |
| 2017 V2 train | paper | 89.5 | 1.6 | 33.0 |
| 2017 V2 train | calib | 94.1 | 1.6 | 40.0 |
| 2017 V2 train | dev2017 | 80.7 | 1.5 | 24.2 |
| ReMASC Core | paper | 89.6 | 1.6 | 19.1 |
| ReMASC Core | calib | 96.3 | 1.7 | 29.7 |
| ReMASC Core | dev2017 | 75.7 | 1.3 | 10.2 |
| RLS (simulation only) | paper | 89.7 | 1.6 | 19.5 |
| RLS (simulation only) | calib | 62.8 | 1.3 | 5.2 |
| RLS (simulation only) | dev2017 | 85.8 | 1.6 | 15.4 |

### ReMASC Eval

| Detector | Scheme | Targets accepted | Non-targets accepted | Replays accepted |
|---|---|---|---|---|
| ASV alone | - | 88.2 | 0.3 | 73.6 |
| 2019 PA | paper | 80.9 | 0.3 | 51.7 |
| 2019 PA | calib | 30.8 | 0.1 | 3.7 |
| 2019 PA | dev2017 | 56.4 | 0.2 | 17.4 |
| 2017 V2 train | paper | 78.9 | 0.2 | 54.3 |
| 2017 V2 train | calib | 39.3 | 0.1 | 5.1 |
| 2017 V2 train | dev2017 | 20.2 | 0.0 | 0.3 |
| ReMASC Core | paper | 82.0 | 0.3 | 5.1 |
| ReMASC Core | calib | 84.5 | 0.3 | 9.4 |
| ReMASC Core | dev2017 | 73.2 | 0.2 | 1.1 |
| RLS (simulation only) | paper | 81.8 | 0.3 | 56.7 |
| RLS (simulation only) | calib | 56.3 | 0.2 | 21.1 |
| RLS (simulation only) | dev2017 | 75.7 | 0.3 | 45.9 |

### 2021 PA real

| Detector | Scheme | Targets accepted | Non-targets accepted | Replays accepted |
|---|---|---|---|---|
| ASV alone | - | 99.8 | 1.4 | 98.5 |
| 2019 PA | paper | 89.8 | 1.2 | 77.6 |
| 2019 PA | calib | 1.2 | 0.0 | 5.7 |
| 2019 PA | dev2017 | 15.7 | 0.2 | 20.4 |
| 2017 V2 train | paper | 89.8 | 1.3 | 61.2 |
| 2017 V2 train | calib | 56.0 | 0.9 | 16.2 |
| 2017 V2 train | dev2017 | 20.9 | 0.3 | 2.0 |
| ReMASC Core | paper | 89.8 | 1.2 | 67.9 |
| ReMASC Core | calib | 63.0 | 0.9 | 8.6 |
| ReMASC Core | dev2017 | 26.4 | 0.4 | 0.4 |
| RLS (simulation only) | paper | 89.9 | 1.3 | 77.9 |
| RLS (simulation only) | calib | 4.6 | 0.1 | 2.1 |
| RLS (simulation only) | dev2017 | 24.5 | 0.4 | 12.3 |

### 2021 PA simulated

| Detector | Scheme | Targets accepted | Non-targets accepted | Replays accepted |
|---|---|---|---|---|
| ASV alone | - | 99.9 | 1.5 | 99.3 |
| 2019 PA | paper | 89.9 | 1.4 | 84.3 |
| 2019 PA | calib | 23.2 | 0.4 | 23.2 |
| 2019 PA | dev2017 | 57.3 | 0.9 | 53.7 |
| 2017 V2 train | paper | 90.0 | 1.4 | 54.4 |
| 2017 V2 train | calib | 79.3 | 1.3 | 37.8 |
| 2017 V2 train | dev2017 | 47.0 | 0.8 | 9.1 |
| ReMASC Core | paper | 89.9 | 1.4 | 58.2 |
| ReMASC Core | calib | 65.3 | 1.0 | 11.4 |
| ReMASC Core | dev2017 | 30.5 | 0.5 | 0.9 |
| RLS (simulation only) | paper | 89.9 | 1.4 | 72.9 |
| RLS (simulation only) | calib | 18.3 | 0.3 | 9.7 |
| RLS (simulation only) | dev2017 | 49.8 | 0.8 | 30.4 |

### 2019 PA Dev

| Detector | Scheme | Targets accepted | Non-targets accepted | Replays accepted |
|---|---|---|---|---|
| ASV alone | - | 95.7 | 3.1 | 73.1 |
| 2019 PA | paper | 86.2 | 3.0 | 12.1 |
| 2019 PA | calib | 63.5 | 2.2 | 5.5 |
| 2019 PA | dev2017 | 87.5 | 3.0 | 13.2 |
| 2017 V2 train | paper | 86.9 | 2.7 | 46.0 |
| 2017 V2 train | calib | 55.5 | 1.8 | 21.2 |
| 2017 V2 train | dev2017 | 29.9 | 0.9 | 8.9 |
| ReMASC Core | paper | 86.4 | 2.3 | 59.2 |
| ReMASC Core | calib | 65.6 | 1.5 | 29.0 |
| ReMASC Core | dev2017 | 41.5 | 0.7 | 11.7 |

## Per-condition replay acceptance (calib / dev2017; paper in brackets)

### 2017 V2 Eval by playback device type

| Condition | Trials | ASV | 2019 PA | 2017 V2 train | ReMASC Core | RLS (simulation only) |
|---|---|---|---|---|---|---|
| Studio monitors | 4497 | 98.7 | 3.5 / 18.7 (71.3) | 74.8 / 44.0 (61.9) | 41.8 / 9.9 (24.3) | 4.6 / 17.7 (23.3) |
| PC / multimedia speakers | 1752 | 97.1 | 2.5 / 15.9 (71.1) | 3.3 / 0.2 (1.3) | 2.3 / 0.1 (0.3) | 0.6 / 3.8 (5.8) |
| Laptop / tablet / phone speakers | 4428 | 77.4 | 0.5 / 6.9 (54.7) | 4.9 / 0.5 (1.8) | 10.5 / 0.7 (3.6) | 1.1 / 5.4 (7.8) |
| Headphones | 788 | 97.1 | 14.4 / 42.8 (83.2) | 81.9 / 56.1 (73.0) | 85.4 / 48.1 (73.6) | 14.4 / 42.3 (50.9) |
| Line output (no loudspeaker) | 543 | 99.5 | 14.4 / 45.5 (87.2) | 96.8 / 83.9 (93.1) | 94.3 / 67.2 (84.3) | 46.1 / 75.9 (82.5) |
| All replays | 12008 | 90.5 | 3.5 / 16.7 (66.7) | 40.0 / 24.2 (33.0) | 29.7 / 10.2 (19.1) | 5.2 / 15.4 (19.5) |

### 2017 V2 Eval by environment

| Condition | Trials | ASV | 2019 PA | 2017 V2 train | ReMASC Core | RLS (simulation only) |
|---|---|---|---|---|---|---|
| Anechoic room / studio | 1090 | 98.8 | 2.1 / 16.3 (78.6) | 80.7 / 46.5 (66.2) | 2.4 / 0.0 (0.1) | 1.9 / 12.9 (18.8) |
| Home | 3323 | 79.3 | 2.9 / 16.0 (68.4) | 20.8 / 14.7 (17.7) | 24.2 / 5.8 (13.5) | 1.8 / 7.4 (10.2) |
| Office | 6013 | 95.3 | 3.3 / 15.3 (62.2) | 39.7 / 22.0 (32.2) | 31.6 / 9.3 (19.6) | 4.4 / 14.6 (18.6) |
| Balcony (outdoor) | 754 | 80.4 | 0.8 / 6.7 (55.5) | 16.5 / 1.9 (7.2) | 15.5 / 1.9 (6.8) | 3.2 / 14.3 (19.0) |
| Canteen | 285 | 99.3 | 5.6 / 29.7 (85.2) | 68.7 / 40.4 (56.5) | 73.7 / 32.0 (56.0) | 5.0 / 22.9 (30.9) |
| Analog wire (no acoustic path) | 543 | 99.5 | 14.4 / 45.5 (87.2) | 96.8 / 83.9 (93.1) | 94.3 / 67.2 (84.3) | 46.1 / 75.9 (82.5) |

### 2017 V2 Eval by recording device

| Condition | Trials | ASV | 2019 PA | 2017 V2 train | ReMASC Core | RLS (simulation only) |
|---|---|---|---|---|---|---|
| Smartphone / tablet | 5092 | 88.3 | 1.8 / 13.8 (67.2) | 32.3 / 15.5 (24.1) | 14.2 / 1.6 (5.6) | 2.3 / 9.5 (12.8) |
| Studio microphone / handy recorder | 4581 | 92.2 | 3.2 / 17.2 (69.8) | 46.7 / 29.5 (39.4) | 39.3 / 10.2 (23.9) | 3.8 / 15.2 (20.4) |
| Headset / lavalier / webcam / PC input | 1974 | 90.7 | 6.2 / 17.6 (53.8) | 34.0 / 22.8 (30.2) | 35.8 / 21.6 (30.7) | 9.8 / 20.8 (24.0) |
| Line input (no microphone) | 361 | 99.5 | 15.3 / 48.5 (90.0) | 96.9 / 85.5 (93.3) | 93.8 / 67.3 (84.7) | 39.8 / 70.8 (78.3) |

### ReMASC Eval by playback device

| Condition | Trials | ASV | 2019 PA | 2017 V2 train | ReMASC Core | RLS (simulation only) |
|---|---|---|---|---|---|---|
| playback 1 ATH-AD700X headphones | 1016 | 89.6 | 0.3 / 9.3 (59.4) | 9.7 / 0.6 (74.3) | 18.5 / 2.7 (10.7) | 32.4 / 63.9 (77.0) |
| playback 2 iPod Touch | 965 | 66.7 | 0.1 / 6.5 (33.4) | 3.5 / 0.2 (51.9) | 11.7 / 1.1 (6.5) | 24.9 / 51.0 (60.4) |
| playback 3 Sony SRS-X11 | 1283 | 70.2 | 4.5 / 20.0 (50.7) | 6.2 / 0.4 (54.9) | 4.6 / 0.3 (1.9) | 15.5 / 34.6 (44.4) |
| playback 4 Sony SRS-X5 | 1547 | 70.5 | 3.1 / 18.9 (53.7) | 2.6 / 0.1 (40.7) | 4.8 / 0.3 (2.3) | 16.2 / 39.7 (50.8) |
| playback 5 vehicle speaker | 495 | 72.3 | 17.0 / 43.5 (67.7) | 3.6 / 0.2 (59.1) | 12.8 / 2.2 (7.4) | 19.9 / 47.7 (58.9) |
| All replays | 5306 | 73.6 | 3.7 / 17.4 (51.7) | 5.1 / 0.3 (54.3) | 9.4 / 1.1 (5.1) | 21.1 / 45.9 (56.7) |

### ReMASC Eval by environment

| Condition | Trials | ASV | 2019 PA | 2017 V2 train | ReMASC Core | RLS (simulation only) |
|---|---|---|---|---|---|---|
| env 1 outdoor | 453 | 86.5 | 3.8 / 16.5 (56.9) | 16.5 / 0.4 (82.6) | 6.4 / 1.0 (4.0) | 4.0 / 21.3 (35.8) |
| env 2 indoor 1 | 2296 | 71.8 | 1.7 / 15.3 (49.1) | 3.5 / 0.3 (46.4) | 10.8 / 1.4 (6.4) | 20.7 / 44.4 (55.5) |
| env 3 indoor 2 | 957 | 86.5 | 0.7 / 10.7 (57.6) | 6.9 / 0.3 (71.1) | 7.9 / 0.3 (3.1) | 32.4 / 64.6 (75.8) |
| env 4 vehicle | 1600 | 64.6 | 8.2 / 24.6 (50.3) | 3.1 / 0.2 (47.5) | 9.1 / 1.0 (4.7) | 19.7 / 43.9 (53.0) |
| All replays | 5306 | 73.6 | 3.7 / 17.4 (51.7) | 5.1 / 0.3 (54.3) | 9.4 / 1.1 (5.1) | 21.1 / 45.9 (56.7) |

### 2021 PA real by replay device

| Condition | Trials | ASV | 2019 PA | 2017 V2 train | ReMASC Core | RLS (simulation only) |
|---|---|---|---|---|---|---|
| replay device s2 | 19440 | 98.7 | 3.6 / 18.1 (79.3) | 15.9 / 1.8 (62.8) | 5.5 / 0.1 (65.2) | 1.8 / 11.7 (78.5) |
| replay device s3 | 19440 | 98.6 | 5.0 / 17.0 (73.0) | 16.2 / 1.9 (60.2) | 6.1 / 0.1 (64.0) | 1.8 / 10.4 (74.2) |
| replay device s4 | 19440 | 98.2 | 8.3 / 26.1 (80.5) | 16.4 / 2.2 (60.6) | 14.1 / 0.8 (74.6) | 2.5 / 14.8 (81.1) |
| All replays | 58320 | 98.5 | 5.7 / 20.4 (77.6) | 16.2 / 2.0 (61.2) | 8.6 / 0.4 (67.9) | 2.1 / 12.3 (77.9) |

### 2021 PA real by attacker-to-talker distance

| Condition | Trials | ASV | 2019 PA | 2017 V2 train | ReMASC Core | RLS (simulation only) |
|---|---|---|---|---|---|---|
| attacker-to-talker distance c2 | 18720 | 97.0 | 11.1 / 33.2 (90.1) | 10.5 / 1.0 (49.9) | 5.7 / 0.2 (65.4) | 2.4 / 12.8 (74.8) |
| attacker-to-talker distance c3 | 19440 | 99.0 | 3.5 / 15.2 (68.8) | 17.7 / 2.2 (65.1) | 6.8 / 0.2 (64.1) | 2.2 / 13.0 (80.1) |
| attacker-to-talker distance c4 | 20160 | 99.4 | 2.7 / 13.6 (74.5) | 20.0 / 2.7 (68.0) | 13.0 / 0.7 (74.0) | 1.6 / 11.0 (78.8) |
| All replays | 58320 | 98.5 | 5.7 / 20.4 (77.6) | 16.2 / 2.0 (61.2) | 8.6 / 0.4 (67.9) | 2.1 / 12.3 (77.9) |

### 2019 PA Dev by attack

| Condition | Trials | ASV | 2019 PA | 2017 V2 train | ReMASC Core | RLS (simulation only) |
|---|---|---|---|---|---|---|
| AA (recorded close, high-quality loudspeaker) | 3572 | 84.4 | 27.2 / 53.1 (50.8) | 49.3 / 26.9 (75.5) | 56.8 / 35.8 (76.3) | n/a |
| AB (recorded close, medium-quality loudspeaker) | 3572 | 82.8 | 1.2 / 7.4 (5.8) | 28.4 / 14.1 (53.6) | 36.6 / 15.6 (69.2) | n/a |
| AC (recorded close, low-quality loudspeaker) | 3572 | 76.1 | 0.8 / 3.2 (2.5) | 6.9 / 0.9 (32.1) | 23.5 / 3.7 (62.3) | n/a |
| BA (recorded medium, high-quality loudspeaker) | 1928 | 74.5 | 8.2 / 22.6 (20.7) | 30.7 / 11.0 (61.0) | 33.4 / 14.6 (58.3) | n/a |
| BB (recorded medium, medium-quality loudspeaker) | 1928 | 72.6 | 0.4 / 3.0 (2.4) | 18.5 / 6.5 (44.0) | 22.9 / 7.8 (56.3) | n/a |
| BC (recorded medium, low-quality loudspeaker) | 1928 | 64.7 | 0.1 / 1.2 (0.8) | 4.0 / 0.7 (24.1) | 16.5 / 2.1 (50.8) | n/a |
| CA (recorded far, high-quality loudspeaker) | 2600 | 69.2 | 4.1 / 12.8 (11.5) | 25.3 / 7.8 (55.1) | 25.6 / 9.2 (51.1) | n/a |
| CB (recorded far, medium-quality loudspeaker) | 2600 | 66.1 | 0.5 / 2.6 (2.2) | 14.2 / 4.7 (38.1) | 18.6 / 5.2 (50.2) | n/a |
| CC (recorded far, low-quality loudspeaker) | 2600 | 57.1 | 0.0 / 0.9 (0.7) | 2.8 / 0.3 (19.3) | 12.7 / 1.2 (43.3) | n/a |
| All replays | 24300 | 73.1 | 5.5 / 13.2 (12.1) | 21.2 / 8.9 (46.0) | 29.0 / 11.7 (59.2) | n/a |
