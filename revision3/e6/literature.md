# E6: published cross-corpus results on our test corpora (numbers only from the papers; checked 2026-11-20)

Every number below was read from the paper's own text or table (extracted from the PDF / arXiv HTML), not from search
snippets. Our numbers for comparison are from the paper and revision2/revision3 result files.

| Paper | System | Training data | Test | Reported | Protocol differences vs ours |
|---|---|---|---|---|---|
| Wang et al., Interspeech 2019, "Cross-domain replay spoofing attack detection using domain adversarial training" (Table 3) | LCNN | BTAS-PA 2016 train | ASVspoof 2017 V2 eval | **16.94 % EER** | Real replays in training (BTAS 2016 PA); single run; no trimming stated |
| same | LCNN-DAT | BTAS-PA 2016 train + unlabelled 2017 V2 train (domain adversarial) | ASVspoof 2017 V2 eval | **15.56 % EER** | Uses unlabelled target-corpus audio (we use none) |
| same | LCNN | 2017 V2 train (in-domain) | 2017 V2 eval | 12.39 % EER | in-domain reference |
| Gong et al., Interspeech 2019, "ReMASC" (Table 3) | CQCC-GMM (ASVspoof 2017 baseline) | RedDots Replayed train + dev (= ASVspoof 2017 v1 data) | ReMASC, per environment A / B / C / D | **47.1 / 44.5 / 49.0 / 39.6 % EER** | Per environment, not pooled; which ReMASC part is tested is not stated as Core/Eval; v1 labels |
| same (Section 4) | CQCC-GMM | RedDots Replayed train + dev + all of ReMASC | RedDots Replayed eval (ASVspoof 2017 v1 eval) | 20.2 % EER (23.9 % without ReMASC) | Mixes ReMASC with in-domain data; v1 eval, not V2 |
| Neri & Virtanen, IEEE MMSP 2026, "Acoustic Simulation Framework for Multi-channel Replay Speech Detection" (Tables 3, 4) | M-ALRAD (multi-channel beamformer + detector), best feature set BF + per-ch + IPD, averaged over 4 arrays | Simulation only (EARS speech, WHAMR! noise, Pyroomacoustics rooms, measured loudspeaker directivity) | ReMASC Env A / B / C / D | **49.2 / 60.2 / 31.5 / 48.4 % EER** (Table 4); best single entries per environment in Table 3: 37.0 (A, D4 7 ch), 46.8 (B, D2 4 ch), 19.2 (C, D3 6 ch), 41.7 (D, D4 7 ch) | 2-7 microphones (we use 1 channel); per environment; ReMASC split not stated; mean ± 95 % CI over 5 runs |
| Chettri, Kinnunen & Benetos, arXiv 2004.01922 (2020), "Subband modeling for spoofing detection" (Table 6) | CNN on full-band spectrogram | ASVspoof 2017 V2 / ASVspoof 2019 PA | ASVspoof 2019 PA **real** replay test set | 41.29 % / 34.25 % EER (best subband model 27.22 % trained on 2019 PA) | Test set not public (organisers' data); not one of our test sets |
| Yamagishi et al., ASVspoof 2021 Workshop, "ASVspoof 2021: accelerating progress…" (Table 6) | Best submission T07 (ensemble, VAE + GMM) | ASVspoof 2019 PA (challenge rules) | ASVspoof 2021 PA evaluation set (all) | **24.25 % EER**, min t-DCF 0.6824; baselines B01 38.07, B02 39.54, B03 44.77, B04 48.60 % | Full evaluation set and pooled challenge metric; ours: random 10 % draw of the same set (C1b) |

Ours for reference (same corpora; ECAPA on WavLM L0-4, single channel, 3 seeds):
- 2017 V2 Eval: ReMASC Core 15.20 ± 0.30; RLS (simulation only) 15.41 ± 0.62; 2019 PA 34.32 ± 1.99 (Table 3, Table 6).
- ReMASC Eval (pooled, 11 speakers): RLS 34.51 ± 1.56; 2019 PA 37.58 (Table 6).
- 2021 PA evaluation set, 10 % draw: ReMASC 29.97, 2017 V2 train 37.39, RLS 40.04, 2019 PA 50.11 (C1b).

Reading (for the paper, stated plainly):
- On 2017 V2 Eval, an LCNN trained on another real replay corpus (BTAS-PA 2016) already reached 16.94 % (Wang et al.
  2019), in the same range as our ReMASC (15.20) and RLS (15.41) detectors. Our cross-corpus 2017 V2 result is not new
  as a number; what is new is reaching it without any replay recordings (RLS).
- On 2021 PA, the best challenge submission trained on 2019 PA (24.25 %, full set, ensemble) beats every detector of
  ours, including ReMASC training (29.97 % on a 10 % draw). It beats RLS (40.04 %) by far.
- On ReMASC, no published number is directly comparable to our pooled single-channel ReMASC Eval EER: Gong et al. and
  Neri & Virtanen report per environment, and Neri & Virtanen use 2-7 channels. Their simulation-only multi-channel
  detector is at 31.5-60.2 % per environment (array average), in the range of our 34.51 % pooled.

Not found / not accessible: no published system trained on 2019 PA and tested on 2017 V2 Eval with a reported EER was
found (Chettri et al. 2020 evaluate on the 2019 real set instead); no pooled ReMASC Eval number from another group.
