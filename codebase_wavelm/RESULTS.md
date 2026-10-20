# B.Tech Project Experimental Results Summary

## 1. Standalone Single-Branch Baselines (ASVspoof 2019 PA Dev)
| Model / Architecture | Modality | Best Dev EER (%) | Notes |
|:---|:---|:---:|:---|
| **CQCC + GMM** (2017 V2) | Spectral Cepstral | 7.61% | Challenge baseline validation |
| **WavLM-Base+ (Layer 1 Probe)** | Self-Supervised SSL | 15.30% | Best of 13 transformer layers (Layer 12: 21.37%) |
| **LCNN-9 (MFM) Baseline** | Log-CQT Spectrogram | 5.45% | Strong competitive deep spectral baseline |

---

## 2. Multi-Modal Feature Fusion Results (Week 4 Milestone)
All fusion architectures trained for 15 epochs on ASVspoof 2019 PA:

| Fusion Strategy | Modalities Combined | Dev EER (%) | Absolute Improvement vs LCNN | Decision Gate Status |
|:---|:---|:---:|:---:|:---:|
| **Early Concatenation Fusion** | CQT + Layer-Weighted WavLM | **4.59%** | **-0.86%** | **PASSED (BEST)** |
| **Gated Fusion** | CQT + Layer-Weighted WavLM | **4.72%** | **-0.73%** | **PASSED** |
| **Cross-Attention Fusion** | Spatial CQT + Temporal WavLM | **4.89%** | **-0.56%** | **PASSED** |

---

## 3. Key Findings for Paper
1. **Hypothesis Confirmed:** Combining layer-weighted self-supervised speech representations with high-resolution spectral features beats either standalone branch across all 3 fusion paradigms.
2. **Early Concatenation wins in-domain:** Achieves the lowest error rate at **4.59% EER**, dropping nearly an entire percentage point from the 5.45% baseline.
3. **Next Step (Week 5):** Cross-dataset generalization testing on unseen acoustic environments (ASVspoof 2017 V2 / ReMASC).
