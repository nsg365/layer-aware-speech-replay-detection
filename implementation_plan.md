# Replay Attack Detection via Blind Subband Channel Estimation

## Working Title
**"Blind Subband Channel Estimation and Spectral Divergence Analysis for Speech Replay Attack Detection"**

---

## 1. The Core Insight (Why This Works)

Every replay attack passes the signal through **extra physical devices** — a loudspeaker, a second room, a second microphone. Each device is a linear filter with a transfer function. The cascade of these filters creates a **composite replay channel** $C(f)$ that distorts the signal.

**Our approach**: Instead of training a neural network to implicitly learn these distortions, we **explicitly estimate the channel** using classical signal processing, then **measure how different it is from a genuine channel** using information-theoretic divergences.

This is novel because:
1. Nobody has framed replay detection as **blind channel estimation** with formal hypothesis testing
2. Nobody has used **subband cepstral channel decomposition** — analysing the channel separately across frequency bands to exploit the fact that replay artifacts are **non-uniform across frequency**
3. Nobody has applied **Itakura-Saito divergence** as a detection criterion for anti-spoofing (despite it being the natural spectral distance measure with deep connections to information geometry)

---

## 2. Mathematical Framework

### 2.1 Signal Model

**Genuine utterance** at the ASV microphone:

$$y_g(t) = s(t) * h_{\text{vt}}(t) * h_{\text{room}}(t) * h_{\text{mic}}(t) + n(t)$$

where:
- $s(t)$: glottal excitation (quasi-periodic for voiced, noise for unvoiced)
- $h_{\text{vt}}(t)$: vocal tract impulse response (formant structure)
- $h_{\text{room}}(t)$: room impulse response (RIR)
- $h_{\text{mic}}(t)$: microphone impulse response
- $n(t)$: ambient noise

**Replayed utterance**:

$$y_r(t) = s(t) * h_{\text{vt}}(t) * \underbrace{h_{\text{room}_1}(t) * h_{\text{mic}_1}(t)}_{\text{recording}} * \underbrace{h_{\text{spk}}(t) * h_{\text{room}_2}(t) * h_{\text{mic}_2}(t)}_{\text{playback}} + n'(t)$$

### 2.2 Log-Spectral Domain (Where the Magic Happens)

Taking the DFT and then the logarithm:

$$\log|Y_g(f)| = \log|S(f)| + \log|H_{\text{vt}}(f)| + \log|H_{\text{room}}(f)| + \log|H_{\text{mic}}(f)|$$

$$\log|Y_r(f)| = \log|S(f)| + \log|H_{\text{vt}}(f)| + \underbrace{\log|H_{\text{room}_1}(f)| + \log|H_{\text{mic}_1}(f)| + \log|H_{\text{spk}}(f)| + \log|H_{\text{room}_2}(f)| + \log|H_{\text{mic}_2}(f)|}_{\Delta(f): \text{ replay channel in log-spectral domain}}$$

Key property: **convolution → addition in log-spectral domain**. The replay channel is an **additive distortion** $\Delta(f)$.

### 2.3 Cepstral Domain — Homomorphic Deconvolution

The cepstrum is the inverse DFT of the log-spectrum:

$$\hat{c}[n] = \text{IDFT}\{\log|Y(f)|\}$$

where $n$ is **quefrency** (units of time, but in the cepstral domain).

**Crucial property of cepstral decomposition:**

| Component | Quefrency region | Why |
|-----------|-----------------|-----|
| Vocal tract $\hat{h}_{\text{vt}}[n]$ | Low quefrency (0-30 samples at 16kHz) | Smooth spectral envelope → fast-decaying cepstrum |
| Speaker/Mic response | Low quefrency (0-20 samples) | Also smooth |
| Room impulse response | Mid quefrency (20-200 samples) | Dense reflections create mid-quefrency energy |
| Glottal pitch $\hat{s}[n]$ | Peak at fundamental period (~60-250 samples for 64-267 Hz pitch) | Harmonic structure creates periodic peak |

**Liftering** (cepstral filtering) isolates these components:

```
Low-pass lifter:  keep n < n_cut  → vocal tract + device responses
High-pass lifter: keep n > n_cut  → pitch + fine spectral structure
Band-pass lifter: keep n_low < n < n_high → channel (room) information
```

### 2.4 Subband Channel Estimation (Novel Contribution)

**Key insight**: The replay channel distortion $\Delta(f)$ is **not uniform across frequency**:

```
┌─────────────────────────────────────────────────────┐
│ Frequency   │ Dominant replay artifact               │
│─────────────│────────────────────────────────────────│
│ 0-500 Hz    │ Speaker box resonances, room modes     │
│ 500-2000 Hz │ Relatively clean (speaker sweet spot)  │
│ 2000-4000 Hz│ Microphone proximity effect, formants  │
│ 4000-8000 Hz│ Speaker roll-off, high-freq distortion │
│ >8000 Hz    │ Severe attenuation by cheap speakers   │
└─────────────────────────────────────────────────────┘
```

**Method**: Decompose the signal into $B$ subbands (we will experiment with $B \in \{4, 6, 8\}$), estimate the channel cepstrum **independently in each subband**, and create a **subband channel feature vector**:

$$\mathbf{x} = [\hat{c}_1^{\text{ch}}[0], ..., \hat{c}_1^{\text{ch}}[P], \hat{c}_2^{\text{ch}}[0], ..., \hat{c}_B^{\text{ch}}[P]]$$

where $\hat{c}_b^{\text{ch}}[n]$ is the channel cepstrum in subband $b$, and $P$ is the cepstral order.

Total feature dimensionality: $B \times (P + 1)$ — compact, interpretable, and each coefficient has a physical meaning.

### 2.5 Detection via Spectral Divergence (Novel Contribution)

During **enrollment**, we collect genuine utterances and compute the reference channel spectrum $\hat{P}_{\text{ref}}(f)$ for each subband.

During **verification**, we estimate the test channel spectrum $\hat{P}_{\text{test}}(f)$ and compute the **Itakura-Saito (IS) divergence**:

$$d_{IS}(\hat{P}_{\text{test}}, \hat{P}_{\text{ref}}) = \frac{1}{K} \sum_{k=1}^{K} \left[ \frac{\hat{P}_{\text{test}}(f_k)}{\hat{P}_{\text{ref}}(f_k)} - \log \frac{\hat{P}_{\text{test}}(f_k)}{\hat{P}_{\text{ref}}(f_k)} - 1 \right]$$

**Why Itakura-Saito?**
- It is the **natural divergence for spectral envelopes** (scale-invariant, penalises spectral peaks correctly)
- It is a **Bregman divergence**, which connects it to exponential families and information geometry
- It is mathematically related to the **KL divergence** between AR-modelled signals
- It has a beautiful property: $d_{IS}(P, Q) \geq 0$ with equality iff $P = Q$

The detection criterion is a **per-subband divergence vector**:

$$\mathbf{d} = [d_{IS}^{(1)}, d_{IS}^{(2)}, ..., d_{IS}^{(B)}]$$

A genuine utterance will have small divergences across all subbands. A replay will have **large divergences, especially in subbands where the replay device introduces distortion**.

### 2.6 Hypothesis Testing Framework

**Null hypothesis** $H_0$: The test utterance is genuine (channel divergence is small)  
**Alternative** $H_1$: The test utterance is replayed (channel divergence is large due to extra channel components)

**Test statistic** — weighted sum of subband divergences:

$$T(\mathbf{d}) = \sum_{b=1}^{B} w_b \cdot d_{IS}^{(b)}$$

where $w_b$ are learned weights (from training data) reflecting the **discriminative power of each subband**.

**Decision**: Accept if $T < \tau$, reject if $T \geq \tau$ (threshold $\tau$ set to achieve target EER).

This is a **Neyman-Pearson detector** — given a false acceptance rate constraint, it minimises the false rejection rate.

---

## 3. System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                    ENROLLMENT PHASE (one-time)                      │
│                                                                     │
│  Genuine Audio ──▶ STFT ──▶ Subband ──▶ Log-Spectrum ──▶ Cepstrum  │
│                          Decomposition              ──▶ Liftering   │
│                                                     ──▶ Channel     │
│                                                         Cepstrum    │
│                                                     ──▶ Reference   │
│                                                         Channel     │
│                                                         Statistics  │
│                                                         {μ_b, Σ_b} │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                    VERIFICATION PHASE (per test utterance)           │
│                                                                     │
│  Test Audio ──▶ STFT ──▶ Subband ──▶ Log-Spectrum ──▶ Cepstrum     │
│                       Decomposition              ──▶ Liftering      │
│                                                  ──▶ Channel        │
│                                                      Cepstrum       │
│                                          ┌───────────────┘          │
│                                          ▼                          │
│                              ┌─────────────────────┐                │
│                              │ Itakura-Saito        │                │
│     Reference ──────────────▶│ Divergence per       │──▶ d_b vector  │
│     Statistics               │ subband              │                │
│                              └─────────────────────┘                │
│                                          │                          │
│                                          ▼                          │
│                              ┌─────────────────────┐                │
│                              │ Weighted Sum         │                │
│                              │ T = Σ w_b · d_b     │──▶ T ≷ τ      │
│                              └─────────────────────┘    │    │      │
│                                                      Accept Reject  │
│                                                     (Genuine)(Replay)│
└─────────────────────────────────────────────────────────────────────┘
```

---

## 4. Tiered Deliverables

> [!IMPORTANT]
> This structure guarantees a strong BTP even if stretch goals aren't reached.

### Tier 1 — Guaranteed (Weeks 1-8)
**Minimum viable research contribution:**
- Subband cepstral channel estimation pipeline (from scratch)
- Feature extraction and statistical analysis (prove features are discriminative)
- GMM classifier on channel features → EER on ASVspoof 2019 PA
- Comparison with LFCC + GMM baseline
- **This alone is a solid B.Tech project**

### Tier 2 — Expected (Weeks 9-11)
**Paper-quality contribution:**
- Everything in Tier 1
- Itakura-Saito divergence-based detection framework
- Neyman-Pearson hypothesis testing formulation
- Neural baseline comparison (LCNN or AASIST on same data)
- Ablation studies (number of subbands, cepstral order, liftering parameters)
- Error analysis with spectrogram inspection
- **This is sufficient for a workshop paper or a conference submission**

### Tier 3 — Stretch (Weeks 12-13)
**Strong paper contribution:**
- Everything in Tier 2
- Cross-dataset evaluation (ASVspoof 2021 or Replay-Attack Database)
- Theoretical analysis: detectability bounds as a function of channel SNR
- Information-geometric interpretation of IS divergence on spectral manifold
- **This targets ICASSP or Interspeech**

---

## 5. 15-Week Roadmap (Aug 4 – Nov 15, 2026)

### Phase 1: Signal Processing Foundations + Data (Weeks 1-3)

| Week | Dates (approx) | Focus | Deliverable |
|------|-----------------|-------|-------------|
| **1** | Aug 4-10 | Audio signals, sampling, DFT/FFT, STFT. Load and visualize audio. Set up project structure. | `audio_utils.py`: load, resample, STFT, spectrogram plotting. Jupyter notebook with waveform + spectrogram visualisations of genuine vs. replay audio. |
| **2** | Aug 11-17 | Cepstrum, quefrency, liftering, homomorphic deconvolution. MFCC/LFCC from scratch. Mel scale, filter banks. | `features.py`: MFCC from scratch, cepstrum computation, liftering. Notebook showing source-channel separation in cepstral domain. |
| **3** | Aug 18-24 | ASVspoof 2019 PA: download, understand protocol, load metadata. Implement EER computation. Compute baseline statistics. | `dataset.py`: ASVspoof data loader. `evaluation.py`: EER, t-DCF computation. Statistical comparison of genuine vs. replay spectra. |

### Phase 2: Channel Estimation Engine (Weeks 4-6)

| Week | Dates (approx) | Focus | Deliverable |
|------|-----------------|-------|-------------|
| **4** | Aug 25-31 | Implement subband decomposition. Per-subband cepstral channel estimation via liftering. | `channel_estimation.py`: subband filter bank, per-subband channel cepstrum extraction. Visualisations of estimated channels for genuine vs. replay. |
| **5** | Sep 1-7 | Design channel features: subband channel cepstral coefficients, spectral flatness, channel energy profile. Statistical significance testing. | `channel_features.py`: feature extraction pipeline. Statistical analysis notebook (t-tests, KS tests, effect sizes per feature). |
| **6** | Sep 8-14 | Baseline classifier: GMM on channel features. Hyperparameter sweep (num subbands, cepstral order, lifter cutoff). First EER result. | **Milestone: First EER number.** GMM baseline results. Hyperparameter sensitivity analysis. |

### Phase 3: Divergence Framework (Weeks 7-9)

| Week | Dates (approx) | Focus | Deliverable |
|------|-----------------|-------|-------------|
| **7** | Sep 15-21 | Implement Itakura-Saito, KL, Bhattacharyya divergences. Build reference channel model from enrollment data. Divergence-based scoring. | `divergence.py`: spectral divergence functions. Reference channel estimation module. |
| **8** | Sep 22-28 | Complete detection system: weighted subband divergence → threshold → decision. Optimise weights. Evaluate on dev set. | **Milestone: Complete system.** Full pipeline working end-to-end. Dev set EER. |
| **9** | Sep 29 – Oct 5 | Neural baseline: train LCNN (or AASIST) on ASVspoof 2019 PA. Fair comparison with our method. | Neural baseline EER. Comparison table: our method vs. LFCC+GMM vs. neural. |

### Phase 4: Experiments & Analysis (Weeks 10-12)

| Week | Dates (approx) | Focus | Deliverable |
|------|-----------------|-------|-------------|
| **10** | Oct 6-12 | Full evaluation on ASVspoof 2019 PA eval set. Ablation studies: subband count, cepstral order, divergence type, lifter parameters. | Ablation table. DET curves. Per-attack-type analysis (ASVspoof has different replay configs). |
| **11** | Oct 13-19 | Error analysis: inspect misclassified samples. Visualise estimated channels for errors. Identify failure modes and refine. | Error analysis report. Spectrogram + channel visualisations of failure cases. System refinement. |
| **12** | Oct 20-26 | Stretch: cross-dataset evaluation OR theoretical analysis. Fusion of our features with neural embeddings. | Cross-dataset results OR theoretical detectability bound derivation. |

### Phase 5: Writing & Defence (Weeks 13-15)

| Week | Dates (approx) | Focus | Deliverable |
|------|-----------------|-------|-------------|
| **13** | Oct 27 – Nov 2 | Report writing: Introduction, Literature Review, Mathematical Framework, System Architecture. | Chapters 1-4 draft. Architecture diagrams. |
| **14** | Nov 3-9 | Report writing: Experiments, Results, Ablation, Error Analysis, Conclusion. | Complete report draft. |
| **15** | Nov 10-15 | Presentation. Viva preparation. Mock Q&A. Final revisions. | Slides. Viva prep document. Final submission. |

---

## 6. Publication Strategy

> [!TIP]
> **Primary target**: ICASSP 2027 (submission deadline typically ~October/November 2026)  
> **Secondary target**: Interspeech 2027 (deadline typically ~March 2027)  
> **Backup**: IEEE Signal Processing Letters (journal, no deadline)
>
> ICASSP deadline will likely fall during your experimentation phase (Weeks 10-12). If results look strong by Week 10, we can push for an ICASSP submission while continuing the BTP report. Otherwise, Interspeech gives you more time.

### What Makes This Publishable

A reviewer will ask: *"Why should I care about this paper?"*

Our answer:
1. **Novel formulation**: We reframe replay detection from pattern classification to channel estimation — this is a conceptual shift
2. **Physically grounded features**: Every feature has a physical interpretation (you can point to the loudspeaker rolloff in your estimated channel)
3. **Mathematical framework**: IS divergence + Neyman-Pearson testing provides theoretical grounding, not just empirical results
4. **Interpretability**: Unlike neural black boxes, we can explain *why* each sample is classified as genuine or replay
5. **Complementary to neural methods**: Our features can be fused with neural embeddings for further improvement

---

## 7. Risk Analysis

| Risk | Impact | Likelihood | Mitigation |
|------|--------|------------|------------|
| Homomorphic deconvolution gives poor source-channel separation | High | Medium | Use long analysis windows (50-100ms), pitch-adaptive liftering, test multiple lifter designs |
| Subband channel features are not discriminative enough | High | Low | We have statistical tests at Week 5 to catch this early. Fallback: use full-band channel features + other classical features (LFCC, CQCC) |
| Dataset download issues / ASVspoof access | Medium | Low | Register early (Week 0). Alternative: start with Replay-Attack Database (freely available) |
| EER is significantly worse than neural baselines | Medium | Medium | This is acceptable for a paper IF we show complementary information. Fusion experiment (our features + neural) can recover performance |
| ICASSP deadline too tight | Low | Medium | Default to Interspeech or SPL. BTP report is the priority |

---

## 8. Project Structure (Proposed)

```
BTP/
├── configs/                  # Hyperparameter configs (YAML)
├── data/                     # Dataset symlinks/paths (not checked into git)
├── src/
│   ├── audio_utils.py        # Audio I/O, resampling, STFT
│   ├── features.py           # MFCC, LFCC, cepstrum (from scratch)
│   ├── channel_estimation.py # Subband decomposition, liftering, channel cepstrum
│   ├── channel_features.py   # Feature extraction pipeline
│   ├── divergence.py         # IS, KL, Bhattacharyya divergences
│   ├── detector.py           # GMM, hypothesis test, threshold
│   ├── evaluation.py         # EER, t-DCF, DET curves
│   └── visualization.py      # Plotting utilities
├── notebooks/
│   ├── 01_audio_basics.ipynb
│   ├── 02_cepstral_analysis.ipynb
│   ├── 03_channel_estimation.ipynb
│   ├── 04_divergence_analysis.ipynb
│   └── 05_evaluation.ipynb
├── experiments/               # W&B configs, training scripts
├── results/                   # Saved results, figures, tables
├── report/                    # LaTeX report
└── README.md
```

---

## User Review Required

> [!IMPORTANT]
> **Direction confirmation**: Are you satisfied with this single focused direction (Subband Channel Estimation + IS Divergence)? Or would you like to explore one of the other directions from the previous plan?

> [!IMPORTANT]  
> **Dataset access**: You need to register and download **ASVspoof 2019 Physical Access (PA)** from the official ASVspoof website (or potentially Zenodo/HuggingFace). Please start this process immediately — downloads can take time. Do you need help with this?

> [!WARNING]
> **ICASSP 2027 deadline**: If you want to target ICASSP, we need to check the exact submission deadline. It may fall in late October or November 2026, which means we'd need results by ~Week 10. Is this a hard goal or a "nice to have"?

## Open Questions

1. **Mid-semester review**: When is your mid-semester review or progress presentation? This affects pacing.
2. **BTP format**: Does your department require a specific report format or template?
3. **Co-authors**: Will your faculty advisor be a co-author on the paper? Do they need to approve the research direction?
4. **ASVspoof registration**: Have you already registered on the ASVspoof website? If not, please do so this week.
5. **Python environment**: Are you using conda, venv, or something else? Let's standardise from day one.
