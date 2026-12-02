# ASVspoof 2017 Version 2.0: Dataset Characterization & Research Roadmap
**B.Tech Project (BTP) — 7th Semester | Speech Replay Attack Detection**  
**Department of EECE, IIT Dharwad**

---

## 1. Executive Summary & Research Context

The core objective of this BTP is not merely to train a deep learning classifier to maximize validation accuracy, but to **investigate the underlying acoustic and signal-processing properties** that distinguish genuine human speech from replayed speech.

### Central Research Question:
> *"Do deep learning replay detectors learn physically meaningful acoustic replay artifacts (e.g., loudspeaker non-linearities, room reverberation, high-frequency roll-off), or do they merely exploit dataset-specific recording channel shortcuts?"*

This document provides:
1. **The ASVspoof Benchmark Roadmap**: Clarification of replay tracks across ASVspoof editions (2015, 2017, 2019, 2021).
2. **ASVspoof 2017 Version 2.0 Characterization**: Complete empirical audit of audio formats, speaker partitioning, and replay configurations.
3. **Critical Dataset Hazards**: Quantitative evidence of recording device bias and unseen configuration shifts.
4. **Physical Signal Model of Replay**: Mathematical formulation of the double-channel acoustic degradation.
5. **7th Semester Experimental Milestones**: Phased implementation plan focusing on baseline models and frequency-domain explainability.

---

## 2. Clarifying the ASVspoof Challenge Evolution (2015 – 2021)

A common point of ambiguity in the literature is the categorization of spoofing attacks. The ASVspoof challenge series categorizes attacks into three distinct tracks:

| Challenge | Track | Attack Category | Generation Mechanism | Relevance to Replay Research |
| :--- | :---: | :---: | :---: | :---: |
| **ASVspoof 2015** | **LA** | Logical Access | Text-to-Speech (TTS) & Voice Conversion (VC) algorithms | ❌ Out of Scope (Purely synthetic) |
| **ASVspoof 2017 (V2)** | **PA / Replay** | **Physical Replay** | Replayed RedDots recordings across 62 real acoustic configurations | ⭐️ **Primary 7th Sem Baseline** |
| **ASVspoof 2019** | **LA**<br>**PA** | Logical Access<br>**Physical Access** | **LA**: Modern neural TTS / VC<br>**PA**: **Replay attacks** simulated with controlled Room Impulse Responses ($T_{60}$, room dimensions, mic/speaker distances $D_s, D_a$) + real rooms | ⭐️ **Phase 2 Target Dataset** |
| **ASVspoof 2021** | **LA**<br>**PA**<br>**DF** | Logical Access<br>**Physical Access**<br>Deepfake | **LA**: TTS/VC over telephony codecs<br>**PA**: **Replay attacks** under unconstrained, crowd-sourced playback & severe channel mismatch<br>**DF**: Lossy compressed audio | ⭐️ **Generalization Benchmark** |

> [!IMPORTANT]
> **Key Takeaway for Research Planning**:  
> Replay attacks are officially designated as **Physical Access (PA)**. Both **ASVspoof 2019 PA** and **ASVspoof 2021 PA** are dedicated replay detection tracks. Starting with **ASVspoof 2017 V2** establishes the core foundation on real hardware captures before transitioning to the controlled acoustic sweeps of 2019 PA.

---

## 3. ASVspoof 2017 Version 2.0: Empirical Dataset Breakdown

All statistics below were verified directly on the local dataset extracted in the workspace.

### 3.1 Audio Signal Specifications
* **File Format**: Standard RIFF/WAVE (`.wav`)
* **Sampling Rate ($F_s$)**: $16,000\text{ Hz}$ ($16\text{ kHz}$)
* **Encoding**: 16-bit signed Linear PCM (Mono, 2 bytes/sample)
* **Lexical Content**: 10 fixed, phonetically balanced phrases from the RedDots corpus (`S01` to `S10`).

#### Audio Duration Distribution:
| Split | Class | Count | Mean ($\mu$) | Median | Min | Max | Std ($\sigma$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** | Genuine | 1,507 | $2.785\text{ s}$ | $2.712\text{ s}$ | $0.998\text{ s}$ | $5.630\text{ s}$ | $0.772\text{ s}$ |
| **Train** | Spoof | 1,507 | $2.526\text{ s}$ | $2.451\text{ s}$ | $0.793\text{ s}$ | $5.322\text{ s}$ | $0.758\text{ s}$ |
| **Dev** | Genuine | 760 | $3.089\text{ s}$ | $2.974\text{ s}$ | $0.685\text{ s}$ | $10.909\text{ s}$ | $1.209\text{ s}$ |
| **Dev** | Spoof | 950 | $2.989\text{ s}$ | $2.704\text{ s}$ | $0.939\text{ s}$ | $10.870\text{ s}$ | $1.601\text{ s}$ |

---

### 3.2 Protocol Architecture & Partitioning

The protocol files (`ASVspoof2017_V2_{train.trn, dev.trl, eval.trl}.txt`) contain 7 space-separated columns:
$$\text{Row} = [\text{file\_id}, \text{ key}, \text{ speaker\_id}, \text{ phrase\_id}, \text{ env\_id}, \text{ playback\_id}, \text{ record\_id}]$$

```
Total Dataset: 18,030 trials across 42 Speakers (M0001 – M0042)
├── Train Set:  3,014 trials  (1,507 Genuine / 1,507 Spoof)  → 10 Speakers (M0001–M0010)
├── Dev Set:    1,710 trials  (  760 Genuine /   950 Spoof)  →  8 Speakers (M0011–M0018)
└── Eval Set:  13,306 trials  (1,298 Genuine / 12,008 Spoof) → 24 Speakers (M0019–M0042)
```

* **Speaker Disjointness**: $\text{Train} \cap \text{Dev} \cap \text{Eval} = \emptyset$. There is **zero speaker leakage** across splits.

---

### 3.3 Replay Configuration Analysis (The Critical Dimension)

A **Replay Configuration** is defined as the triplet:
$$\text{Config}_k = (\text{Environment } E_i, \text{ Playback Device } P_j, \text{ Recording Device } R_m)$$

```
Dataset Totals: 26 Environments (E01–E26) | 26 Playback Devices (P01–P26) | 25 Recording Devices (R01–R25)
Total Unique Replay Configurations across Dataset: 62
```

#### Replay Configuration Distribution Across Splits:
| Attribute | Train Set | Dev Set | Eval Set | Total in Dataset | Unseen in Train + Dev |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Unique Configurations** | **3** | **10** | **57** | **62** | **49 configs (86.0% Unseen)** |
| **Rooms / Environments ($E$)** | **2** (`E03`, `E21`) | **6** | **24** | **26** | **19 rooms (73.1% Unseen)** |
| **Playback Devices ($P$)** | **3** (`P01`, `P02`, `P03`) | **6** | **23** | **26** | **17 devices (65.4% Unseen)** |
| **Recording Devices ($R$)** | **1** (`R01` only!) | **7** | **24** | **25** | **18 devices (72.0% Unseen)** |

---

## 4. Critical Findings & Experimental Pitfalls

> [!WARNING]
> ### 1. The Single-Microphone Training Shortcut (`R01` Bias)
> * **100% of spoofed training audio** was recorded using a single device: `R01` (Zoom H6 handy recorder).
> * Genuine speech was recorded on standard consumer smartphone microphones during the original RedDots project.
> * **The Hazard**: A standard deep learning model (e.g., CNN or ResNet) can easily achieve near-zero training loss simply by learning the specific frequency response, pre-amp noise floor, or anti-aliasing filter slope of the Zoom H6 recorder, rather than true physical replay characteristics.

> [!NOTE]
> ### 2. Extreme Acoustic Environment Imbalance in Training
> * In the training set, **77.5% of spoof data (1,168 / 1,507)** comes from a single room (`E21` = Office 09).
> * Only 2 rooms exist in the training set (`E03` and `E21`), whereas the evaluation set spans 24 rooms.

> [!CAUTION]
> ### 3. The Unseen Configuration Generalization Gap
> * **86% of evaluation configurations (49 out of 57)** are completely unseen during training and development.
> * This explains why literature consistently reports low EER on Dev (~5–8%) but severe performance degradation on Eval (~15–30% EER).

```
   [Training Spoof Data]                  [Evaluation Spoof Data]
┌───────────────────────────┐          ┌───────────────────────────┐
│ 1 Recording Device (R01)  │          │ 24 Recording Devices      │
│ 2 Rooms (E03, E21)        │   ===>   │ 24 Rooms                  │
│ 3 Configurations          │          │ 57 Configurations         │
│ (77.5% in a single room)  │          │ (86% completely UNSEEN)   │
└───────────────────────────┘          └───────────────────────────┘
```

---

## 5. Mathematical & Physical Signal Model of Replay Attacks

Understanding what happens physically when speech is replayed:

```
[Original Clean Speech: s(t)] 
         ↓ 
   (Recording Channel 1: h_m1(t) + n1(t))
         ↓ 
[Genuine Utterance: x_gen(t) = s(t) * h_m1(t) + n1(t)]
         ↓ 
   (Attacker D/A Conversion + Loudspeaker: h_spk(t))
         ↓ 
   (Acoustic Room Channel: h_room(t) — Reverberation / Multipath)
         ↓ 
   (Recording Channel 2: h_m2(t) + A/D Conversion + n2(t))
         ↓ 
[Replayed Spoof Utterance: x_replay(t)]
```

### Complete Replay Signal Formulation:
$$x_{\text{replay}}(t) = \Big( \big( s(t) * h_{m1}(t) + n_1(t) \big) * h_{\text{spk}}(t) * h_{\text{room}}(t) \Big) * h_{m2}(t) + n_2(t)$$

In the frequency domain ($X(f) = \mathcal{F}\{x(t)\}$):
$$X_{\text{replay}}(f) = S(f) \cdot H_{m1}(f) \cdot H_{\text{spk}}(f) \cdot H_{\text{room}}(f) \cdot H_{m2}(f) + N_{\text{composite}}(f)$$

### Acoustic Signatures Introduced:
1. **Double-Transducer Coloration ($H_{\text{spk}} \cdot H_{m2}$)**:
   * Non-linear harmonic distortion introduced by consumer loudspeaker diaphragms.
   * Sharp high-frequency attenuation and bandwidth cutoffs ($\ge 4\text{–}6\text{ kHz}$).
2. **Room Transfer Function & Reverberation ($H_{\text{room}}$)**:
   * Early reflections and late reverberation tail fill in phonetic silence gaps.
   * Comb filtering effects in spectral envelopes.
3. **Elevated Noise Floor ($N_{\text{composite}}$)**:
   * The noise in replayed speech is a composite of the original environment noise and the replay room noise:
     $$N_{\text{composite}}(f) = N_1(f) \cdot H_{\text{spk}}(f) \cdot H_{\text{room}}(f) \cdot H_{m2}(f) + N_2(f)$$

---

## 6. 7th Semester BTP Roadmap & Action Plan

```
┌─────────────────────────────────────────────────────────────────────────┐
│                     7th Semester BTP Milestone Plan                     │
└─────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
 ┌───────────────────────────────────────────────────────────────────────┐
 │ Phase 1: Baseline Establishment on ASVspoof 2017 V2                   │
 │ • CQCC-GMM (Standard baseline)                                        │
 │ • Light-CNN (LCNN) / ResNet on Linear/Mel Spectrograms                │
 │ • WavLM self-supervised frontend evaluation                           │
 └───────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
 ┌───────────────────────────────────────────────────────────────────────┐
 │ Phase 2: Acoustic Explainability & Frequency Attribution              │
 │ • Grad-CAM / LayerCAM on 2D Spectrograms                              │
 │ • Sub-band Frequency Occlusion (Low: 0-2kHz, Mid: 2-4kHz, High: 4-8k) │
 │ • Measure Equal Error Rate (EER) shift under frequency masking        │
 └───────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
 ┌───────────────────────────────────────────────────────────────────────┐
 │ Phase 3: Shortcut vs. Replay Verification                             │
 │ • Cross-device evaluation (testing R01-trained models on R02–R25)     │
 │ • Verify if high-frequency Grad-CAM attention reflects true replay    │
 │   or Zoom H6 anti-aliasing artifacts                                  │
 └───────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
 ┌───────────────────────────────────────────────────────────────────────┐
 │ Phase 4: Progression to ASVspoof 2019 PA                              │
 │ • Controlled evaluation across reverberation times (T60) and distances│
 │ • Establish final 7th semester benchmark for 8th sem custom data      │
 └───────────────────────────────────────────────────────────────────────┘
```

---

## 7. Slide-by-Slide Presentation Structure (For Monday's Meeting)

* **Slide 1: ASVspoof Challenge Landscape**
  * Comparison matrix clarifying Logical Access (LA) vs. Physical Access (PA / Replay).
  * Why ASVspoof 2017 V2 is the dedicated starting point for replay research.
* **Slide 2: ASVspoof 2017 V2 Architecture & Zero-Leakage Audit**
  * 18,030 total trials across 42 speakers; strict speaker disjointness.
  * Audio format: 16 kHz, 16-bit mono PCM.
* **Slide 3: The Generalization Problem: Replay Configurations**
  * The $(E_i, P_j, R_k)$ triplet formulation.
  * Train (3 configs) vs Dev (10 configs) vs Eval (57 configs, 86% unseen).
* **Slide 4: Scientific Hazard: The Single-Microphone (`R01`) Bias**
  * 100% of training spoof data captured with Zoom H6 (`R01`).
  * The danger of models learning recording hardware signatures instead of replay acoustics.
* **Slide 5: Physical Replay Modeling & Explainability Strategy**
  * Mathematical formulation of double convolution and high-frequency roll-off.
  * How Grad-CAM and frequency occlusion will be used to test the "upper spectrum" hypothesis.
* **Slide 6: Semester Timeline & Deliverables**
  * Phase 1 (Baselines) $\rightarrow$ Phase 2 (Explainability) $\rightarrow$ Phase 3 (Shortcut Verification) $\rightarrow$ Phase 4 (2019 PA).
