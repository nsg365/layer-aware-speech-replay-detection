# Literature Survey

## 2.1 Automatic Speaker Verification and Spoofing Attacks

### 2.1.1 Automatic Speaker Verification

Automatic Speaker Verification (ASV) systems authenticate a claimed identity by comparing the voice characteristics of a test utterance against a stored voiceprint. Modern ASV systems have achieved remarkable accuracy in controlled conditions, with systems based on deep speaker embeddings (x-vectors, ECAPA-TDNN) achieving equal error rates below 1% on standard benchmarks [1]. However, the deployment of ASV in security-critical applications — banking, access control, forensic investigation — has exposed a fundamental vulnerability: **spoofing attacks**.

### 2.1.2 Taxonomy of Spoofing Attacks

Spoofing attacks against ASV systems are broadly categorised into four types:

| Attack Type | Description | Threat Level | Access Required |
|-------------|-------------|--------------|-----------------|
| **Impersonation** | A human mimics the target speaker's voice | Low (ASV systems are robust to this) | None |
| **Text-to-Speech (TTS)** | Synthetic speech generated to match the target speaker | High | Target speaker samples |
| **Voice Conversion (VC)** | Transforming one speaker's voice to sound like another | High | Target speaker samples |
| **Replay** | Playing back a pre-recorded genuine utterance through a loudspeaker | **Very High** | Only a recording of the target speaker |

Among these, **replay attacks are the most practical and dangerous threat** for several reasons:

1. **No technical expertise required**: An attacker only needs a smartphone to record and replay speech.
2. **No access to the ASV system internals**: Unlike TTS/VC, which may benefit from knowledge of the ASV model, replay requires zero knowledge of the system.
3. **High-quality source material**: The replayed speech IS the genuine speaker's voice — it contains the correct speaker characteristics, linguistic content, and prosody.
4. **Ubiquity of recording devices**: Every smartphone, smart speaker, and laptop has a microphone capable of capturing high-quality speech.

This makes replay detection — also called **physical access (PA) countermeasure** design — a critical research problem.

### 2.1.3 The Anti-Spoofing Pipeline

A standard anti-spoofing system (also called a **countermeasure** or **CM**) operates as a binary classifier:

```
Input audio → Feature Extraction → Classification Model → Score → Decision
                                                            ↓
                                                    Genuine / Spoofed
```

The CM can operate either as a standalone module (cascaded before the ASV system) or jointly with the ASV system (integrated approach). The research community has explored both paradigms, with recent work on Spoofing-Aware Speaker Verification (SASV) focusing on the integrated approach [2].

---

## 2.2 The Physics of Replay Attacks

### 2.2.1 Signal Chain Model

Understanding what a replay attack does to the audio signal at a physical level is essential for designing effective countermeasures. The signal chain can be modelled as a cascade of linear time-invariant (LTI) systems.

**Genuine utterance** captured by the ASV microphone:

$$y_g(t) = s(t) * h_{vt}(t) * h_{room}(t) * h_{mic}(t) + n(t)$$

where $s(t)$ is the glottal excitation, $h_{vt}(t)$ is the vocal tract impulse response encoding formant structure, $h_{room}(t)$ is the room impulse response (RIR), $h_{mic}(t)$ is the ASV microphone response, and $n(t)$ is ambient noise. The operator $*$ denotes convolution.

**Replayed utterance**:

$$y_r(t) = s(t) * h_{vt}(t) * h_{room_1}(t) * h_{mic_1}(t) * h_{spk}(t) * h_{room_2}(t) * h_{mic_2}(t) + n'(t)$$

where $h_{room_1}(t)$ and $h_{mic_1}(t)$ are the room and microphone of the original recording environment, $h_{spk}(t)$ is the playback loudspeaker's impulse response, $h_{room_2}(t)$ is the room where replay occurs, and $h_{mic_2}(t)$ is the ASV microphone's response.

The critical observation is that a replayed signal passes through **additional LTI systems** compared to a genuine signal. In the frequency domain:

$$Y_r(f) = S(f) \cdot H_{vt}(f) \cdot \underbrace{H_{room_1}(f) \cdot H_{mic_1}(f) \cdot H_{spk}(f) \cdot H_{room_2}(f) \cdot H_{mic_2}(f)}_{C(f): \text{ composite replay channel}}$$

### 2.2.2 Replay Artifacts

The composite replay channel $C(f)$ introduces several detectable artifacts:

1. **Spectral colouration**: Loudspeakers have non-flat frequency responses, typically with poor bass reproduction (below 100-200 Hz) and high-frequency roll-off (above 15-18 kHz), depending on quality [3].

2. **Reverberation**: The signal undergoes convolution with two room impulse responses (the recording room and the playback room), increasing the effective reverberation time $T_{60}$.

3. **Non-linear distortions**: Loudspeakers, especially at high volume, introduce harmonic distortion and intermodulation products that are not present in genuine speech.

4. **Bandwidth limitation**: Consumer-grade loudspeakers and microphones have limited bandwidth, typically 100 Hz – 16 kHz, which truncates the spectrum of the original signal.

5. **Dynamic range compression**: Recording and playback devices may apply automatic gain control (AGC), compressing the dynamic range of the signal.

6. **Quantisation and coding artifacts**: If the recorded signal is stored in a lossy format (MP3, AAC), additional spectral artifacts are introduced.

These artifacts, while sometimes subtle, provide the physical basis for replay detection.

---

## 2.3 Feature Extraction for Replay Detection

The choice of front-end features is arguably the most important design decision in a replay detection system. Features must capture the artifacts introduced by the replay channel while being robust to speaker variability and linguistic content.

### 2.3.1 Spectral Magnitude Features

**Mel-Frequency Cepstral Coefficients (MFCC)** are the most widely used features in speech processing. The extraction pipeline consists of: (1) short-time Fourier transform (STFT), (2) application of a Mel-scale filter bank, (3) logarithmic compression, and (4) discrete cosine transform (DCT) to obtain cepstral coefficients. MFCCs capture the spectral envelope of speech, which encodes vocal tract characteristics.

For anti-spoofing, MFCCs have been used as baseline features across all ASVspoof challenges [4, 5]. However, their Mel-scale frequency warping emphasises low frequencies (where speech information is concentrated) at the expense of high frequencies — precisely the region where many replay artifacts reside.

**Linear Frequency Cepstral Coefficients (LFCC)** address this limitation by using a linearly-spaced filter bank instead of the Mel scale, giving equal weight to all frequency bands. Sahidullah et al. [6] demonstrated that LFCC outperforms MFCC for spoofing detection, precisely because replay artifacts are distributed across the full frequency range and are particularly prominent in high-frequency bands where MFCC has poor resolution.

**Constant-Q Cepstral Coefficients (CQCC)** were proposed by Todisco et al. [7] as features specifically designed for anti-spoofing. The Constant-Q Transform (CQT) provides geometrically-spaced frequency resolution — high resolution at low frequencies and lower resolution at high frequencies — which the authors argued captures both the fine harmonic structure of genuine speech and the broad spectral distortions of spoofing attacks. CQCC achieved the best single-system performance in the ASVspoof 2017 challenge.

**Comparison of spectral features for replay detection:**

| Feature | Frequency Scale | High-Freq Resolution | Replay Detection Performance |
|---------|----------------|---------------------|------------------------------|
| MFCC | Mel (non-linear) | Low | Baseline, moderate |
| LFCC | Linear | High | Strong for replay |
| CQCC | Constant-Q (log) | Medium | Strong, especially with GMM |

### 2.3.2 Phase-Based Features

Most conventional features use only the **magnitude spectrum**, discarding phase information. However, the phase spectrum carries complementary information about the signal, particularly regarding the temporal fine structure and the channel response.

**Group Delay (GD)** features represent the negative derivative of the phase spectrum with respect to frequency. For minimum-phase systems, the group delay provides equivalent information to the magnitude spectrum, but for mixed-phase systems (which arise naturally from room acoustics and speaker enclosures), it captures additional information.

**Modified Group Delay Cepstral Coefficients (MGDCC)** were proposed to address the instability of raw group delay at spectral zeros. Pal et al. [8] applied MGDCC to spoofing detection and demonstrated that phase-based features provide complementary information to magnitude-based features, achieving improved performance when fused.

The physical intuition is that replay devices (loudspeakers in particular) introduce **group delay anomalies** — frequency-dependent delays that are not present in genuine speech. These anomalies arise from the mechanical inertia and enclosure resonances of the loudspeaker.

### 2.3.3 Modulation Features

While spectral features capture the frequency content at each time instant, **modulation features** capture how the spectral content changes over time. The modulation spectrum is obtained by taking the Fourier transform along the temporal axis of the spectrogram, yielding a two-dimensional representation with axes of acoustic frequency (Hz) and modulation frequency (Hz).

Replay attacks modify the modulation spectrum because:
1. Room reverberation attenuates high modulation frequencies (temporal smearing)
2. Loudspeakers have finite transient response, smoothing rapid temporal changes
3. The cascaded room responses further blur temporal modulations

Tak and Patil [9] explored modulation features including the **Modulation Spectral Centroid (MSC)** and **Modulation Static Energy (MSE)** for anti-spoofing, showing that replay attacks systematically shift the modulation spectral centroid to lower modulation frequencies — consistent with the temporal smearing predicted by the physical model.

### 2.3.4 Raw Waveform Approaches

An alternative paradigm avoids hand-crafted features entirely and operates directly on the raw audio waveform. The model learns its own front-end filters through backpropagation.

**SincNet** [10] constrains the first convolutional layer to learn band-pass filters parameterised by sinc functions, providing an interpretable learned filter bank. This approach has been adopted in anti-spoofing systems to allow the model to discover frequency bands most discriminative for genuine vs. spoofed classification.

**RawNet2** [11] (discussed in Section 2.4.2) is a prominent raw-waveform architecture for anti-spoofing.

---

## 2.4 Classification Models for Replay Detection

### 2.4.1 Traditional Statistical Models

**Gaussian Mixture Models (GMM)** have been the workhorse of speaker and anti-spoofing systems since the 1990s. A GMM models the distribution of feature vectors for genuine and spoofed classes as a mixture of Gaussian components. The log-likelihood ratio between the two models serves as the detection score.

The LFCC + GMM system was the official baseline for the ASVspoof 2019 challenge [5] and remains a competitive system. Its strengths are simplicity, interpretability, and low computational cost. Its weakness is limited modelling capacity for complex, non-linear decision boundaries.

**Support Vector Machines (SVM)** have also been applied, particularly with high-dimensional feature sets or i-vector representations. SVMs offer theoretical guarantees on generalisation and work well with moderate-sized datasets.

**i-vectors** [12], originally developed for speaker verification, represent an entire utterance as a fixed-dimensional vector in a total variability space. For anti-spoofing, i-vectors capture session-level (including channel) variability, making them relevant for replay detection where the channel is the discriminative signal.

### 2.4.2 Deep Neural Network Models

The shift to deep learning in anti-spoofing accelerated after ASVspoof 2017, with neural architectures progressively dominating the leaderboards.

**Light CNN (LCNN)** was proposed by Lavrentyeva et al. [13] and has become one of the most widely used architectures for anti-spoofing. LCNN uses Max-Feature-Map (MFM) activation instead of ReLU, which performs an element-wise max between two feature maps, effectively halving the number of feature maps at each layer. This makes the network lightweight while providing a form of competitive learning that enhances discriminability. LCNN with LFCC features is the de facto strong baseline in the field.

**ResNet** variants (ResNet-18, ResNet-34) have been applied to spectrogram-based anti-spoofing, treating the task as an image classification problem on 2D spectral representations. He et al. [14] introduced residual connections that enable training of very deep networks. For anti-spoofing, ResNets achieve strong performance but at significantly higher computational cost than LCNN.

**RawNet2** was proposed by Tak et al. [11] specifically for anti-spoofing. It operates on raw waveforms with sinc-function-based convolutional filters in the first layer, followed by residual blocks with gated recurrent units (GRU). RawNet2 learns front-end features directly from data, potentially capturing artifacts that hand-crafted features miss. It was adopted as a baseline system in ASVspoof 2021.

**AASIST (Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention)** by Jung et al. [15] represents the current state-of-the-art architecture. AASIST uses a RawNet2-inspired encoder followed by a graph attention network that models both spectral and temporal dependencies simultaneously. The graph structure allows the model to capture long-range interactions between different frequency bands and time frames, which is particularly useful for detecting the non-local spectral distortions introduced by replay attacks.

**ECAPA-TDNN (Emphasised Channel Attention, Propagation and Aggregation in TDNN)** was originally proposed by Desplanques et al. [16] for speaker verification and subsequently adapted for anti-spoofing. It uses multi-scale feature aggregation with squeeze-and-excitation (SE) blocks for channel attention. Its strength lies in capturing both local and global temporal patterns.

### 2.4.3 Self-Supervised Learning Approaches

A major recent trend is the use of self-supervised pre-trained speech models as feature extractors for anti-spoofing.

**wav2vec 2.0** [17] learns speech representations by solving a contrastive task over masked portions of the audio, analogous to BERT for text. The pre-trained representations capture rich acoustic and linguistic information from large unlabelled datasets.

**HuBERT** [18] and **WavLM** [19] extend this paradigm with improved training objectives. WavLM, in particular, incorporates denoised pre-training that makes the representations robust to noise and channel variability.

Several studies [20, 21] have demonstrated that fine-tuning these pre-trained models for anti-spoofing achieves state-of-the-art results, significantly outperforming systems trained from scratch. The representations from intermediate layers of these models appear to capture channel and environment characteristics that are highly discriminative for replay detection.

However, these systems are **large** (300M+ parameters), require significant compute for fine-tuning, and function as black boxes — they achieve low EER but provide no insight into *what* physical property they are exploiting for detection.

---

## 2.5 Datasets and Evaluation Protocols

### 2.5.1 The ASVspoof Challenge Series

The ASVspoof challenge series has been the primary driver of anti-spoofing research since 2015, providing standardised datasets, evaluation protocols, and benchmarks.

**ASVspoof 2015** [4] (Wu et al.) was the first edition, focusing exclusively on logical access (LA) attacks — text-to-speech and voice conversion. It established the challenge format and evaluation methodology using EER.

**ASVspoof 2017** [22] (Kinnunen et al.) introduced the **physical access (PA)** scenario for the first time, specifically targeting replay attacks. The dataset contained genuine and replayed utterances recorded in various acoustic conditions. A key finding was that replay attacks posed a much greater threat to ASV systems than previously assumed, with baseline systems achieving EERs above 10%.

**ASVspoof 2019** [5] (Todisco et al., later Wang et al.) significantly expanded both the LA and PA tracks. The PA subset contains:

| Partition | Genuine | Spoofed | Speakers | Replay Configs |
|-----------|---------|---------|----------|----------------|
| Train | 5,400 | 48,600 | 20 | 27 |
| Dev | 5,400 | 24,300 | 20 | 27 |
| Eval | 18,090 | 116,640 | 48 | 27 |

The 27 replay configurations are combinations of 3 room sizes × 3 room reverberation levels × 3 attacker-to-speaker distances, using various recording and playback devices. The evaluation introduced the **tandem Detection Cost Function (t-DCF)** as the primary metric alongside EER.

**ASVspoof 2021** [23] (Yamagishi et al.) added **telephony and codec transmission** to both LA and PA attacks. For PA, the replayed audio was further passed through real telephone channels (VoIP, PSTN) with various codecs (G.711, G.722, AMR, Opus), simulating a more realistic deployment scenario. This dramatically increased difficulty — most systems trained on ASVspoof 2019 saw their EER degrade significantly, exposing poor generalisation.

**ASVspoof 5** [24] (Wang et al., 2024), the latest edition held as an Interspeech 2024 satellite event, departed from the traditional LA/PA separation. It introduced two tracks: Track 1 for robust speech deepfake detection and Track 2 for spoofing-robust ASV (SASV). The dataset uses crowdsourced data from approximately 2,000 speakers with adversarial attacks. The primary metric for the SASV track is **min a-DCF** (architecture-agnostic Detection Cost Function).

### 2.5.2 Other Datasets

**Replay-Attack Database** (Chingovska et al. [25]) is an early replay attack corpus from Idiap Research Institute. While primarily known for face anti-spoofing, a voice replay subset exists. It is smaller and less diverse than ASVspoof but historically important.

**ReMASC** (Gong et al. [26]) provides a realistic replay attack corpus specifically for voice assistants. It captures replay attacks in diverse real-world environments (office, bedroom, outdoors) with various consumer-grade speakers and recording devices, making it highly relevant for practical deployment scenarios.

**AVspoof** (Ergunay et al.) provides both voice conversion, speech synthesis, and replay attacks, but is less widely used than ASVspoof.

### 2.5.3 Evaluation Metrics

**Equal Error Rate (EER)** is the operating point where the false acceptance rate (FAR) equals the false rejection rate (FRR). Lower EER indicates better discrimination. While intuitive, EER does not account for the downstream impact on the ASV system.

$$\text{EER}: \quad P(\text{accept} | \text{spoof}) = P(\text{reject} | \text{genuine})$$

**Tandem Detection Cost Function (t-DCF)** [27] (Kinnunen et al., 2018) addresses this by evaluating the anti-spoofing CM in tandem with a fixed ASV system. The t-DCF considers four types of errors:

1. **Miss by CM**: Genuine speech rejected by the countermeasure
2. **False alarm by CM**: Spoofed speech accepted by the countermeasure
3. **Miss by ASV**: Genuine speech rejected by the ASV after passing the CM
4. **False alarm by ASV**: Non-target speech accepted by the ASV after passing the CM

The cost function is:

$$t\text{-DCF} = C_{miss} \cdot P_{miss}^{cm} \cdot \pi_{tar} + C_{fa} \cdot P_{fa}^{cm} \cdot \pi_{spoof} + C_{miss}^{asv} \cdot P_{miss}^{asv} \cdot \pi_{tar} + C_{fa}^{asv} \cdot P_{fa}^{asv} \cdot \pi_{non}$$

where $\pi_{tar}$, $\pi_{spoof}$, $\pi_{non}$ are prior probabilities and $C$ values are cost factors. The **minimum t-DCF** (min t-DCF) is the cost at the optimal CM threshold.

The significance of t-DCF is that it evaluates the **end-to-end security** of the combined CM + ASV system, not just the CM in isolation.

**Detection Error Trade-off (DET) curves** plot FRR against FAR on a normal deviate scale, providing a comprehensive view of system performance across all operating points. Unlike ROC curves, DET curves spread out the region of interest, making it easier to compare systems.

---

## 2.6 Research Gaps and Motivation for the Proposed Work

### 2.6.1 The Interpretability Gap

The dominant paradigm in current anti-spoofing research is to train ever-larger neural networks on spectral representations and report improved EER. While effective in controlled conditions, this approach suffers from a fundamental limitation: **it provides no insight into what the model is detecting**.

When an AASIST or RawNet2 system rejects an utterance as spoofed, it cannot explain whether it detected:
- Loudspeaker frequency response distortions
- Additional room reverberation
- Non-linear speaker distortions
- Or merely statistical patterns specific to the training dataset

This lack of interpretability has practical consequences: these systems fail to generalise across datasets (as demonstrated by the dramatic performance degradation from ASVspoof 2019 to 2021) and provide no actionable information for forensic analysis.

### 2.6.2 The Channel Estimation Gap

The physics of replay attacks (Section 2.2) clearly shows that the fundamental difference between genuine and replayed speech is the presence of an **additional acoustic channel** — the cascade of recording device, loudspeaker, and replay room. This channel is a physical, measurable entity with predictable mathematical properties.

Yet, surprisingly, the anti-spoofing literature has not systematically exploited **blind channel estimation** as a detection mechanism. While room impulse response (RIR) simulation has been used for data augmentation [28], it has not been used as a **detection signal** itself. The idea of explicitly estimating the replay channel and making a detection decision based on the estimated channel properties remains largely unexplored.

Classical signal processing provides well-established tools for blind channel estimation, particularly **homomorphic deconvolution** via cepstral analysis [29]. The cepstral domain naturally separates source (vocal) and channel (room, device) components due to their concentration in different quefrency ranges. While cepstral features (MFCC, LFCC, CQCC) are extensively used, they are treated as generic classification features — the channel estimation interpretation is not exploited.

### 2.6.3 The Subband Analysis Gap

Replay artifacts are **non-uniformly distributed across frequency**. Loudspeaker distortions are most prominent at low frequencies (box resonances) and high frequencies (roll-off). Room reverberation colouration varies with frequency due to room modes. Microphone self-noise is typically concentrated in specific bands.

Despite this, most feature extraction methods treat the spectrum uniformly. LFCC uses a linear filter bank with equal bandwidth across all frequency bands. MFCC uses a Mel filter bank that emphasises low frequencies. Neither is optimised for the frequency-dependent nature of replay artifacts.

A principled subband decomposition, where the channel is estimated independently in each subband and the detection decision is made based on **subband-specific channel characteristics**, has not been systematically investigated.

### 2.6.4 The Spectral Divergence Gap

Information-theoretic measures such as the **Itakura-Saito (IS) divergence** are the natural distance measures for spectral envelopes. The IS divergence has deep connections to:
- **Information geometry** (it is a Bregman divergence on the spectral manifold)
- **AR modelling** (it is related to the KL divergence between AR-modelled signals)
- **Speech coding** (it was originally developed for speech quality assessment)

Despite these connections, IS divergence has not been applied as a **detection criterion** in anti-spoofing. Current systems use cross-entropy loss or angular margin losses for training, which do not have the same physical interpretation.

While KL divergence has recently been used as a loss function in neural anti-spoofing systems for embedding separation, its application as a **direct channel comparison metric** between test and reference spectra remains unexplored.

### 2.6.5 Summary of Gaps

| Gap | Status in Literature | Our Approach |
|-----|---------------------|--------------|
| Interpretable detection | Not addressed | Channel estimation provides physical explanation |
| Blind channel estimation | Not used for detection | Homomorphic deconvolution to estimate replay channel |
| Subband-specific analysis | Ad-hoc | Principled subband decomposition based on replay physics |
| Spectral divergence detection | Not applied | Itakura-Saito divergence as detection criterion |
| Mathematical framework | Missing | Neyman-Pearson hypothesis test on channel estimates |

These gaps collectively motivate the proposed work: a **physically grounded, mathematically principled replay detection system** based on blind subband channel estimation and spectral divergence analysis.

---

## References

[1] D. Snyder, D. Garcia-Romero, G. Sell, D. Povey, and S. Khudanpur, "X-vectors: Robust DNN embeddings for speaker recognition," in *Proc. IEEE ICASSP*, 2018, pp. 5329–5333.

[2] J.-w. Jung, H.-S. Heo, H. Tak, H.-j. Shim, J. S. Chung, B.-J. Lee, H.-J. Yu, and N. Evans, "SASV 2022: The First Spoofing-Aware Speaker Verification Challenge," in *Proc. Interspeech*, 2022.

[3] T. Patel and P. Patil, "Replay spoof detection using electro-acoustic characteristics of speech recording and playback devices," *Computer Speech & Language*, vol. 68, 2021.

[4] Z. Wu, T. Kinnunen, N. Evans, J. Yamagishi, C. Hanilçi, M. Sahidullah, and A. Sizov, "ASVspoof 2015: The First Automatic Speaker Verification Spoofing and Countermeasures Challenge," in *Proc. Interspeech*, 2015, pp. 2037–2041.

[5] X. Wang, J. Yamagishi, M. Todisco, H. Delgado, A. Nautsch, N. Evans, M. Sahidullah, V. Vestman, T. Kinnunen, K.-A. Lee, L. Juvela, and P. Alku, "ASVspoof 2019: A Large-Scale Public Database of Synthesized, Converted and Replayed Speech," *Computer Speech & Language*, vol. 64, 2020.

[6] M. Sahidullah, T. Kinnunen, and C. Hanilçi, "A comparison of features for synthetic speech detection," in *Proc. Interspeech*, 2015, pp. 2087–2091.

[7] M. Todisco, H. Delgado, and N. Evans, "Constant Q Cepstral Coefficients: A Spoofing Countermeasure for Automatic Speaker Verification," *Computer Speech & Language*, vol. 45, pp. 516–535, 2017.

[8] M. Pal, G. Saha, and A. K. Vuppala, "Modified group delay based features for replay spoof detection," in *Proc. National Conference on Communications (NCC)*, 2018.

[9] H. Tak and J. Patil, "Spoofing attack detection using the non-linear fusion of sub-band classifiers," in *Proc. Interspeech*, 2020.

[10] M. Ravanelli and Y. Bengio, "Speaker recognition from raw waveform with SincNet," in *Proc. IEEE SLT Workshop*, 2018, pp. 1021–1028.

[11] H. Tak, J. Patino, M. Todisco, A. Nautsch, N. Evans, and A. Larcher, "End-to-end anti-spoofing with RawNet2," in *Proc. IEEE ICASSP*, 2021, pp. 6369–6373.

[12] N. Dehak, P. J. Kenny, R. Dehak, P. Dumouchel, and P. Ouellet, "Front-end factor analysis for speaker verification," *IEEE Transactions on Audio, Speech, and Language Processing*, vol. 19, no. 4, pp. 788–798, 2011.

[13] G. Lavrentyeva, S. Novoselov, E. Malykh, A. Kozlov, O. Kudashev, and V. Shchemelinin, "Audio Replay Attack Detection with Deep Learning Frameworks," in *Proc. Interspeech*, 2017, pp. 82–86.

[14] K. He, X. Zhang, S. Ren, and J. Sun, "Deep Residual Learning for Image Recognition," in *Proc. IEEE CVPR*, 2016, pp. 770–778.

[15] J.-w. Jung, H.-S. Heo, H. Tak, H.-j. Shim, J. S. Chung, B.-J. Lee, H.-J. Yu, and N. Evans, "AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks," in *Proc. IEEE ICASSP*, 2022, pp. 6367–6371.

[16] B. Desplanques, J. Thienpondt, and K. Demuynck, "ECAPA-TDNN: Emphasized Channel Attention, Propagation and Aggregation in TDNN Based Speaker Verification," in *Proc. Interspeech*, 2020, pp. 3830–3834.

[17] A. Baevski, Y. Zhou, A. Mohamed, and M. Auli, "wav2vec 2.0: A framework for self-supervised learning of speech representations," in *Proc. NeurIPS*, 2020, pp. 12449–12460.

[18] W.-N. Hsu, B. Bolte, Y.-H. H. Tsai, K. Lakhotia, R. Salakhutdinov, and A. Mohamed, "HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units," *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, vol. 29, pp. 3451–3460, 2021.

[19] S. Chen, C. Wang, Z. Chen, Y. Wu, S. Liu, Z. Chen, J. Li, N. Kanda, T. Yoshioka, X. Xiao, J. Wu, L. Zhou, S. Ren, Y. Qian, Y. Qian, J. Wu, M. Zeng, X. Yu, and F. Wei, "WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing," *IEEE Journal of Selected Topics in Signal Processing*, vol. 16, no. 6, pp. 1505–1518, 2022.

[20] H. Tak, M. Todisco, X. Wang, J.-w. Jung, J. Yamagishi, and N. Evans, "Automatic speaker verification spoofing and deepfake detection using wav2vec 2.0 and data augmentation," in *Proc. The Speaker and Language Recognition Workshop (Odyssey)*, 2022, pp. 112–119.

[21] X. Wang and J. Yamagishi, "Investigating self-supervised front ends for speech spoofing countermeasures," in *Proc. The Speaker and Language Recognition Workshop (Odyssey)*, 2022, pp. 100–106.

[22] T. Kinnunen, M. Sahidullah, H. Delgado, M. Todisco, N. Evans, J. Yamagishi, and K.-A. Lee, "The ASVspoof 2017 Challenge: Assessing the Limits of Replay Spoofing Attack Detection," in *Proc. Interspeech*, 2017, pp. 2–6.

[23] J. Yamagishi, X. Wang, M. Todisco, M. Sahidullah, J. Patino, A. Nautsch, X. Liu, K.-A. Lee, T. Kinnunen, N. Evans, and H. Delgado, "ASVspoof 2021: Accelerating Progress in Spoofed and Deepfake Speech Detection," in *Proc. ASVspoof 2021 Workshop*, 2021.

[24] X. Wang, H. Tak, and J. Yamagishi, "ASVspoof 5: Crowdsourced Speech Data, Deepfakes, and Adversarial Attacks at Scale," in *Proc. Interspeech*, 2024.

[25] I. Chingovska, A. Anjos, and S. Marcel, "On the effectiveness of local binary patterns in face anti-spoofing," in *Proc. International Conference of Biometrics Special Interest Group (BIOSIG)*, 2012, pp. 1–7.

[26] Y. Gong, J. Yang, J. Huber, M. MacKnight, and C. Poellabauer, "ReMASC: Realistic Replay Attack Corpus for Voice Controlled Systems," in *Proc. Interspeech*, 2019, pp. 2355–2359.

[27] T. Kinnunen, K.-A. Lee, H. Delgado, N. Evans, M. Todisco, M. Sahidullah, J. Yamagishi, and D. A. Reynolds, "t-DCF: A Detection Cost Function for the Tandem Assessment of Spoofing Countermeasures and Automatic Speaker Verification," in *Proc. The Speaker and Language Recognition Workshop (Odyssey)*, 2018, pp. 312–319.

[28] M. Todisco, X. Wang, V. Vestman, M. Sahidullah, H. Delgado, A. Nautsch, J. Yamagishi, N. Evans, T. Kinnunen, and K.-A. Lee, "ASVspoof 2019: Future Horizons in Spoofed and Fake Audio Detection," in *Proc. Interspeech*, 2019, pp. 1008–1012.

[29] A. V. Oppenheim and R. W. Schafer, *Discrete-Time Signal Processing*, 3rd ed. Pearson, 2009.
