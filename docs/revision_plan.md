# Master Plan: Replay-Attack Paper Revision for ICPRAM (Regular Paper)

This is the revision plan for my research codebase and LaTeX paper on cross-corpus replay attack detection
("Replay Attack Detection across Corpora: Playback Device Diversity Matters More than Model Design").
Current main model: frozen WavLM-Base+ (layers 0-4, learnable softmax weights) -> SpeechBrain ECAPA-TDNN
-> linear classifier, trained on 2019 PA / 2017 V2 train / ReMASC Core, tested on 2019 PA Dev,
2017 V2 Eval, ReMASC Eval, plus an ASV+CM cascade (pretrained SpeechBrain ECAPA ASV).

Goal: turn this into a strong ICPRAM regular (full, 12-page SCITEPRESS) paper by
(1) fixing every known mistake, (2) closing the experimental gaps a reviewer will attack, and
(3) adding one genuinely novel, causal methodological contribution (Phase 3: Random Loudspeaker Simulation).

## Ground rules (read first, follow always)

1. NEVER invent, round favourably, or "estimate" a result. Every number in the paper must come from a
   logged run. If a run fails, report the failure.
2. Log every run to `results/runs.jsonl`: git hash, config, seed, train corpus, test corpus, epoch selected,
   EER, min t-DCF where applicable, bootstrap 95% CI. Generate all LaTeX tables from this file with a
   script (`scripts/make_tables.py`); never hand-type numbers into the paper.
3. No target-corpus data for training, model selection, normalisation or calibration unless the
   experiment is explicitly labelled as using target data.
4. Ask me before downloading any dataset that needs a license or registration (ASVspoof 2021 PA,
   ASVspoof 2019 real-PA subset, BTAS/AVspoof). Tell me exactly what to download and where to put it.
5. Before starting each phase, print a short plan and the estimated GPU hours. Stop at each
   DECISION GATE and summarise results for me before continuing.
6. Default seeds: 3 for exploratory cells, 5 for any number that appears in the abstract or a headline claim.
7. Cache frozen WavLM layer 0-4 features to disk for runs WITHOUT waveform augmentation (big speedup).
   Runs with waveform augmentation must extract features online.

---

## PHASE 0: Fix mistakes and run zero-training analyses (do this first)

### 0.1 Claim-vs-table contradictions to fix in the LaTeX
- Abstract/conclusion say detectors trained on less diverse data "make the system worse than no detector".
  FALSE for 2017-V2 CM on 2017 V2 Eval (SASV-EER 18.15 vs ASV-alone 19.20). Rewrite to match Table 10 exactly.
- The ReMASC CM makes SASV-EER WORSE on ReMASC Eval (17.31 vs 15.16). The abstract must not present the
  ReMASC CM as uniformly beneficial; state the trade-off (fewer replays, more rejected genuine users).
- Abstract says trimming silence leaves cross-corpus error unchanged. True for 2017 V2 only; ReMASC Eval
  went 33.14 -> 37.39. Scope the claim.
- Section 5.2 says ReMASC Core is "twelve times larger" than 2017 V2 train. Core = 23,506 clips (7.8x),
  training portion = 18,708 (6.2x). Fix.
- Section 4.1 says "linear probes on single WavLM layers" but reports averages over layers 0-4 / 5-12.
  Either run per-layer probes (cheap; cached features) and report them, or rephrase.
- "Domain-adversarial training does not help" -> narrow to "adversarial training on simulated
  environment labels" unless Phase 1.4 is run.
- Contribution bullet 1 (shortcuts) must be repositioned relative to the ASVspoof 2021 non-speech
  analysis (Liu et al. 2023 already removed non-speech with VAD on PA hidden subsets). Our contribution =
  quantifying the trailing-silence asymmetry in the 2019 PA TRAINING data and showing it buys in-domain
  accuracy with zero cross-corpus benefit.

### 0.2 ReMASC Eval composition check (possible confound)
ReMASC Eval has 14,162 replays but the SASV protocol has only 5,306 spoof trials after excluding the
replay-only (TTS) speaker. That suggests about 8,856 Eval replays (~62%) are replayed TTS speech.
- Verify from metadata exactly how many ReMASC Eval clips belong to the TTS-source speaker.
- Report ReMASC Eval CM EER for all existing models WITH and WITHOUT that speaker (new column/table).
- Check whether this explains the gap between held-out Core speakers (5.09%) and Eval (14.47%).
- State the composition in Table 1.

### 0.3 SASV protocol transparency
- Speaker counts in 6.1 don't reconcile with trial counts (2017 V2: 1,298 genuine, 1,058 targets implies 24
  enrolled speakers x 10, but text says 17 Eval speakers; non-target counts aren't integer multiples).
  Recompute from code, fix the text, and save trial lists to `protocols/` for release.
- Define precisely how SASV-EER is computed when the CM threshold is fixed (presumably sweep the ASV
  threshold over cascade scores with CM-rejected trials set to min ASV score). Put this in the paper.
- Note in the paper that the ASV threshold (fixed on ReMASC Core) is itself cross-domain for 2017 V2.

### 0.4 Device ablation: count vs identity (no new training; reuse existing 42 runs)
- Produce a table with EVERY subset of the playback-device sweep (k=1..4), with 2017 Eval and ReMASC Eval EER.
- Key cell: the pair that excludes both Sony speakers (ATH-AD700X + iPod Touch). If it is near 18%, device
  COUNT is supported; if it stays near 35-40%, the effect is device TYPE. Report honestly either way.
- Fit a simple regression: EER ~ k + indicator(each device present). Report coefficients.
- If budget allows later: rerun k=1 and k=4 cells with 3 seeds.

### 0.5 Per-attack-configuration breakdown on 2017 V2 Eval
- Use ASVspoof 2017 V2 metadata (replay configuration: environment, playback device, recording device codes).
- For each model (2019 PA, 2017 train, ReMASC), compute EER per playback-device code and per environment.
- Question: does the ReMASC model fail mainly on specific playback devices (e.g. high-quality speakers)?
  This directly tests the "loudspeaker is the transferable cue" explanation in Section 7.

### 0.6 Statistics
- Bootstrap 95% CIs (1,000 resamples, stratified by class) on every reported EER.
- Paired bootstrap test for headline comparisons (ReMASC vs 2017 train vs 2019 PA on 2017 Eval).
- Compute min t-DCF (ASVspoof 2019 definition) for CMs where ASV scores exist.
- Rephrase "does not reliably help" conclusions as absence-of-evidence statements with CIs.

### 0.7 New test sets with EXISTING checkpoints (inference only, highest value per hour)
Ask me to download, then evaluate all existing trained models on:
- ASVspoof 2021 PA Eval (real physical-space replays; use the official keys/metadata to select the
  real-recorded part, and also report the full set).
- ASVspoof 2019 real-PA subset (real replays released alongside 2019 PA), if obtainable.
- Optional: BTAS 2016 / AVspoof replay subset (Idiap license) as a third real corpus.
NOTE on RedDots Replayed: ASVspoof 2017 is built from RedDots Replayed, so testing on RedDots adds almost
no independent evidence. Skip it unless I say otherwise; if used, ensure no overlap with 2017 V2 Eval.

DECISION GATE 0: summarise 0.2, 0.4, 0.5, 0.7. These determine the title and framing.

---

## PHASE 1: Model x Data factorial (supports or kills the title claim)

### 1.1 Grid
Models:
  (a) CQCC-GMM (existing implementation)
  (b) LCNN-9 on CQT (existing pipeline, repeat-padding, trimmed audio)
  (c) AASIST on raw waveform (official implementation)
  (d) WavLM 0-4 + ECAPA (current main model)
  (e) OPTIONAL: partially fine-tuned WavLM (unfreeze CNN encoder + layers 0-4, low LR 1e-5) + ECAPA
Training data: 2019 PA (trimmed), 2017 V2 train, 2017 V2 train+dev, ReMASC Core, ReMASC size-matched (3,014).
Test: 2019 PA Dev, 2017 V2 Eval, ReMASC Eval (with/without TTS speaker), 2021 PA Eval, 2019 real-PA.
Seeds: 3 (GMM: 1 is fine, it's deterministic up to init; use 3 inits).

### 1.2 Variance decomposition (novel framing of the title claim)
Two-way ANOVA (or mixed model with seed as replicate) on logit(EER) for each real test set:
factors = training data, model, interaction. Report the share of variance explained (eta squared) by data
vs model. This turns "data matters more than model design" into a measured quantity.
Also report: is the ReMASC advantage present for EVERY model? (If CQCC-GMM or LCNN on ReMASC fail, the
claim must be scoped to SSL front-ends.)

### 1.3 Explicitly address the CQCC-GMM in-domain number
The paper reports CQCC-GMM within 2017 = 11.77%, better than ReMASC-trained ECAPA (15.20%). Put this in the
main table and discuss it head-on. Also report the 2017 train+dev in-domain references.

### 1.4 OPTIONAL: standard source/target domain-adversarial training
Gradient reversal with corpus-level domain labels: labelled 2019 PA (or ReMASC) as source, UNLABELLED
2017 V2 train+dev audio as target (we already use this audio for mean teacher). Compare with Wang et al.
Interspeech 2019. Test on 2017 Eval and 2021 PA Eval. Clearly mark that unlabelled target-corpus audio is used.

DECISION GATE 1.

---

## PHASE 2: Better performance with the existing data (practical gains)

Run each on ReMASC Core training, 3 seeds, test on all real test sets. Keep only what helps beyond CIs.
2.1 RawBoost augmentation (Tak et al., ICASSP 2022), algorithms 1-3 and combined.
2.2 Multi-channel ReMASC as data augmentation: we currently keep ONE channel. Use all array channels as
    separate training samples (same split, same speakers). This adds microphone-position diversity for free.
    Test single-channel at eval as before. (Inspired by recent ReMASC work by Neri & Virtanen 2025 on
    microphone-array mismatch; we do NOT adopt their multi-channel beamforming model because 2017/2021 are
    single-channel.) Report whether this helps given that recorder diversity mattered little in Section 5.3.
2.3 One-class softmax loss (OC-Softmax, Zhang et al. 2021) instead of cross-entropy.
2.4 Sharpness-aware minimisation (SAM/ASAM) optimiser (verify citation: Shim et al., Interspeech 2023,
    anti-spoofing with sharpness-aware optimisation).
2.5 Corpus combination for more playback devices: ReMASC Core + 2017 V2 train (5+3 playback devices),
    and ReMASC + 2019 PA. Leave-one-corpus-out evaluation: train on all-but-one real corpus, test on the
    held-out one. This directly tests "more real loudspeakers -> better transfer" across corpora.
2.6 Seed ensembling (score averaging) and WavLM-Large layers 0-6 as a front-end swap.
2.7 Few-shot target adaptation curve: fine-tune the ReMASC model on N = 0, 25, 50, 100, 300, 3014 clips of
    2017 V2 train; test on 2017 Eval. Practical deployment result; compare with the 2019-PA fine-tune.

Pick the best combination ("ReMASC+") and rerun with 5 seeds for the headline number.

DECISION GATE 2.

---

## PHASE 3: NOVEL CONTRIBUTION: Random Loudspeaker Simulation (RLS)

Motivation (our own finding): 2019 PA simulates rooms but not the variety of real loudspeakers, and real
playback-device diversity drives transfer, but ReMASC has only 4-5 devices, so the real dose-response curve
is underpowered. RLS tests the hypothesis CAUSALLY and with high statistical power: synthesise unlimited
loudspeaker diversity and measure transfer to real corpora.

### 3.1 Parametric loudspeaker model (applied to GENUINE speech to create pseudo-replays)
Implement `augment/rls.py` (torch/torchaudio, GPU-friendly, 16 kHz):
- Bass roll-off: high-pass, cutoff LogUniform(80, 500) Hz, order random in {2, 4}.
- Treble roll-off: low-pass, cutoff Uniform(4, 7.8) kHz, mild order.
- 2-5 peaking resonances: centre LogUniform(200, 6000) Hz, gain Uniform(-12, +12) dB, Q LogUniform(1, 5).
- Nonlinear distortion: either soft clip tanh(g*x)/tanh(g), g LogUniform(1, 10), or polynomial
  x + a2*x^2 + a3*x^3 with small random a2, a3; random playback gain.
- Optional second-hop channel: room impulse response (pyroomacoustics or a public RIR set) + random
  microphone EQ + noise floor at SNR Uniform(20, 45) dB.
CRITICAL CONTROL: also pass GENUINE clips through a random single-hop microphone/room channel (mild EQ + RIR
+ noise), so the model cannot learn "any filtering = replay". The only systematic difference between classes
must be the extra loudspeaker + second hop.

### 3.2 Data-driven variant (DR-Mix)
Estimate each ReMASC playback device's response as the ratio of long-term average spectra (replay vs genuine),
per (environment, recorder) cell. First check the ReMASC metadata for paired genuine/replay recordings of the
same utterance; use paired ratios if available, pooled LTAS ratios otherwise. Then create new virtual
devices by random convex combinations of device responses in the log-magnitude domain plus random perturbation.
Use ONLY ReMASC Core training speakers for estimation. Never estimate from 2017/2021/2019-real data.

### 3.3 Experiments
A. Fix simulation: train on 2019 PA bona fide + its replays + RLS pseudo-replays (and RLS-processed bona fide
   per 3.1 control). Question: does adding loudspeaker diversity to simulated data close the gap to real
   corpora? Compare with 2019 PA baseline (34.3% on 2017).
B. Pure simulation: train ONLY on genuine speech (2019 PA bona fide, optionally ReMASC Core genuine) with RLS
   pseudo-replays. Question: how far can loudspeaker simulation alone go without any real replays?
C. Dose-response (key figure of the paper): number of distinct simulated loudspeakers
   K in {1, 2, 4, 8, 16, 64, 256, fresh-per-sample}. Fix total training size. 3 seeds per K. Plot EER on
   2017 Eval, 2021 PA Eval, ReMASC Eval vs K. This is the high-powered version of Figure 1.
D. Component ablation: linear response only / nonlinearity only / both / both + second hop.
   Question: which loudspeaker property carries the transferable cue?
E. Real + simulated: ReMASC Core + RLS (or DR-Mix). Question: does synthetic device diversity improve
   beyond real data (15.2% on 2017)?
F. DR-Mix vs parametric RLS, same K.
Run C and D with the main model; repeat the best setting of A/B/E with LCNN and AASIST (model-independence).

### 3.4 Interpretability (supports the physical explanation)
- Band-masking test: at test time, low-pass / high-pass / band-stop the input in octave bands and measure
  EER change on 2017 Eval for the ReMASC model and the best RLS model. Which bands carry the cue?
- Plot estimated LTAS responses of ReMASC devices next to the RLS parameter ranges.
- Correlate per-playback-device EER on 2017 Eval (Phase 0.5) with how close that device's estimated
  response is to the training device responses, if 2017 metadata allows grouping.

DECISION GATE 3: report whether RLS works. Both outcomes are publishable:
- If RLS helps: the paper gains a novel method + causal evidence; centre the paper on it.
- If RLS does not help: report it as evidence that real loudspeakers have properties our parametric model
  misses (component ablation shows which), keep the empirical-study framing.

---

## PHASE 4: SASV evaluation upgrades
4.1 Score calibration of CM scores with logistic regression fitted on SOURCE held-out data only.
4.2 Report a-DCF (Shim et al., Odyssey 2024; verify reference) and t-DCF alongside SASV-EER.
4.3 Add score-level ASV+CM fusion (e.g. product of calibrated probabilities, or linear fusion fitted on
    source held-out data) next to the hard cascade.
4.4 Analyse the genuine-rejection problem (8-12% of genuine clips scored < 0.01): which speakers, devices,
    durations? Does RLS or Phase 2 reduce it?
4.5 Re-run the cascade with the final best CM(s) on all real test sets, including 2021 PA if speaker
    labels allow enrolment (check; skip if not possible and say so).

---

## PHASE 5: Paper rewrite (only after gates 0-3)

### 5.1 Title: choose based on results
- If RLS helps:
  "Simulating Loudspeaker Diversity: Replay Attack Detection that Transfers to Real Recordings"
  or "Loudspeakers, Not Layers: Real and Simulated Playback-Device Diversity for Cross-Corpus Replay Detection"
- If RLS doesn't help but the factorial confirms data >> model for all models:
  "Loudspeakers, Not Layers: Playback-Device Diversity Drives Cross-Corpus Replay Attack Detection"
- If the data effect holds only for SSL front-ends:
  "Real Playback-Device Diversity, Not Model Design, Drives Cross-Corpus Replay Detection with
   Self-Supervised Front-Ends"
- If Phase 0.4 shows device TYPE rather than COUNT matters, drop "diversity" from the title and say
  "playback devices".

### 5.2 Related work to ADD (verify each reference, never invent bibliographic details)
- Gong et al., Interspeech 2019 (ReMASC paper): their own cross-corpus result, CQCC-GMM trained on RedDots
  Replayed + ReMASC lowered RedDots Replayed eval EER to 20.2%. Position our zero-target-data result as
  an extension.
- Chettri, Gonzalez Hautamaki, Sahidullah, Kinnunen, "Data Quality as Predictor of Voice Anti-Spoofing
  Generalization", Interspeech 2021: cross-corpus matrix incl. 2017, 2019 PA, 2019 real PA, ReMASC, BTAS.
  Compare our numbers with theirs in a table.
- Liu et al. 2023 (ASVspoof 2021 overview): non-speech removal on PA hidden subsets; length vs content
  of non-speech. Reposition our silence finding.
- Wang et al., Interspeech 2019, "Cross-Domain Replay Spoofing Attack Detection Using Domain Adversarial
  Training" (2017 V2 + BTAS).
- Neri & Virtanen 2025: M-ALRAD multi-channel replay detection on ReMASC; microphone-array mismatch study;
  acoustic simulation framework for multi-channel replay detection (relevant to RLS; explain how RLS
  differs: loudspeaker-response diversity rather than room/array simulation).
- RawBoost (Tak et al. 2022), OC-Softmax (Zhang et al. 2021), a-DCF, AASIST already cited.

### 5.3 Structure (12 pages max, SCITEPRESS template, double-blind, check PDF metadata)
1 Intro (problem, shortcuts, data vs model, RLS, SASV) | 2 Related work | 3 Data & protocol (incl. ReMASC Eval
composition, new test sets) | 4 Shortcuts in simulated training data | 5 Model x data factorial + variance
decomposition | 6 What diversity matters (real ablation + RLS dose-response + component ablation) |
7 SASV | 8 Discussion & limitations | 9 Conclusion.
Add a pipeline figure. Split Figure 1 into panels per sweep. Enlarge Figure 2 fonts. Define every metric.
Formal register (remove "usual suspects").

### 5.4 Reproducibility section
Code release statement (anonymised link at review time), ReMASC file lists and held-out speaker IDs, channel
index and resampling, trimming implementation details, test-time cropping/padding, epochs selected,
all ablation subset definitions, SASV trial lists, seeds, hardware, hyperparameters for every model.

---

## Execution order and priorities
1. Phase 0 (all) -> highest impact, lowest cost.
2. Phase 1.1-1.3 with models (b), (c), (d) on 2017 train / ReMASC first.
3. Phase 3 C and D (dose-response + component ablation): the novel core.
4. Phase 2 (pick 2.1, 2.2, 2.5, 2.7 first).
5. Phase 3 A, B, E, F; Phase 4; Phase 1.4 and 2.3/2.4/2.6 if time remains.
6. Phase 5.

Start now with Phase 0. First, explore the repo structure, locate the training/eval code, the LaTeX source,
existing run logs and checkpoints, and show me what you found and your Phase 0 plan.
