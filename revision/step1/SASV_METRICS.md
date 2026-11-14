# Step 1c: how the SASV numbers are computed (checked against `codebase_wavelm/sasv_eval.py`)

**Trials.**
- **ReMASC Eval and 2017 V2 Eval.** Every speaker with more than 10 genuine clips is enrolled with 10
  genuine clips, drawn at random with seed 0 (`per_speaker_trials`).
  - target: the rest of that speaker's genuine clips;
  - spoof: that speaker's replays;
  - non-target: every genuine clip of every other speaker.
- **2019 PA Dev.** The official ASV protocol (`trials_2019_dev`).
- **2021 PA hidden subsets.** As for 2017, using the speaker column of the CM keys (`trials_2021`).

**ASV score.** Cosine similarity between the trial embedding and the L2-normalised mean of the
claimed speaker's enrolment embeddings. The embeddings come from the pretrained SpeechBrain ECAPA
(`load_speaker_model`) (`run`, lines computing `centroids` and `asv`).

**EER routine** (`eer_threshold`).
- It computes `roc_curve` on positive and negative scores and takes the ROC point minimising
  |FNR − FPR|.
- It reports 50 × (FNR + FPR) at that point. There is **no interpolation** between ROC points.
- Ties share one ROC point.

**Metrics** (`sasv_metrics`).
- SV-EER = EER(target vs non-target).
- SPF-EER = EER(target vs spoof).
- SASV-EER = EER(target vs non-target ∪ spoof).
- The shares accepted are taken at a fixed ASV threshold. That threshold is either the test set's own
  SV-EER point or, with `--calibrate`, the SV-EER point on the 8 held-out ReMASC Core speakers.

**Hard cascade** (`run`, the loop over CMs).
- The fused score is the ASV score where CM log-odds ≥ CM threshold, and −10⁹ (`BLOCKED`) otherwise.
- The same three EERs are then computed on the fused scores.
- The CM threshold is one of:
  1. probability 0.5 (`thr0.5`);
  2. the CM's own target-vs-spoof EER point **on the test set** (`oracle`);
  3. with `--calibrate`, thresholds from the CM's held-out data (`calibrated, CM …`).

**Consequence for the cascade's SASV-EER.**
- Every trial the CM rejects gets the same score, −10⁹, so the ROC has one large tied block.
- The curve cannot reach any FNR below the CM's target-rejection rate except at the single point
  where everything is accepted.
- When the CM rejects more targets than the EER fraction, the |FNR − FPR| minimum falls at a point
  where FNR and FPR differ widely. The reported "EER" is then their average, not an equal-error point.
- So for a hard cascade the SASV-EER is really an operating point fixed by the CM threshold, not a
  threshold-free error rate. It should be reported together with the two rates it averages, or
  replaced by the (target accepted, replay accepted, non-target accepted) triple at fixed thresholds.

**What the paper currently uses.**
- **Table 7 (SASV, ASV alone):** no CM, so no cascade issue. The acceptance shares use the held-out
  ASV threshold.
- **"Fixed thresholds" paragraph:** `calibrated` CM thresholds from each CM's held-out data. Its
  SASV-EERs (14.46%, 45–46%, 15.16% → 17.31%) are subject to the tied-block caveat above.
- **Tables 8 and 9 (per attack):** acceptance shares, not EERs. The CM threshold rejects 10% of the
  test set's own genuine target trials (`sasv_per_attack.py --cm_frr 10`). **This sets a threshold on
  test data.** The paper says so, but under the revision rules it needs the fixed-threshold version (P3)
  as the main result, with the equal-cost version at most as a DET-style supplement.
- The `oracle` cascade rows are printed by `sasv_eval.py` but not used in the paper.
