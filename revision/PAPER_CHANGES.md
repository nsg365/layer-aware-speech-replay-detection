# Paper changes from the revision (Step 3, round 1: 2026-11-15)

Results the user has seen: Step 1, P2, P3, P5, P10. Still pending, marked as `% PENDING` comments in
`paper/main.tex`, not in the text: P6, P1, P4, P11, P12.
The title line in `main.tex` is unchanged; the user sets the title in Overleaf.

## Conclusions that changed (flagged)

| # | Before | After | Evidence |
|---|---|---|---|
| C1 | ReMASC training is "better than training on 2017's own training set" (abstract, intro, Sec. 5, conclusion) | "on par with" | P5: at the same 360k budget, ReMASC Core vs 2017 V2 train −2.85 pp, CI [−9.05, +2.26] (`revision/p5/paired.md`) |
| C2 | Size-matched ReMASC (3k) beat 2017 train, "not a matter of quantity" | −5.39 pp, CI [−11.53, +0.30], p 0.07: no longer claimed | `revision/step1/paired.md` |
| C3 | ECAPA and AASIST "beat training on 2017 V2 itself" | "do at least as well"; AASIST p 0.07 | `revision/step1/paired.md` |
| C4 | RLS "matching ReMASC"; implied better than 2017 in-domain (21.54) | indistinguishable from ReMASC (−1.22, CI [−5.55, +3.49]) and from 2017 train at 360k (−4.07, CI [−12.03, +2.81]); worse than 2017 train+dev (+5.42, CI [+0.27, +10.17]) | P5 |
| C5 | "the loudspeaker's frequency response alone accounts for most of this" | still true, but no single part (bass, treble, resonances) does; bass alone falls to chance or below on ReMASC and 2021 | P2 (`revision/p2/paired.md`) |
| C6 | ReMASC + RLS "lowest 2017 V2 Eval error in the paper (13.9%)" | removed: −2.71 pp, CI [−5.68, +0.33], not significant; 2017 train+dev gives 9.99 | Step 1a, P5 |
| C7 | 2019 PA + RLS "lowers the error on every unseen corpus" | 2017 and real 2021 significant, ReMASC not (p 0.25) | Step 1a |
| C8 | RLS "as few replays as ReMASC (19.5% vs 19.1%)" in front of the ASV (abstract, Sec. 7, conclusion) | thresholds now fixed on 2017 V2 Dev: RLS 85.8% real users / 15.4% replays; ReMASC 75.7 / 10.2; the 19.5/19.1 equal-cost numbers kept only as a DET-style comparison that uses test labels | P3 (`revision/p3/P3_REPORT.md`) |
| C9 | 2021 PA: "the recording distance decides more than the replay device" | removed: at fixed thresholds every detector accepts only 15.7–26.4% of real users on 2021 PA, so per-condition differences are not interpreted | P3 |
| C10 | Shortcut contribution presented as our finding | credited to Chettri et al. (Interspeech 2019); our part is that it does not transfer | literature check 2026-11-15 |
| C11 | Abstract silent on where RLS fails | states that RLS does not transfer to ReMASC or real 2021 PA (min t-DCF 0.97) | Step 1b (`revision/step1/tdcf.md`) |

## Numbers changed or added (old → new, source)

**Abstract / intro / contributions:** see C1, C4, C5, C8, C10, C11. New: 85.8% / 15.4% (P3 dev2017).

**Setup**
- Epochs: "10 epochs" → "10 epochs (30 on 2017 V2 train, about 90,000 examples)" — `revision/AUDIT.md` (b).
- New sentence: our ECAPA for the RLS rows differs only in attention width, 8.7M vs 8.0M parameters — AUDIT (d).
- Bootstrap: "over the test clips" → cluster bootstrap over speakers (two-way on 2017 V2: 24 × 57), seeds pooled — `revision/step1/paired_bootstrap.py`.

**Sec. 4**
- Trailing silence: + citation of Chettri et al. 2019.
- "Layers 0–12 / layer 0 make no difference" + "(single runs)" — AUDIT (e).
- Mean teacher: "unlabelled 2017 audio" → "unlabelled 2017 V2 train and dev audio" — AUDIT (e).

**Sec. 5**
- ReMASC vs 2017 train: seed-0 clip CI −7.1 [−8.3, −6.0], p ≤ 0.001 → −6.35 [−12.56, −1.08], p 0.018 — Step 1a.
- ReMASC 3k: + −5.39 [−11.53, +0.30], p 0.07 — Step 1a.
- New: P5 numbers 19.48 ± 2.83, 9.99 ± 0.80, ReMASC (ours) 16.63, −2.85 [−9.05, +2.26], +6.64 [+0.47, +11.95] — `revision/p5/paired.md`, `results.json` (sample std).
- 2021 real: "same ordering (25.7 vs 29.4 and 45.9)" → ReMASC beats 2019 PA but not the budget-matched 2017 model (23.6) — P5.
- AASIST gap 6.7 → 6.6 (27.55 − 20.91), + CI [−14.03, +0.64], p 0.07 — Step 1a.
- Device R²: + per-subset 0.86 / 0.35 (15 subsets) — `revision/step1/device_r2.md`.
- Table 4 means recomputed from the score files (`revision/step1/tdcf.md`): ECAPA 2019 PA ReMASC 37.39 → 37.40; AASIST 2017 train on 2017 27.56 → 27.55; LCNN 2019 PA 2021 trim 52.56 → 52.57; LCNN 2017 train ReMASC 46.48 → 46.47; LCNN ReMASC 3k on 2017 45.59 → 45.58; GMM 2019 PA ReMASC 47.74 → 47.73; GMM ReMASC 3k in-domain 29.66 → 29.65. Table 2 trimmed ReMASC 37.39 → 37.40.

**Sec. 6 / Table 6**
- New rows: 2017 V2 train (360k) and 2017 V2 train + dev (360k) references (P5); five sub-component rows (P2).
- Rounding: ReMASC ref on 2017 16.64 → 16.63; non-linearity only trim 46.46 → 46.45; linear only notrim 40.75 → 40.76; linear + non-linearity notrim 43.07 → 43.06; 2019 PA + RawBoost on 2017 28.87 → 28.86; RLS from ReMASC genuine trim 31.42 → 31.43 — `revision/step1/tdcf.md`.
- Bold removed from ReMASC + RLS 13.92 (C6).
- Text: RLS vs 2019 PA −18.80; vs ReMASC −1.22; vs 2017 train 360k −4.07; vs train+dev +5.42 — Step 1a, P5.
- New paragraph: sub-components (P2) — `revision/p2/paired.md`.
- New paragraph: WavLM layer probes (P10) — `revision/p10/probe.md` (figure not included; page limit).
- New sentence: min t-DCF 0.41 (2017), 0.97 (ReMASC, real 2021) for RLS — `revision/step1/tdcf.md`.
- Significance added to 2019 PA + RLS (C7) and ReMASC + RLS (C6).

**Sec. 7 / Tables 8–9**
- Thresholds: 10% FRR on the test set → EER point on 2017 V2 Dev (P3). Every number in both tables
  replaced from `revision/p3/per_attack_dev2017.json`; "Real users accepted" rows added; bold removed
  (detectors operate at different costs, so "lowest" is no longer a fair highlight).
- Device codes corrected (not in 2017 V2 Eval): P01, P02, P06, E04, E05; smartphone/tablet 10 → 9 devices — AUDIT (e).
- Text rewritten with the new numbers (C8, C9).
- "Fixed thresholds" paragraph (SASV-EER 19.20 → 14.46, 15.16 → 17.31, 45–46; replays 14.9%, 2.3%) removed:
  its cascade SASV-EERs are operating points, not EERs (`revision/step1/SASV_METRICS.md`), and P3
  supersedes it. Replaced by "Other thresholds": RLS calibration set (62.8 / 5.2 on 2017; 56.3 / 21.1 on
  ReMASC; 2019 PA 19.4, ReMASC 96.3 real users on 2017) and the equal-cost 19.5 / 19.1 — P3.

**Sec. 8–9**
- Discussion: + P2 and P10 evidence; + caveat that 2017 train+dev (9.99) still wins.
- Limitations: t-DCF no longer "future work" (computed); + thresholds do not transfer; + ranges fixed before
  the first result (AUDIT (a)); + ReMASC Eval has 11 speakers.
- Conclusion: C1, C4, C5, C8.

**References added:** chettri2019ensemble, muller2025replay (ReplayDF), zhang2026echofake, go2023pretraining;
neri2025acoustic updated from arXiv to MMSP 2026.

## Round 1b (2026-11-15): wording that leaned positive, corrected after the user asked

1. "statistically indistinguishable" / "as good as" / "on par" (RLS vs ReMASC and vs 2017 train) → "not
   significantly different from"; Sec. 6 adds that the intervals are wide, so this is not evidence of equality.
   Abstract and conclusion now also state that 2017 train + dev (9.99%) beats RLS.
2. Abstract threshold sentence: now says 2017 V2 Dev contains real replays, and gives the 2017-free
   calibration-set operating point too (62.8% / 5.2%).
3. Sec. 7: removed "the most of the four detectors" (an artefact of each detector's operating point); added
   that the pairs are not directly comparable and that the thresholds use 2017 V2 Dev replays.
4. P10: no longer listed as evidence in the Discussion; the paragraph says layers 0–4 were chosen before the
   analysis and that the probes do not show the detector relies on the encoded response.
5. Limitations: + the idea for RLS came from 2017 V2 Eval analyses, so 2017 V2 Eval is not a fully blind test
   (AUDIT (a) caveat).
6. Contribution 2: "fixed spectral features do not transfer at all" → "fall far behind in-domain training"
   (the CQCC-GMM trained on ReMASC gets 26.9%, well above chance).

## Round 1c (2026-11-15): ReMASC vs 2017 V2 train wording, user's choice

"on par with training on 2017's own training set" (abstract, intro, contribution 2, conclusion) → "better than
training on 2017's own training set (21.5%, p = 0.018), though not significantly so once that model is trained
for as long as our baselines" — Step 1a (SB, 90k examples) and P5 (360k). Both results stay together: the 90k
model was under-trained (AUDIT (b)), so the first result alone would compare against a weakened baseline.

## Round 2 (2026-11-15): P6 and P11

**Conclusion changes (flagged)**
- C12 (P6): the 2019 PA shortcut is not the *length* of the silence. With silence durations balanced between
  the classes (no audio removed), in-domain EER stays 6.8% (random control 6.3%; trimmed 12.4%), so the cue is in
  the content of the silent regions. Abstract "longer trailing silence" → "the trailing silence"; contribution 4
  extended. Cross-corpus effect of matching is inconsistent (2017 +3.0 p 0.02; 2021 real −5.1 p < 0.002;
  ReMASC n.s.). Source: `revision/p6/paired.md`, `results.json`, `eval_2019dev_full.json`.
- C13 (P11): measured headphone responses help on headphone replays (ReMASC −15.2 pp, CI [−22.1, −5.9]; 2017
  V2 −6.2 pp with the half mix, CI [−11.7, −0.6]) but are worse than parametric RLS on every test set overall,
  including the blind real 2021 PA subset (46.3 / 40.8 vs 39.4). Source: `revision/p11/paired.md`.

**Numbers added**
- Table 2: silence-matched 6.76 ± 0.21 / 34.23 ± 1.71 / 29.56 ± 1.22; random 6.33 ± 0.20 / 31.21 ± 2.89 /
  30.33 ± 1.38 (full 2019 PA Dev / 2017 V2 Eval / ReMASC Eval; sample std over 3 seeds).
- Table 6: measured headphones 34.68 ± 0.54 / 28.06 ± 1.12 / 42.44 ± 2.50 / 46.31 ± 0.32 / 52.30 ± 0.23;
  half/half 33.73 ± 1.34 / 18.16 ± 0.79 / 45.78 ± 1.30 / 40.77 ± 1.58 / 46.34 ± 1.62.
- Reference added: autoeq (GitHub, commit 7ae0f56, measurements by oratory1990).

## Round 3 (2026-11-15): P4

- C14 (P4): restricting RLS to small- or large-loudspeaker ranges raises 2017 V2 Eval EER from 15.4% to 29.9% /
  29.5%; per 2017 device group each version catches its own device type (small: laptop/tablet/phone 5.4% vs full
  RLS 10.7%, −5.3 pp CI [−8.8, −2.9]; but studio monitors 47.9% vs 15.9%) and misses the other (large: studio
  monitors 18.7%, n.s. vs full; laptop/tablet/phone 38.5%). Real 2021 PA: small 36.7 vs 39.4 (p < 0.002), large 48.1.
- Table 6 rows: small 28.91 ± 0.73 / 29.85 ± 0.49 / 41.19 ± 0.85 / 36.73 ± 1.29 / 45.82 ± 1.43; large 49.92 ± 0.41 /
  29.50 ± 0.39 / 35.44 ± 0.88 / 48.05 ± 0.39 / 39.71 ± 0.76. Source: `revision/p4/paired.md`, `results.json`.
- Deviation from the plan: per-group threshold-free EERs, not acceptance at the P3 thresholds (no 2017 Dev scores).

## Round 4 (2026-11-16): P1 and P12

- C15 (P1): of 8 halved/doubled ranges, 5 change 2017 V2 Eval by < 0.3 pp; worse: resonance gain halved 19.4%
  (+4.0, p < 0.002), bass halved 18.1% (p 0.07), non-linearity doubled 17.0% (p 0.004); none significantly better
  on 2017 V2 or ReMASC; real 2021 PA −4.8 to +3.5 pp (best 34.6%). Contribution 3 and Limitations extended.
  Source: `revision/p1/paired.md`.
- C16 (P12): worst-case loudspeakers: ReMASC 34.51 → 32.03 (−2.48, CI [−4.34, −1.04]); 2017 14.67 (n.s.); real 2021
  40.18 (+0.75, p 0.03). Edge shares ≤ 19%. Table 6 row 32.53 ± 1.61 / 14.67 ± 1.19 / 32.03 ± 1.79 / 40.18 ± 3.98 /
  40.68 ± 2.28. Source: `revision/p12/paired.md`, `run_p12.log`.
- All `% PENDING` comments removed: every planned item 1–6 plus P10–P12 is now in the paper.

## Round 5 (2026-11-16): P7, P8, P9

- C17 (P7): once the training data transfer, layers matter: layers 0-12 worse than 0-4 on 2017 V2 (ReMASC 17.9 vs
  15.2, +2.7 CI [+1.6, +4.4]; RLS 16.5 vs 15.4, +1.1 CI [+0.1, +2.0]); layer 0 alone worse on real 2021 PA with
  ReMASC (31.8 vs 25.7) and on ReMASC Eval with RLS (37.6 vs 34.5); none better than 0-4 on 2017 V2 or ReMASC Eval;
  RLS 0-12 slightly better on real 2021 (37.8 vs 39.4). New paragraph in Sec. 6. Source: `revision/p7/paired.md`.
- C18 (P8a): Table 3 "Layers 0-12" (1 seed: 4.96 / 33.04) → 3 seeds 5.07 ± 0.24 / 34.79 ± 1.86; new row "Layer 0 only"
  5.26 ± 0.09 / 35.13 ± 0.70; "(single runs)" removed. Bi-resolution LCNN stays 1 seed (caches gone; stated in Limitations).
  Source: `revision/p8/results.json` + seed 0 from `outputs/ecapa_results.json`.
- C19 (P8b): all 15 subsets per axis now 3 seeds (135 runs). Sony R² 0.80 per run (was 0.80), 0.87 per subset (was 0.86);
  device count 0.33 / 0.36 (was 0.31 / 0.35); one playback device 32.66 → 33.38 (32.66 was the seed-0 mean);
  one recorder 21.97 → 22.09. Figure redrawn; its 2017 V2 train reference line corrected 23.18 → 21.54 (Table 4).
  Limitations: single-seed ablation sentence removed. Source: `revision/p8/p8b.md`.
- C20 (P9): wider ranges (bass to 40 Hz, treble rise) are worse on ReMASC (39.2 / 40.5 vs 34.5) and 2017 V2 (17.2 p 0.06;
  18.4 p 0.03); the far-field room lowers real 2021 PA to 36.2 (−3.3, CI [−4.3, −2.2]) and raises simulated 2021 to
  48.9. ReMASC not blind for P9. Two Table 6 rows, new paragraph. Source: `revision/p9/paired.md`.

## Round 6 (2026-11-16): cuts for the 12-page limit (regular paper), approved by the user

No result removed; every number kept is unchanged. Text 10,390 → 9,388 words; Tables 3 and 7 folded into the text.
1. Table 9: the 2021 PA per-distance / per-device rows removed (not interpreted at that operating point).
2. Sec. 6: the four paragraphs P1, P12, P9, P11 merged into one "Variations of RLS" paragraph.
   **Correction while merging:** the P11 text said "both variants are worse than parametric RLS on every test set";
   the half/half variant on 2017 V2 (18.2 vs 15.4, p 0.11) and the headphones-only variant on ReMASC (42.4 vs 34.5,
   p 0.06) are not significant. Now the plain numbers, "significant on 2021 PA for both" (`revision/p11/paired.md`).
3. Table 7 (ASV alone) → one sentence; the ASV-alone SASV-EERs (15.16 / 19.20 / 27.15) are dropped, as is the
   sentence announcing SV-/SPF-/SASV-EER (the cascade SASV-EER is an operating point; Step 1c).
4. Table 3 → numbers in the text (means only; the stds remain in git history and outputs/).
5. Sec. 7 prose shortened (environment/recorder, 2019 PA Dev, 2021 PA, other thresholds).
6. Padding paragraph and silence-matching paragraph shortened (P6 numbers kept: 6.8 / 6.3 / 12.4).
7. Related work ("Replay corpora", "Shortcuts") and the conclusion tightened.
Previous full text: git history (commit 8a0b95b).

## Round 7 (2026-11-16): second trim (13 → 12 pages; the user's compile showed half a column of references on p. 13)

About 300 words, no numbers changed, no result removed: corpus paragraph (counts already in Table 1), RawBoost
paragraph, "second hop" sentences, ReMASC-genuine paragraph (its 2017 / 2021 numbers remain in Table 6), K sweep
(seed spread ranges dropped), layers paragraph, and the introduction's roadmap paragraph (it repeated the
contributions; its ReMASC-vs-2017 comparison is dropped there rather than kept without its qualification).

## Round 8 (2026-11-19): C1a, the ReplayDF blind test (review round 2, Part C) — **conclusion changed**

**C12 (changed conclusion).** Before: "RLS does not transfer to ReMASC Eval or to the real 2021 PA subset" (abstract,
conclusion), with 2017 V2 the only corpus where it worked, and that one not blind. Now: on ReplayDF (109
loudspeaker–microphone setups never used in this work; RLS ranges fixed long before) RLS is the best of the four
detectors, 4.78 ± 0.37 vs ReMASC Core 7.78 ± 0.70 (−3.00, CI [−4.33, −1.71], bootstrap over setups), 2017 V2 train
8.37, 2019 PA 15.66. It still does not transfer to ReMASC Eval or real 2021 PA; that statement stays.
Qualification added in the same paragraph and in Limitations: the genuine class (M-AILABS studio audio) never passed
through a room or microphone, so the test is easier; the second-hop-only control gets 24.25 here (38.04 on 2017 V2)
and non-linearity only 28.13 (48.69). Clip properties as scores: 42.3–48.3. Full RLS − control −19.47, CI
[−22.23, −17.01]; linear only 12.55. Source: `revision2/c1a/c1a.md` (diagnostic `run_c1a_diag.sh`, added after the
first result and reported as run).
Changed text: abstract (198 words), contributions (RLS bullet), Sec. 3.1 first sentence, new Sec. 6.2 paragraph
"A blind test on 109 new setups", Limitations, Conclusions.
Offsetting cuts (no number changed in a table, no result removed): Sec. 4.3 model/training changes paragraph (in-domain
numbers and the environment-probe accuracy dropped from the prose), RawBoost paragraph (its ReMASC/2021 numbers remain
in Table 6), WavLM probing paragraph (layer-4 R², 0.00 on untouched clips, and layer 0 on 2021 PA dropped). Net about
+75 words over 7686df9; page count to be checked in Overleaf.

## Round 9 (2026-11-20): review round 3 (E1-E6, T1-T6) — **claims changed**

Rules applied (results: revision3/e*/e*.md, RUNLOG.md "2026-11-20 analyses"):
- **E1** (ReplayDF with room + mic on the genuine clips): rule A fired mechanically (control - RLS +67.41), but 2019 PA (9.51) beats RLS (12.09; +2.58 [+0.74, +4.47]). "RLS is our best detector on ReplayDF" removed everywhere (abstract, contributions, conclusions); RLS still beats ReMASC and 2017 V2 training in both settings. New Table "ReplayDF" (studio vs with room + mic; controls; AASIST/LCNN).
- **E2** (2019 PA by quality class): "close" fired (C - RLS +6.91 [-0.78, +16.42]); new Discussion paragraph "2019 PA simulates loudspeakers too"; rows added to Table 6.
- **E3** (strength-matched spline control): +11.62 [-0.18, +22.90], p 0.056: neither rule branch; per the user (2026-11-20) the claim is weakened: "the loudspeaker-like shape is not shown to matter beyond the strength of the colouring" (abstract, contributions, Sec. 6.2, Discussion, Conclusions, Limitations). Deviation (Dev.) columns added to Tables 6 and 7; spline row in Table 6.
- **E4** (3 seeds, spectral distance): rho -0.27 [-0.54, +0.14]: "each device catches what resembles it" removed everywhere; Table 5 ReMASC rows now 3-seed means; iPod vs small RLS on built-in speakers 8.2 vs 5.4, CI [-2.7, +7.8] -> 9.6 vs 5.4, +4.19 [-3.06, +10.06] (revision3/t4/devgroup_paired.json); Sony ranges 3-7 / 17-25 / 24-28 -> 2-7 / 16-26 / 19-27.
- **E5** (AASIST/LCNN with RLS): advice scoped to the WavLM front-end; RLS rows added to Table 3.
- **E6**: new Table "Published cross-corpus results" + Discussion paragraph.

T2: headphones no longer "without a loudspeaker" (contribution 1, Table 8 label "Line output, no acoustic playback", Sec. 7.2, Discussion, Conclusions); new Discussion paragraph on missing bass.
T4: Table 6 Delta: two columns, every entry with its CI (revision3/t4/table6_deltas.md); ReMASC + RLS now vs full RLS (-1.49 [-5.28, +2.23]) instead of vs ReMASC (-2.71). New Table "Further tests" (min t-DCF, 2021 PA 10 % draw). Prose-only numbers moved to tables or dropped: Sec. 6.2 (RawBoost 37.1/51.9/28.9/28.4, t-DCF 0.41/0.97, C1b 40.0/50.1/37.4/30.0, ReplayDF 7.8/8.4/15.7/12.6, control 19.5 pp, far-field 36.2 — all in tables); 2019 PA Dev 75 % / 32 % -> "not shown"; R^2 0.87/0.36 (one point per subset) and Chettri's 6.0 -> 19.8 dropped for space.
T5: intro 28-49 -> 28-41; resonances "fall far short" -> "worse but not significantly"; heading scoped to 2017 V2; wider ranges: significant on ReMASC (4.7, 6.0 pp), on 2017 V2 only with the far-field room; Sec. 3.2 implementation gap 15.20 vs 16.63 (+1.44 [+0.34, +2.69], same epochs and selection) and which ECAPA / which 2017 detector (90k) in Sec. 7, Table 5, layers, ReplayDF; Figure 2 caption (room and mic cancel within a cell; code checked: revision/step1/server_audio_stats.py); 2021 PA hidden subsets: both D4, trim = real + VAD, notrim = 2019 PA tool with RIRs/noise measured in the 2021 rooms (Liu et al. 2023, Sec. IV-A/B); Algorithm 1: Hammerstein, 1 Hz clamp, |H| >= 1e-6, polynomial not renormalised, RBJ and Roomsimove cited; "our ASV system accepts"; "replays of bona fide speech"; Sec. 4 opening; bi-resolution ECAPA cites the Muralikrishna thesis; references completed (pages verified on ISCA/IEEE/arXiv), M-AILABS, Wang 2019, Yamagishi 2021, RBJ, Roomsimove added; EchoFake (ICASSP 2026) and Neri & Virtanen (MMSP 2026) verified on arXiv. Figures 2 and 3 redrawn at print size (data files unchanged); Figure 1 label fix in the script, to be re-rendered on the server (full 135-run CSV is there).
T6: Limitations rewritten.
Page count: 12 (local pdflatex + bibtex, no overfull boxes, no undefined refs). Audit: revision3/audit/audit.md (prose: 9 unmatched = design constants and one table sum; table decimals: 0 unmatched).
Follow-up (same day): bi-resolution ECAPA sentence (37.06 %) removed from Sec. 4.2 at the user's request (its only citation, the Muralikrishna thesis, named the institution). Figure 1 re-rendered with the label fix from revision/p8/ablation_merged.csv (the 3-seed data the published figure used; outputs/ecapa_remasc_ablation.csv holds only the seed-0 recorder/environment runs, so the server render in revision3/figures/ is not used). Still 12 pages.

## Round 10 (2026-11-20): review round 4, text only — **conclusions reworded**

No training or scoring. Framing: three messages (what gets through / what transfers incl. near-flat replays spoil training / RLS replay-free, matches on 2017 V2, fails on ReMASC Eval and real 2021 PA). Abstract 195 words.
Changed conclusions: (1) ReplayDF dropped from the abstract; contributions and conclusions state both variants (studio 4.78 best; with room + mic 2019 PA 9.51 vs RLS 12.09). (2) 2019 PA failure scoped to 2017 V2 and to "near-flat class alone reproduces it; removal not run". (3) Shape: "leans towards shape, not established" (was "not shown to matter"). (4) RLS vs ReMASC / 2017 V2 on 2017 V2: "not significantly different, weak evidence" everywhere; headings "transfer like real ones" -> "not significantly worse than real ones".
New numbers in text (sources): interval half-widths 4.52 / 7.42 / 4.95 / 6.35 / 3.63 pp = half the Table 6 CI widths of ReMASC, 2017 V2 360k, 2017 V2 train+dev, linear only, linear+non vs full RLS; 1.4 pp = 1.44 (Sec. 3.2); 540,000 examples (revision3/e2/e2.md); 28.75 vs 34.51, 15.66 -> 9.51 (Tables 6, ReplayDF); rho sign comment (revision3/e4/e4.md).
Moved: AASIST/LCNN-on-RLS sentence from Sec. 5.1 to Sec. 6.2. Table 3: ECAPA RLS row (Table 6 numbers, dagger = our implementation), bolding removed. Table 5 caption: seeds 1-2 retrained because the original checkpoints were gone (revision3/e4/run_e4.sh, revision3/PLAN.md decision 5). Table 6 caption: Dev. = linear filter only, ignores the non-linearity and < 300 Hz; budgets 540,000 vs 322,560. Sec. 7 and Fig. 3 caption: cross-implementation comparison stated. Sec. 7.2 headphone claim now points to the 2017 V2 headphone group, added to Figure 2 (dashed; revision3/e4/groups_2017.json).
Removed: code-availability paragraph (user's decision: no promises); "future work" -> "score-level fusion is not evaluated". Dropped for space (prose-only numbers, no table holds them): WavLM probe R^2 0.70 / <= 0.15; measured-headphone 26.0 vs 41.2 (CI kept out); held-out ReMASC Core 40.6 for ReMASC-genuine RLS; worst-case 34.5 -> 32.0 (difference -2.5, CI kept); SV-EER per corpus (range 0.77-5.14 kept); 2019 PA Dev quality ordering sentence; ReMASC vs 2019 PA on 2021 sentence (numbers in Tables 3/6).
Figures: Fig. 1 labels outside the axes (no overlap with data), Fig. 2 full y-axis label + 2017 V2 headphone group, Fig. 3 legend 6.5 pt at print size; data files unchanged.
Checks: 12 pages, no overfull boxes, no undefined refs/cites; audit revision3/audit/audit.md (13 unmatched prose numbers = design constants, one table sum, and 540,000 from e2.md); PDF metadata author/title empty; no names/institution in text; figure files carry only the Matplotlib software tag.

## Round 11 (2026-11-21): user's framing and tandem tables

- Apologetic caveats removed from abstract, contributions and conclusions ("intervals too wide to show equality", "weak evidence either way", "leans towards shape without establishing it", "role of shape remains open"); they now state the result: not significantly different (15.4 vs 16.6) and the matched filter 11.6 pp worse (p = 0.056). Statistical resolution stated neutrally in Sec. 3.3 ("differences smaller than about 4-7 pp on 2017 V2 are not resolved"), Sec. 6.2 (half-widths 4.5 / 7.4 pp) and Limitations. Note: review round 4 had asked for "leans towards shape but does not establish it" in abstract/contributions; the body (Sec. 6.2) still says so.
- Table 6: 2019 PA Dev and 2021 PA notrim columns removed (user's choice); caption notes quality-class and spline rows were not scored on 2021 PA.
- Further-tests table renamed "Tandem metrics": ASV-alone SV-EER / SPF-EER / SASV-EER on 2017 V2 (0.77 / 35.77 / 19.20), ReMASC Eval (5.14 / 39.79 / 15.16), 2021 trim (0.58 / 41.41 / 7.41) from outputs/sasv_asv_only.json and outputs/sasv_asv_only_2021.json.
- Table 11 (2021 PA real): rows by attacker-to-talker distance c2/c3/c4 (1.5/1.0/0.5 m) and replay-device quality s2/s3/s4 (low/medium/high), Dev-90 thresholds, from revision2/b2/per_attack_dev90.json; distances and qualities from Liu et al. 2023, Table III. Text states the mixed result: distance moves acceptance more than device for the 2019 PA (48.0-75.8 vs 51.7-63.1) and 2017 V2 detectors (5.0-10.8 vs 8.0-8.6), less for ReMASC (1.5-4.6 vs 1.3-5.3) and RLS (32.3-35.7 vs 29.6-38.2); the high-quality device passes most for every detector. ("Distance dominates device colouring" is not supported for all detectors and was not written.)
- Abstract 162 words. Offsetting cuts (no table number removed): related-work Front-ends/Shortcuts, corpora, padding, Sec. 5.2 recorder sentence, Sec. 7.2 matched-point sentence and monitors for ReMASC/RLS, small/large range Q/gain values, ReplayDF "exceeds 30%" detail, published-results ReMASC sentence, Discussion and Limitations tightened; Roomsimove URL, RBJ editors and the long ICASSP name shortened in refs.bib.
- 12 pages, clean compile; audit unchanged (13 unmatched = design constants, one table sum, 540,000 from e2.md).

## Round 12 (2026-11-24): every RLS / reference number from the SpeechBrain reruns

All of the paper's ECAPA numbers now come from SpeechBrain's ECAPA. The round 1–3 runs of our own implementation were rerun with `--backend speechbrain` (revision4/run_sb.sh, 135 runs; revision4/rescore_rls.sh for 2017 V2 Dev, the calibration set and the 2021 PA 10% draw). The paper's analysis scripts were rerun unchanged on these scores (revision4/remapped, see its README). The K sweep and layers come from revision4/analysis/k_layers.json; Table 6 and the extra paired tests from revision4/analysis/sb_compare.md.

Removed: every mention of a second implementation (Sec. 3.2 paragraph, Table 3 dagger, Table 5/6/7/tandem/ReplayDF/Table 8 and Fig. 4 captions, Sec. 7.2, Limitations).

Changed claims:
- **C13, spline control (E3):** +16.15 [+4.94, +28.09], p = 0.002, which meets the pre-set rule. New control matched over 80–7000 Hz: +13.66 [+2.69, +25.30], p = 0.010. "Shape is likely but not established" becomes "on 2017 V2 the loudspeaker-like shape matters". The controls are not significant on ReMASC Eval (stated). The Limitations sentences "role of shape open (p = 0.056)" and "control not matched below 300 Hz" are removed.
- **C14, RLS vs 2017 V2 train at the same budget:** 14.15 vs 21.89, Δ +7.74 [+0.50, +15.86]. RLS is now better (was not significantly different).
- **C15, low-quality 2019 PA class:** 22.16 vs RLS 14.15, +8.01 [+1.50, +15.70]. RLS is better on 2017 V2 (was "within 6.9 pp, n.s."). On ReMASC the two are not significantly different (was "better than RLS").
- **C16, ReplayDF with room + mic:** RLS 9.95 vs 2019 PA 9.51, +0.44 [−1.25, +2.05], not significantly different (was "2019 PA significantly better"). The acoustic column is now filled for all controls; the spline control reaches 9.30, so the variant "does not separate the parts of RLS" (stated).
- **C17, 2017 V2 train + dev vs RLS:** −4.31 [−8.91, +0.26], no longer significant (was −5.42*). The text says "not significantly lower".
- **C18, Table 7:** halved non-linearity now significantly better (−0.7*). Wider variants and measured (half) are now significantly worse on 2017 V2. Worst-case raises real 2021 PA by 3.4 pp (was "changes nothing else"). The text is rewritten.
- **C19, Sec. 6.2 "Where RLS fails":** added to 2019 PA, RLS lowers real 2021 PA by 6.3 pp, while 2017 V2 and ReMASC are not significant; added to ReMASC, only 2021 PA changes (+1.0). This replaces "helps only on 2017 V2". The 2021 10% ordering holds at every distance except D1 (38.1 vs 38.8).
- **Sec. 4.1:** 2017 V2 train at 360k is 21.89; ReMASC Core remains better (−6.69 [−13.69, −1.00]; was n.s.); train + dev is 9.84, better than ReMASC (−5.36 [−9.97, −0.44]).
- **Sec. 7:** RLS lets 25.0% of 2017 V2 replays through at 94.0% of real users (was 29.2 / 94.7). Headphone range 63–79%, built-in/PC 0.4–11.1%, canteen 45–59%. On 2021 PA real, RLS by distance is 18.4–21.1 and by device 17.5–23.6, so distance still moves acceptance less than the device for RLS.
- **Sec. 3.3:** half-widths 3.82 / 7.68 / 4.59 / 5.43 / 3.49 pp; "about 3.5–7.7 pp".
- **Figures:** Fig. 1 360k line at 21.89 (codebase_wavelm/plot_diversity_ablation.py); Fig. 4 sweep from revision4/remapped/revision2/b2.

Audit: revision4/audit/number_audit.py (remapped outputs replace the originals): 12 unmatched prose numbers, all design constants or counts; 0 unmatched table cells. 12 pages, clean compile.

## Round 13 (2026-11-24): open review items and a readability pass

Review items:
- **W4:** Sec. 3.3 no longer says "no target-corpus data is used for ... normalisation"; it states that the CM thresholds of Sec. 7 are set on 2017 V2 Dev.
- **W5:** ReMASC Eval without the TTS speaker's replays (revision4/analysis/remasc_tts_sb.md): ReMASC Core 8.72, RLS 32.92, 2019 PA 32.64. Stated in "Where RLS fails": the ReMASC gap is not caused by that speaker.
- **W8:** Cai et al. 2017 (Interspeech, simulated replays with a parametric reverberator) and Shim et al. 2020 (Interspeech, acoustic-configuration pre-training) cited in Related Work.
- **Device overlap:** settled from Instructions_V2.txt (names of all 26 playback devices and 25 recorders): none of ReMASC's playback devices or recorders is in 2017 V2. Stated in Sec. 5.1; removed from Limitations.
- **2021 PA genuine clips:** Sec. 7.2 states that the 2021 PA bona fide talker is a high-quality loudspeaker playing VCTK (Liu et al. 2023), which fits the 31–57% real-user rejection.
- **Table 11:** the text says that, at such different real-user rates, conditions are compared only within a detector; the distance/device ranges are no longer quoted.
- **Not changed:** the cascade SASV-EER (Round 7: an operating point, not an EER), W1 (a result), and "perfect-quality class excluded not evaluated" (stated).

Readability (prose numbers about 1,180 → 740):
- Table 2 (silence trimming) removed; its numbers are in Sec. 4.1 (4.9 → 12.4 in-domain, 34.5 / 34.3 on 2017 V2, matched 6.8 vs random 6.3).
- Table 7 (RLS variations) removed; Sec. 6.2 summarises it (halving or doubling changes < 1 pp except halved bass +3.1 n.s. and resonances +3.9*; worst case −2.7 ReMASC / +3.4 2021; wider significantly worse on both; measured headphones worse overall). The halved non-linearity's −0.7* is no longer quoted.
- Table 6: ± sd and confidence intervals removed (caption: sd 0.2–5.6 pp; * = 95% interval excludes zero); Δ to one decimal.
- Prose: paragraphs open with the finding; confidence intervals are kept only for ReMASC vs 2017 V2 train, the low-quality class, the spline controls, ReplayDF studio and the device-distance correlation; everything else is "significantly" / "not significantly". Sec. 3.3 half-width list replaced by "3.5–7.7 pp"; Sec. 4.3, 5.1, 5.2, 6.2, 7 and the Discussion are rewritten accordingly. No claim changed.

Audit: 8 unmatched prose numbers, all design constants or counts; 0 unmatched table cells. 12 pages (page 12 about half full), clean compile.
- Same day, after Round 13: Table 8 cut to the playback-device rows and made one column wide. The environment and recorder rows are dropped; group codes are in the caption; the canteen (45–59%) is now in the text. Table 11 lost its ReMASC environment rows. The two per-device tables were not merged, because one reports EER and the other acceptance. 11 pages.

## Round 14 (2026-11-24): one thesis, same-model qualification, pipeline figure

- **Thesis:** the abstract, introduction, contributions and conclusion now lead with one account: detectors learn the playback-device colouring of their training replays. "What transfers" and "what gets through" are presented as consistent with it, and RLS as the test of it. The wording is "consistent with" / "fits", never "explains", because the device-distance correlation is not significant.
- **Same model:** "better than 2017 V2 training" is now qualified as "for the same model" in the abstract, contributions, the Sec. 5.1 heading, Sec. 6.2 and the conclusion. Sec. 5.1 names the in-domain CQCC-GMM at 13.98%, below every detector trained on another corpus.
- **Abstract:** 187 words, four numbers (73–91; 34.8 vs 35.2; 14.2 vs 15.2; 16.2 pp). The TTS-speaker point is added without numbers. The conclusion has no numbers.
- **Contributions reordered:** what transfers; RLS as a test; what gets through.
- **New Fig. 1 (TikZ):** (a) the RLS chain; (b) the ASV → CM cascade with both threshold sources. Referenced in the introduction.
- 12 pages (page 12 about two-thirds full), clean compile.
- Same day, after Round 14: the abstract, introduction and conclusion now state where the account stops. RLS fails on ReMASC Eval and real 2021 PA, also with its ranges widened towards ReMASC's devices, so on those corpora simulated colouring alone does not reproduce what real-replay training learns. The abstract's shape claim is scoped with "there" (2017 V2). Abstract 197 words. Queued revision4/run_bc.sh: 2019 PA without the perfect-quality class (B + C), 3 seeds.

## Round 15 (2026-11-27): supervisor's feedback (contributions, full sentences, present tense, table references)

- **Introduction:** the second paragraph now states the problem (2019 PA-trained detectors fail on real corpora; what is learned, what transfers, what gets through). The introduction ends with a **Problem statement** paragraph, a **Key contributions** list that says what each contribution does ("We propose RLS, ...", "We show ...", "We evaluate ..."), and a paper-organisation paragraph. The contributions are reordered: RLS; the test of the colouring account (spline control, where RLS fails); what transfers; what gets through.
- **Full sentences:** colon-chained and fragment sentences are rewritten as complete sentences throughout, in particular in the abstract and Related Work (e.g. "ASVspoof 2017 V2 contains RedDots speech that is re-recorded ...", "In contrast to these methods, RLS ...").
- **Present tense:** "we propose", "we train", "reaches", "are fixed", "is not evaluated", etc. throughout, including the captions and Limitations.
- **Table references:** results paragraphs open with "It can be seen from Table X that ..." or "Table X shows that ...". The bold run-in finding sentences in Sec. 5–6 are replaced by short bold labels followed by full sentences.
- No number or claim changed. One softening: "these detectors respond to the colouring ..." in Sec. 7 is now "which suggests that ...".
- Abstract 199 words. 12 pages, clean compile. Audit: 8 unmatched prose numbers (design constants), 0 unmatched table cells.
