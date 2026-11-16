# Step 2 plan: new experiments (for approval; nothing has been run)

**Timings.** Measured from the logs. Each run was alone on the GPU unless noted.

| Run type | Time per seed | Source |
|---|---|---|
| RLS-only, 30 epochs | ≈ 18 min | `rls_B.out`, `rls_D.out` start times |
| ECAPA on 2019 PA, 10 epochs | ≈ 33 min | `rls_G.out` |
| ECAPA on ReMASC Core, 10 epochs | ≈ 14 min | `rls_G.out` |
| ReMASC Core + RLS | ≈ 30 min | `rls_E.out`, shared GPU |

**Estimates.** Everything else is estimated from these and marked "est.". Two jobs fit on the GPU at
once (about 4 GB each). Running two together has cost about 1.3–1.6× per job (`rls_C.out` while F ran),
so wall-clock time is about 0.6–0.75 × the sum of the GPU hours.

**Rules for every item.**
- 3 seeds per configuration.
- Outputs go to `revision/<task>/` and every run is logged in `revision/RUNLOG.md`.
- No selection on 2017 V2 Eval, ReMASC Eval or 2021 PA. Every result is reported whatever its
  direction.

## Recommended order

Ordered by how much each item affects claims that Step 0 and Step 1 found at risk.

| # | Item | Why now | Configs × seeds | GPU h |
|---|---|---|---|---|
| 1 | **P3** fixed-threshold cascade | Tables 8–9 set thresholds on test data (Step 1c); the main per-attack result must change | inference only | ≈ 0.5 (est.) |
| 2 | **P5** matched-budget in-domain 2017 model | 2017 model saw 90k examples vs 360k (Step 0b); "RLS vs in-domain" is not significant either way (Step 1a) | 2 × 3 | ≈ 2 (est.) |
| 3 | **P2** RLS sub-components | Says which part of the response carries the cue; directly relevant to Step 1g (ReMASC shows no bass roll-off) | 5 × 3 | ≈ 4.5 |
| 4 | **P6** silence equalisation on 2019 PA | The shortcut claim must follow this result | 1 × 3 (+ code) | ≈ 1.7 |
| 5 | **P1** sensitivity sweep (no re-selection needed: Step 0a found no tuning) | Robustness of the RLS result to its ranges | 8 × 3 | ≈ 7.2 |
| 6 | **P4** small vs large loudspeaker ranges | Which 2017 device groups each covers | 2 × 3 | ≈ 1.8 |
| 7 | **P7** layer ablation under ReMASC and RLS | "Layer 0 / 0–12 make no difference" rests on single untrimmed runs | 4 × 3 | ≈ 4.5 (est.) |
| 8 | **P8** single-seed rows to 3 seeds | Table 3 rows and 40 single-seed device subsets | ≈ 64 runs | ≈ 8 (est.) |
| 9 | **P9** wider ranges (only if time allows) | Could improve ReMASC Eval / real 2021 PA | 2 × 3 | ≈ 1.8 |

**Totals.** Items 1–6: about 18 GPU h, roughly 12–14 h wall-clock with two jobs at a time. All items:
about 32 GPU h.

## Details

### P3: fixed-threshold cascade (no training; ≈ 0.5 GPU h est.)

**Two CM thresholds per detector, both fixed without test data.**
1. **Held-out genuine plus RLS replays.** The EER point on 2019 PA Dev genuine clips plus one RLS
   pseudo-replay of each.
   - Pseudo-replays are generated with a fixed seed, different from every training seed.
   - This is available for every detector, including those trained without any real replay.
2. **2017 V2 Dev.** The EER point on 2017 V2 Dev, genuine against replayed.

**Reported for each test set:** replays accepted, targets accepted, non-targets accepted, and the
cascade's operating point (see Step 1c), for the four detectors of Table 8.

**Server work needed:**
- score 2017 V2 Dev with the RLS-trained models (the other models already have 2017 Dev scores);
- score the pseudo-replay calibration set with all four models.

**Code:** a scoring script reusing `eval_ecapa.py`, plus a `sasv_per_attack.py --thresholds_from` option.

### P5: matched-budget in-domain reference (≈ 2 GPU h est.)

- Main model on 2017 V2 train at the baselines' budget: 360,000 examples, i.e. 120 epochs of 47
  batches. Selection on 2017 V2 Dev, scored every 4 epochs.
- Same budget on 2017 V2 train+dev. With no held-out 2017 data left, the final epoch is kept, as for
  RLS-only.
- Estimate: 120 × 47 = 5,640 steps, against 5,040 for RLS-only, plus 30 Dev scorings, so ≈ 25–30 min
  per seed.

### P2: RLS sub-component ablation, simulation only (≈ 4.5 GPU h)

Five configurations, each as step B (30 epochs, final epoch, same control channel):
1. bass roll-off only;
2. treble roll-off only;
3. resonances only;
4. bass + treble;
5. control: a plain random-cut-off first-order high-pass, cut-off LogUniform(80, 500) Hz, with no
   loudspeaker shape.

**Code:** split the `linear` part of `augment/rls.py` into `bass`, `treble`, `peaks`, and add a
`highpass` control, all in new `--rls_parts` values. Existing behaviour stays unchanged, and this is
checked by reproducing a step B batch bit-for-bit.

### P6: silence equalisation on 2019 PA (≈ 1.7 GPU h, plus code)

**Protocol changed 2026-11-14, before any P6 run or result.** The first version padded each clip with
its own edge noise until the per-class silence distributions matched. That was dropped. In 2019 PA the
replays have the longer trailing silence, so genuine clips would receive most of the padding, and the
padding itself would become a new genuine-predicting cue.

**New protocol** (`revision/p6/silence_subsets.py`; no audio is modified):
- **Silence-matched subset.** Leading and trailing silence are measured exactly as the 40 dB trim
  would cut them. Within each 2019 PA environment, clips are binned by (leading, trailing) silence in
  0.1 s bins, with values over 1.5 s pooled. Every bin keeps equal numbers of genuine and replayed clips,
  for train and dev separately (seed 0).
- **Control.** A random subset with the same number of clips per class and environment, ignoring
  silence. This separates the effect of matching from the effect of having less data.
- **Training.** SpeechBrain ECAPA (as Table 3), **untrimmed**, 10 epochs, selection on the matched
  (resp. random) dev subset, 3 seeds each.
- **Evaluation.** The matched/random dev subset, the full 2019 PA Dev, 2017 V2 Eval, ReMASC Eval and
  2021 PA.
- **Compared with:** the untrimmed (3 seeds) and trimmed (5 seeds) baselines.
- **GPU estimate.** 6 runs on smaller training sets, ≈ 2–3 h.

### P1: sensitivity sweep (≈ 7.2 GPU h)

- One range at a time, around its centre on the log scale, halved and doubled: bass cut-off range,
  treble cut-off range, resonance gain range, non-linearity strength range. That gives 8 configurations
  × 3 seeds.
- **Selection rule:** none. The sweep is reported as sensitivity; the main configuration stays as it
  was fixed before any result (Step 0a).
- If you want a selection protocol anyway, the honest one is to pick on 2017 V2 Dev. It would be run
  and reported separately.

### P4: small vs large loudspeaker ranges (≈ 1.8 GPU h)

Ranges are fixed from typical device physics before any run:
- **Small-speaker-like:** bass cut-off LogUniform(250, 600) Hz, resonances gain ±12 dB, Q 2–6.
- **Large-speaker-like:** bass cut-off LogUniform(40, 120) Hz, resonances ±4 dB, Q 0.7–2.

Evaluated per Table 8 device group, at the fixed thresholds from P3.

### P7: layer ablation (≈ 4.5 GPU h est.)

- Layers 0–12 and layer 0 alone, each trained on ReMASC Core and with RLS-only.
- Layers 0–12 costs about 2× in WavLM time.

### P8: seeds (≈ 8 GPU h est.)

- Table 3: layers 0–12 untrimmed, and bi-resolution LCNN + WSSL, 2 more seeds each (4 runs ≈ 2.2 h).
- Device ablation: the 10 single-seed playback subsets and the 28 recorder/environment subsets, 2 more
  seeds each (≈ 76 small runs, about 5 min each est., ≈ 6 h).
- The two pairs the planner dropped ({1,2} for recorders and environments) are added with 3 seeds.

### P9: wider ranges (≈ 1.8 GPU h)

Bass cut-off down to 40 Hz, treble rise allowed (+10 dB above 3 kHz, as Step 1g suggests for
headphones), and a far-field second hop. Ranges are fixed before running.

**Leakage caveat:** Step 1g looked at ReMASC *Core* spectra, not ReMASC Eval, but it is still knowledge
of the ReMASC devices. So a P9 result on ReMASC Eval is no longer blind and must be reported as such.

## Decision needed

1. **Approve items 1–6** (about 18 GPU h). I would start with P3 and P5 together, then P2, P6, P1 and P4.
2. **P7–P9:** only after seeing items 1–6, given the 29 Nov deadline.

## Added 2026-11-15: P10-P12 (replay only; approved in principle, each run after its estimate)

The user chose to stay with replay detection and not move to replayed deepfakes before the deadline.
Order: P10 (cheap analysis) -> P11 (needs measurement data) -> P12 (code first; runs only if the GPU is
free by about 22 Nov, otherwise it is the IJCNN addition). Two jobs at a time on the GPU, no more.

### P10: what WavLM layers encode about the loudspeaker (≈ 0.3-0.4 GPU h, inference only)

- 2019 PA Dev genuine clips (5,400), each as itself, as an RLS replay without the second hop and as a
  full RLS replay with the same loudspeaker; generator seed 777.
- Linear probes per hidden state 0-12 (mean + std pooling): ridge regression to the loudspeaker's
  log-magnitude in 24 bands and to its scalar parameters; logistic regression genuine vs replay.
  5-fold CV by clip. The genuine clip's features are the control (R2 should be about 0).
- **No selection on any test set; no training.** Script `revision/p10/probe_layers.py`.
- Reads as: which layers carry the bass cut-off, the treble cut-off, the peaks and the non-linearity,
  and whether the second hop hides them. Links the layer ablation (layers 0-4) to the RLS mechanism.

### P11: measured device responses in place of random ones (≈ 2.7 GPU h, est.)

- Sources checked 2026-11-15: AutoEq (github.com/jaakkopasanen/AutoEq; code MIT; measurement CSVs
  `frequency,raw` from 20 Hz, about 700 points; the oratory1990 set alone has 522 over-ear and 212
  in-ear headphones; **the repository states no licence for the measurement data itself**, which comes
  from third parties) and spinorama.org (loudspeaker measurements, **CC BY-NC-SA 4.0**; code GPL-3).
  Academic use with attribution is within CC BY-NC-SA; for AutoEq the measurements would be used, not
  redistributed, and the sources cited. **Download only after the user approves.**
- Method: a measured magnitude curve, resampled to the FFT grid and converted to a minimum-phase filter
  (existing `minimum_phase`), replaces the random linear part; non-linearity and second hop unchanged.
  Configurations, 3 seeds each: (a) headphones only, (b) loudspeakers only, (c) mixed 50/50.
- **Blindness:** headphones were chosen because of the 2017 V2 Eval failures (Table 8), so 2017 V2 Eval
  is not a blind test for P11. Its blind test sets are 2021 PA and ReMASC Eval. The paper must say so.
- Caveat: spinorama is mostly hi-fi loudspeakers; phone and smart-speaker sized devices are few.

### P12: worst-case loudspeakers, adversarial parameter search (≈ 2.5 GPU h est., + about a day of code)

- Checked 2026-11-15: `log_magnitude`, `minimum_phase`, `apply_response` and `apply_nonlinearity` are
  pure torch and differentiable in hp_fc, lp_fc, pk_f0/gain/q, nl_g, nl_a2, nl_a3 (hp_order, lp_order
  and the soft/poly flag are discrete and stay sampled). `RandomLoudspeakers.__call__` is under
  `no_grad`, so the adversarial path needs its own entry point.
- Method: per batch, sample loudspeakers as now, take k (2-3) gradient-ascent steps on the continuous
  parameters in log space to raise the detector's loss, clamp to the existing ranges, then train on the
  result. A 50/50 mix with ordinary RLS batches keeps the distribution covered. 3 seeds.
- Risks: parameters piling up at the range edges (reported: histogram of the found parameters); longer
  epochs (k extra forward/backward passes through the ECAPA, not through WavLM, per batch).

### P11 revised 2026-11-15 (after the user approved both sources; before any run)

- **spinorama dropped:** its raw loudspeaker measurements are in a private repository
  (`spinorama-org/measurements`); the public site has only plots and EQ files. Loudspeakers therefore stay
  parametric; P11 tests measured **headphones**, the device type that gets past every detector.
- **Bank:** AutoEq oratory1990 over-ear, one rig, `raw` curves as published (no target compensation),
  0 dB mean over 300-3400 Hz (`revision/p11/build_bank.py`). Fetched by the server into
  `~/nihar_sagar/external/` (outside the repository; used, not redistributed).
- **Excluded before any run:** every model of a test-corpus playback device: ATH-AD700X (ReMASC) and the six
  Beyerdynamic DT 770 variants (2017 V2 P05); the AKG K242HD (P26) is not in the source. 515 of 522 kept.
- **Configurations,** simulation only as RLS step B (30 epochs, final epoch), 3 seeds each:
  `meas1` (every pseudo-replay through a measured headphone) and `meas0.5` (half headphones, half parametric
  loudspeakers). Non-linearity, second hop and control channel unchanged.
- **Code:** `RandomLoudspeakers(measured_bank=..., p_measured=...)`, `--rls_bank`, `--rls_p_measured`;
  without a bank all existing configurations are bit-identical (checked on full, K=256, linear-only, bass and
  RawBoost).
- **Blindness:** 2021 PA is the only fully blind test set. 2017 V2 Eval is not blind (headphones were picked
  after its per-attack failures). ReMASC Eval is partly blind (its headphone model is excluded, but the
  device type was seen in the ReMASC Core response estimates, Step 1g).
- **GPU:** 6 runs × about 20 min alone ≈ 2 GPU h; longer while the other user's job shares the GPU.

### P1 and P4 code (2026-11-15, before any run)

- `augment/rls.py`: `DEFAULT_RANGES` (the original ranges), `sample_loudspeakers(..., ranges=)`,
  `RandomLoudspeakers(..., ranges=)`, `parse_ranges`; `train_ecapa.py --rls_ranges`. Without overrides the
  output is bit-identical (checked: full RLS, K=256, bass-only, measured-headphone mix).
- **P1** (`revision/p1/run_p1.sh`, 8 configurations × 3 seeds ≈ 8 GPU h): widths halved/doubled around the log
  centre as planned. One deviation, fixed now: the doubled treble range's upper end (10.9 kHz) is above Nyquist
  and is clipped to 7.9 kHz, so "treble doubled" is 2864.5–7900 Hz (wider downwards only). The non-linearity
  "strength" changes g and the polynomial bound together.
- **P4** (`revision/p4/run_p4.sh`, 2 × 3 ≈ 2 GPU h): ranges exactly as planned; other parameters unchanged.

### P12 code (2026-11-15, before any run)

- `RandomLoudspeakers.worst_case_replay` / `__call__(..., worst, loss_fn, steps, step_size)`; `WavLMEarlyLayers.forward_grad`
  (differentiable in the waveform, weights frozen); `train_ecapa.py --rls_worst/--rls_worst_steps/--rls_worst_step/--rls_worst_warmup`.
- Settings fixed now: share 0.5 of the pseudo-replays per batch, 2 signed-gradient steps of 0.1 in [0, 1] range
  coordinates, 3 warm-up epochs of plain RLS; parameters moved: bass/treble cut-off, resonance centre/gain/Q,
  non-linearity g, a2, a3 (orders, soft/poly and active resonances stay sampled); the second hop is applied once
  after the search; the detector is in eval mode during the search (no BatchNorm updates).
- Checks: without `--rls_worst` all six existing configurations are bit-identical; with zero steps the search
  reproduces plain RLS; on a stand-in detector the loss rises with every step (0.91 → 1.87 → 3.34).
- Run: `revision/p12/run_p12.sh`, 3 seeds, est. 2–3 GPU h alone.

### P7, P8, P9 (2026-11-16, user asked for all three; settings fixed before any run)

- **P7** (`revision/p7/run_p7.sh`, 12 runs, est. 4.5 GPU h): layers 0-12 and 0 alone × {ReMASC Core with SpeechBrain
  ECAPA as Table 4; RLS only with our ECAPA as Table 6} × 3 seeds; also scored on 2021 PA with score files.
- **P8** (`revision/p8/run_p8.sh a|b`): (a) seeds 1-2 of the untrimmed 2019 PA layers 0-12 and layer-0 runs and of
  the bi-resolution LCNN + WSSL (minimize) row, est. 3 h; (b) seeds 1-2 for the 37 single-seed ablation subsets
  and seeds 0-2 for the dropped recorder/environment pairs {1,2}, 80 runs with the unchanged ablation recipe,
  est. 6 h. Launchers changed only to write elsewhere (`ABL_OUT_JSON`, `BIRES_OUT_JSON`; defaults unchanged);
  runs already in outputs/ecapa_remasc_ablation.json are skipped.
- **P9** (`revision/p9/run_p9.sh`, 6 runs, est. 2 h): `wide` = bass cut-off 40-500 Hz + high shelf at 3 kHz with
  gain U(0, 10) dB; `wide_far` = wide + room RT60 0.3-1.0 s, DRR −6..6 dB for the second hop and the control
  channel alike. ReMASC Eval is not blind for P9 (Step 1g estimates); 2021 PA is.
- Code: `DEFAULT_RANGES` gains `treble_rise` (0 = off, not sampled), `hop_rt60`, `hop_drr`; `synthetic_rir` /
  `apply_channel` take the room ranges. All seven earlier configurations (full, K=256, bass-only, measured mix,
  pk_gain=24, RawBoost, worst-case) are bit-identical.
- Total ≈ 15.5 GPU h; about 9-10 h wall-clock on two slots (slot 1: P7 then P9; slot 2: P8a then P8b).
