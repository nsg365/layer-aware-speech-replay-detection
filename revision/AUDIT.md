# Step 0 audit (no training)

Written 2026-11-14 from the git history, logs, result JSONs and score files in this repository. Every
statement below cites its source. Where earlier statements and the record disagreed, the record is
used and the disagreement is listed in section 0.

## 0. Where the record contradicts the paper or what I said earlier

| # | Paper / my earlier statement | Record | Source |
|---|---|---|---|
| 1 | Paper, Models: main model trained for "10 epochs" | True for 2019 PA and ReMASC Core; **false for 2017 V2 train: 30 epochs** | `outputs/logs/ecapa_train_speechbrain_single_L0-4_trim40_train2017_frac1.0{,_seed1,_seed2}.log` (Epoch 30, 47 batches/epoch) |
| 2 | Table 8 row "Smartphone / tablet (10 devices)" | 9 of these recorders occur in 2017 V2 Eval (R02 does not) | `protocol_V2/ASVspoof2017_V2_eval.trl.txt` |
| 3 | Table 8 lists codes P01, P02, P06, E04, E05 | **None of them occurs in 2017 V2 Eval** | same protocol, column 5/6 |
| 4 | Paper: "55 runs in total" for the diversity ablation | Correct (27 + 14 + 14), but the recorder and environment sweeps contain 14 subsets, not all 15: pair {1,2} was dropped by the planner's fixed random choice | section e5 |
| 5 | Earlier statement that the RLS ranges were chosen during implementation | The ranges were specified in `docs/revision_plan.md` (then `CLAUDE_CODE_PLAN.md`) Phase 3.1 and implemented verbatim; implementation details not in the plan were chosen in code | section a |

## a. RLS: how the configuration was chosen, and every RLS run

**Verdict: no RLS parameter, epoch count or selection rule was chosen or changed after seeing any RLS
result on any test set.** There is one caveat about indirect knowledge, at the end of this section.

Timeline (git, `--date=iso`, IST):

| Time | Event | Source |
|---|---|---|
| 2026-11-10 23:47 | revision plan (`docs/revision_plan.md`) last modified (untracked at the time, so git cannot show earlier versions) | `stat` |
| 2026-11-13 14:11 | `augment/rls.py`, `run_rls.sh` (steps timing, A–E, `EPOCHS_SIM=30`, `--select_last` for B–D) committed | commit `50b0ece` |
| 2026-11-13 14:16 | timing run: speed only, no evaluation | `outputs/logs/rls_timing.out` |
| 2026-11-13 15:52 | first RLS results pushed: step B (the configuration reported as "Full RLS") | commit `6788daa` |
| 2026-11-13 15:54 | `run_rls.sh`: hop-only control added to step D (a new run, no existing setting changed) | commit `0136b14` |
| 2026-11-14 07:38 | `rls.py`: `model="rawboost"` option added; loudspeaker code untouched | commit `2f8319f` |

`git log -p` on `augment/rls.py` shows **one** version of every sampling range (commit `50b0ece`); the only
later change (`2f8319f`) adds the RawBoost branch.

Where each setting came from:

| Setting | Value | Origin |
|---|---|---|
| Bass roll-off | Butterworth high-pass, fc LogUniform(80, 500) Hz, order {2, 4} | plan 3.1, verbatim |
| Treble roll-off | low-pass, fc Uniform(4, 7.8) kHz, order {1, 2} | plan 3.1 ("mild order"); {1, 2} chosen in code |
| Resonances | 2–5 RBJ peaking, f0 LogUniform(200, 6000) Hz, gain U(−12, 12) dB, Q LogUniform(1, 5) | plan 3.1, verbatim |
| Non-linearity | tanh(gx)/tanh(g), g LogUniform(1, 10), or x + a2x² + a3x³ | plan 3.1; \|a2\|, \|a3\| < 0.3 and playback gain U(0.5, 1) chosen in code |
| Second hop | synthetic RIR (RT60 U(0.15, 0.7) s, DRR U(0, 12) dB, onset 2–5 ms, 0.5 s), mic EQ (high-pass 20–120 Hz, low-pass 6.5–7.9 kHz, peaks ±4 dB, Q 0.7–2), noise SNR U(20, 45) dB | plan: "RIR + random mic EQ + noise at SNR U(20, 45)"; plan suggested pyroomacoustics or a public RIR set, the code uses a synthetic RIR; all other numbers chosen in code |
| Control channel on any clip | p = 0.5 | plan requires the control; 0.5 chosen in code |
| RMS matching | every processed clip back to its input RMS | chosen in code |
| Epochs, simulation-only | 30, final epoch kept | `run_rls.sh` at `50b0ece`; comment: ~5,400 genuine + as many pseudo-replays per epoch (168 batches of 64, `rls_B.out`), so 30 epochs = 322,560 examples; final epoch because the training data contain no replay to select on |
| Epochs, RLS added (A, E) | 10, best epoch on the training corpus's held-out set | same as the non-RLS main model |

The test sets were scored once per run, after training: with `--select_last` the selection set (2019 PA
Dev) is also scored only at the final epoch (`train_ecapa.py` lines 615–632; `rls_B.out` shows one
"Final epoch" line per seed).

Every RLS-related configuration ever run (3 seeds each; source files in the last column):

| Step | Run name (seed 0) | Training data | Tested on | File |
|---|---|---|---|---|
| B | `ecapa_wavlm_L0-4_c512_trim40_rlsonly` | 2019 PA genuine + RLS, 30 ep, last | 2019 PA Dev, 2017 V2 Eval, ReMASC Eval, 2021 hidden trim/notrim | `outputs/rls_results.json` |
| D | `..._rlsonly_hop`, `_lin`, `_non`, `_linnon` | as B, subsets of components | same | same |
| A | `..._rlsadd` | 2019 PA + RLS, 10 ep, best on 2019 PA Dev | same | same |
| E | `trainremasc_..._rlsadd` | ReMASC Core + RLS, 10 ep, best on held-out Core speakers | same + ReMASC Core held-out | same |
| C | `..._rlsonly_K{1,2,4,8,16,64,256}` | as B, K fixed loudspeakers | same as B | same |
| F | `trainremasc_..._rlsonly` | ReMASC Core genuine + RLS, 30 ep, last | same + ReMASC Core held-out | `outputs/rls_results_f.json` |
| G | `..._rlsonly_rawboost` | as B, RawBoost alg. 1 instead of the loudspeaker | same as B | `outputs/rls_results_g.json` |
| G | `..._rawboostaug` | 2019 PA, RawBoost alg. 1 on every clip, 10 ep, best on 2019 PA Dev | same | same |
| G | `ecapa_wavlm_L0-4_c512_trim40`, `trainremasc_ecapa_wavlm_L0-4_c512_trim40` | references without RLS, same implementation | same | same |

The reported "Full RLS" is the first and only full configuration ever trained. No variant was tried and
discarded.

**Caveat (indirect knowledge of 2017 V2 Eval).** The hypothesis behind RLS, that loudspeaker colouring is
what transfers, came from analyses scored on 2017 V2 Eval. Those analyses are the ReMASC playback-device
ablation and the playback-subset runs (Phase 0.4, `outputs/phase0/playback_subsets.json`). The plan's
ranges are generic loudspeaker ranges and were not fitted to 2017 devices; no run selected them. But the
design is not blind to 2017 V2 Eval in the sense a fully pre-registered protocol would be. The paper
should say this. P1 (a selection protocol using no test data, plus the sensitivity sweep) is still useful
as a robustness check, but it is not needed to undo any tuning.

## b. Training examples seen by the main ECAPA model

Batch 64 with `drop_last`; batches per epoch read from the tqdm lines of each log.

| Training corpus | Clips | Epochs | Batches/epoch | Examples seen | Best epoch (seeds 0, 1, 2) | Source |
|---|---|---|---|---|---|---|
| 2019 PA train | 54,000 | 10 | 843 | 539,520 | (selected on 2019 PA Dev) | `ecapa_train_speechbrain_single_L0-4_trim40.log` |
| ReMASC Core (32 speakers) | 18,708 | 10 | 292 | 186,880 | (selected on held-out Core speakers) | `ecapa_train_speechbrain_single_L0-4_trim40_trainremasc_frac1.0.log` |
| **2017 V2 train** | 3,014 | **30** | 47 | **90,240** | 7, 4, 11 (on 2017 V2 Dev) | `..._train2017_frac1.0{,_seed1,_seed2}.log` |
| RLS simulation only (B) | 5,400 + 5,400 | 30 | 168 | 322,560 | final | `rls_B.out` |
| Baselines (AASIST, LCNN), 2017 V2 train | 3,014 | 120 | 125 (batch 24) | 360,000 | | `baselines_aasist.out` ("Epochs: 120 (125 steps each, 15000 in total)") |

So the paper's "10 epochs" is wrong for the 2017-trained main model: it ran 30 epochs and saw 90,240
examples, a quarter of the baselines' 360,000. The best epochs (4–11) were well inside the 30, which
suggests training longer would not change the selected model much. That is an inference, not a
measurement; P5 would measure it.

The paper's 21.54 ± 2.42% for this model is the mean of the **log-odds re-scoring** (`ecapa_logit.json`:
22.49, 18.80, 23.34). The training-time numbers (23.18, 21.73, 24.64 in `ecapa_2017_results.json`) were
computed on probabilities. The difference is explained in `run_phase0_server.sh` (lines 10–12): these
models give many clips a probability of exactly 1.0, so the EER on probabilities is computed on tied
scores. For the ReMASC models both ways agree (15.41/14.85/15.33). Training logs still print "ECAPA
trained on 2017 train 23.18%" as a reference line; the paper uses the log-odds value consistently.

## c. ASVspoof 2021 PA hidden subsets

**Labels.** The official eval-package README
(https://github.com/asvspoof-challenge/2021/blob/main/eval-package/README.md, fetched again 2026-11-14)
says: "`notrim hidden`: hidden subset 1 that contains simulated trials without trimming" and "`trim
hidden`: hidden subset 2 that contains real-replayed but trimmed trials". Confirmed.

**Counts**, from `keys/PA/CM/trial_metadata.txt` (hidden rows copied to
`outputs/meta/pa2021_hidden_meta.txt` by `run_sasv_more.sh`):

| Subset | bona fide | spoof | speakers |
|---|---|---|---|
| hidden, trim (real) | 9,045 | 58,320 | 67 |
| hidden, notrim (simulated) | 9,045 | 58,320 | 67 |

Both match the paper. The two subsets also have **identical trial designs**: the multiset of (speaker, ASV
room, ASV mic, talker distance, attacker room, attacker mic, replay device, attacker distance, key) has the
same hash for both, and no trial ID is shared. So each is one realisation, simulated or real, of the same
design.

**Why the 2019 PA model fails on the simulated subset (≈48%) while the ReMASC model gets ≈24%.** The
record does not establish the cause. It does constrain it. Source:
`revision/audit/diag_2021_hidden.py` → `diag_2021_hidden.txt`; seed-0 models; each threshold is the EER
point on the model's own held-out data.

- 2019 PA model on the simulated subset: median log-odds −2.91 for genuine and −2.80 for replays. The two
  classes are not separated at all (EER on the subset 50.81%). Whether a **genuine** clip is accepted
  depends strongly on the ASV room it was recorded in: 21% (R9) to 93% (R5). Replay acceptance varies less
  (44–66%). The model responds to the room acoustics of the bona fide recording, not to replay.
- ReMASC model on the same subset: medians −2.73 (genuine) and −13.37 (replays); only 2.4% of replays
  pass its held-out threshold, and genuine acceptance hardly depends on the room (37–54%). Its errors are a
  calibration shift on genuine speech, not missed replays.

Interpretation: the "simulated" 2021 subset is not simulated the way 2019 PA is. A model that has learned
2019 PA's particular simulation reads 2021's rooms as replay evidence. The record cannot say what differs
between the two simulations; the ASVspoof 2021 overview paper (`liu2023asvspoof`) should be read on this
before the paper says anything about it. The current paper sentence "consistent with that subset's replays
being simulated rooms" (RLS section) goes beyond the evidence and should be removed or rephrased.

## d. Table 4 vs Table 6 ECAPA (ReMASC Core: 15.20 vs 16.64)

Both runs have identical arguments except the implementation (log headers: `ecapa_trainremasc.out` and
`rls_G.out`): layers 0–4, 512 channels, trim 40 dB, `max_len` 64,000, batch 64, lr 1e-3, 10 epochs,
selection on held-out ReMASC Core speakers.

| | Table 4 (`ecapa_sb_*`) | Table 6 (`ecapa_*`, RLS rows) |
|---|---|---|
| `--backend` | `speechbrain`: `speechbrain.lobes.models.ECAPA_TDNN(768, channels=[512]*4+[1536], lin_neurons=192)` | `ours`: `ECAPATDNN` in `models/ecapa.py` |
| Trainable parameters | 7.96M | 8.74M |
| Our implementation | | conv(k=5) + 3 SE-Res2 blocks (k=3, dilation 2/3/4, scale 8, SE bottleneck 128), MFA 1536, attentive statistics pooling with 256 attention channels, BN, FC 192, BN on the embedding |

SpeechBrain's constructor defaults (`revision/audit/server_checks.txt`): channels [512, 512, 512, 512,
1536], kernel sizes [5, 3, 3, 3, 1], dilations [1, 2, 3, 4, 1], res2net_scale 8, se_channels 128,
global_context True, **attention_channels 128**. Ours uses the same values except **256 attention
channels**. That difference alone adds (4608·256 + 256 + 256·1536 + 1536) − (4608·128 + 128 + 128·1536 +
1536) = 786,560 weights to the pooling attention, matching the observed 0.78M difference. Internal
details not exposed in the signature (padding mode, normalisation order, whether the embedding is
batch-normalised; ours is) were not checked. Across 3 seeds, Table 6's
references differ from Table 4's by −0.11 pp (2019 PA on 2017 V2 Eval: 34.21 vs 34.32) and +1.44 pp (ReMASC
Core: 16.64 vs 15.20).

## e. Other confirmations

1. **ReMASC channel and sample rate.** `codebase_wavelm/scripts/prepare_remasc.py` keeps channel 0
   (`--channel 0`) of each recording and resamples to 16 kHz with `resample_poly`. Its log
   (`outputs/logs/prepare_remasc.out`): "Source channel counts seen: {6: 10100, 2: 8346, 7: 10676, 4:
   10664} | source sample rates: [16000, 44100]"; 23,506 Core and 16,280 Eval files. ReMASC's own tool
   (`../ReMASC/uniform_sample_rate.py`) says the 16 kHz files are recorder 4 (Amlogic A113X1) and the
   rest are 44.1 kHz. Our log does not record which recorder has which channel count.
2. **TTS in ReMASC Core.** Speaker 0 (the TTS speaker) does not occur in Core: 40 Core speakers, ids 2–50
   (`outputs/phase0/remasc_composition.json`); in Eval it has 0 genuine and 8,856 replayed clips. But
   ReMASC's meta.csv column 6 ("Source Recorder ID … 3 = TTS", `../ReMASC/readme.txt`) can mark a replay
   as TTS-sourced independently of the speaker id, and `remasc_composition.json` does not count column 6.
   **Verified: no TTS-sourced replay in Core.** Column 6 of the 17,175 Core replays: 9,970 DR-05 (1),
   7,205 iPod (2), none TTS (3) (`revision/audit/server_checks.txt`). The total matches the paper.
3. **Mean teacher unlabelled data.** 2017 V2 train + dev, never Eval: "unlabeled 2017 V2: 4724"
   (3,014 + 1,710) in `outputs/logs/mean_teacher_cons10.log`; `run_mean_teacher.sh` lines 6–8.
4. **Four playback devices in the ablation.** The vehicle speaker (id 5) exists only in the vehicle
   environment, so subsets containing it would also restrict the environment; the sweep used
   `IDS=1,2,3,4` (`run_remasc_ablation.sh` lines 26–27, `remasc_ablation_plan.py` lines 13–14). The paper
   should say "four of the five playback devices" and why.
5. **The 55 diversity runs** (`outputs/ecapa_remasc_ablation.json`, run tags):
   - Playback, 1,300 clips/class, 27 runs: subsets 1, 2, 3, 4, 13, 14, 23, 24, 34, 123, 124, 134, 234,
     1234 (seed 0, from the planner); 12 with seeds 0–2 (added on purpose: ATH headphones + iPod, no Sony);
     1, 2, 3, 4, 1234 with seeds 1–2.
   - Recorder, 850/class, 14 runs (seed 0): 1, 2, 3, 4, 13, 14, 23, 24, 34, 123, 124, 134, 234, 1234.
   - Environment, 500/class, 14 runs (seed 0): the same 14 subsets.
   - The planner keeps at most 5 subsets per size (`--max_combos 5`) with a fixed random choice, and there
     are 6 pairs, so one pair was dropped per axis; it was {1,2} each time (`remasc_abl_recorder.out`,
     `remasc_abl_env.out` "subsets:" lines).
   - Not counted in the 55: the size-matched runs `_n1507` (3 seeds).
6. **Table 8 codes vs 2017 V2 Eval.** Eval contains playback P03–P05 and P07–P26; environments E01–E03 and
   E06–E26; recorders R01 and R03–R25. Codes listed in Table 8 that do not occur: **P01, P02, P06, E04,
   E05**, and R02 within "Smartphone / tablet (10 devices)", which is 9 devices in Eval. The numbers in the
   table are unaffected (grouping is by code), but the code lists and the device count are wrong.
7. **"Layer 0 only" (Section 4.2).** Source: `outputs/ecapa_results.json`, run `ecapa_sb_wavlm_L0-0_c512`
   (untrimmed, 2019 PA, **one seed**): 2019 PA Dev 5.26%, 2017 V2 Eval 34.98%. It appears in the text but
   in no table. Layers 0–12 (one seed): 4.96 / 33.04, which is in Table 3. The untrimmed baseline (3 seeds)
   is 4.85 ± 0.09 / 34.47 ± 1.69. "No difference beyond seed variation" rests on single runs.

## Implications for Step 1–2

- **P1 is not required to undo tuning** (none happened). It remains a robustness check (sensitivity sweep);
  the paper needs a sentence on the indirect-knowledge caveat above.
- **P5 becomes more important:** the in-domain 2017 model saw 90,240 examples, against 360,000 for the
  baselines and 322,560 for RLS-only. The comparison "RLS 15.4% vs 2017 V2 train 21.5%" is not
  budget-matched.
- The 2021 "simulated" subset should not be described as similar to 2019 PA's simulation (section c).
- The two server checks (d, e2) are done; see `revision/audit/server_checks.txt`.
