# Review round 3, Step 0: plan (nothing run; 2026-11-19)

## Timing basis (from the record, not memory)
- **RLS-only ECAPA run, 30 epochs, 322,560 examples, our ECAPA**: `revision/p1/run_p1.log`. Alone on the GPU,
  treble_half seed 0 → seed 1: 22:37:45 → 22:56:02 = **18.3 min**, including scoring 2017 V2 Eval, ReMASC Eval and
  both 2021 PA hidden subsets. With P4 running beside it (and another user's job), P1 runs took **~35 min** each
  (19:05:50 → 19:41:19); P12 beside P1 ~52 min (RUNLOG). Two concurrent jobs therefore gave little or no throughput
  gain then, so concurrency is decided from `nvidia-smi` on the first run, as you asked.
- **Scoring rate**: C1a scored 39,558 clips × 12 checkpoints in 14.5 min ≈ 33k clips/min (ECAPA, 4 layers).
  ReplayDF ≈ 1.2 min per checkpoint; the two 2021 PA hidden subsets (134,730 clips) ≈ 4 min per checkpoint.
- **2019 PA ECAPA reference (our ECAPA)**: `outputs/logs/ecapa_timing.out`: 2.1 min training + 0.4 min Dev scoring
  per epoch of 54,000 clips.
- **AASIST, 360k examples**: `outputs/logs/baselines_aasist.out`: 2017 V2 runs 16:37 → 18:11 → 19:45 ≈ **94 min** each
  (incl. 2021 PA scoring). **LCNN, 360k**: `baselines_lcnn.out`: ≈ **50 min** each.
- **Single-device ReMASC runs**: 40 batches/epoch × 10 epochs (`outputs/logs/remasc_abl_playback.out`): a few minutes
  each including scoring.

## Queue, estimates and code

| # | Runs | GPU per run (est.) | GPU total (est.) | Code to write |
|---|---|---|---|---|
| E1 | 0 training; 13,398 new genuine clips × 15 checkpoints (4 detectors × 3 seeds + hop-only control × 3) | – | **~10 min** + ~5 min CPU | `revision3/e1/make_acoustic_genuine.py` (RLS second hop only, `apply` on each full-length original, one logged seed; also `sf.info` format/subtype counts of the originals), `run_e1.sh`, `e1_analysis.py` (new genuine scores + existing replay scores; EER, bootstrap over the 109 setups; applies the rule) |
| E2 | 9 (3 quality classes × 3 seeds) | ~37 min (540,000 examples = 25 epochs of 21,600 clips at 2.1 min/54k, + 25 Dev evaluations ~10 min, + 2017/ReMASC/ReplayDF ~2 min) | **~5.6 h** | `--train_attack_q A|B|C` filter in `build_splits` (keeps all genuine + replays whose ATTACK_ID ends in that letter; README: A perfect, B high, C low), `run_e2.sh`, `e2_analysis.py` |
| E3 | 3 (+ CPU analysis) | ~15 min (18.3 min minus 2021 PA, plus ReplayDF) | **~45 min** | `augment/rls.py`: deviation metric (mean \|log-spectral deviation\| from flat over 300–7000 Hz after 0 dB mean) and a new part `spline` (cubic spline in log-frequency, 6–10 random knots, rescaled to a deviation drawn from the RLS linear-response distribution, minimum phase via the existing `minimum_phase`); `revision3/e3/deviation.py` (a, 1,000 draws, logged seed, all simulation-only variants of Tables 6 and 7; c, the plot), `run_e3.sh`, `e3_analysis.py` |
| E4 | 8 (4 devices × seeds 1, 2) + CPU | ~5 min | **~40 min** + ~10 min CPU | `run_e4a.sh` (same settings as seed 0: SpeechBrain ECAPA, 1,300 per class, final epoch; checkpoints kept, 2017 V2 Eval scores saved); `revision3/e4/estimate_2017_groups.py` (server CPU, same estimator as `revision/step1/server_audio_stats.py`: replay minus genuine mean log-power spectrum per speaker × configuration cell, averaged within each Table 8 playback group); `e4_analysis.py` (per-group EER mean ± sd; RMS distance 100–7000 Hz on a log-frequency grid against the ReMASC device estimates in `revision/step1/server/audio_stats.json`; Spearman over 20 points with bootstrap CI) |
| E5 | 6 (AASIST × 3, LCNN × 3) | AASIST ~85 min, LCNN ~50–60 min | **~7 h** | RLS in `train_baseline.py`: AASIST applies `RandomLoudspeakers` to the batch on the GPU as `train_ecapa.py` does; the LCNN computes its CQT in CPU data workers, so RLS must run per clip inside the worker before the CQT (same function, fp32, per-worker seeded generator); `--rls only --select_last`, 30 epochs, `run_e5.sh` |
| E6 | no GPU | – | – | `revision3/e6/literature.md`, while runs train |

**Total ≈ 14.5 GPU h sequential** (E1 0.2, E2 5.6, E3 0.75, E4 0.7, E5 7.0). If `nvidia-smi` shows the GPU well
under 90 % on the first run, two streams in parallel:
- stream A: E1 → E2 (9) → AASIST seed 0
- stream B: E3 (3) → E4a (8) → LCNN (3) → AASIST seeds 1, 2

LCNN is CPU-bound (CQT in workers), so it pairs well with an ECAPA run. Wall time then ≈ 8–11 h, depending on how
much the two streams slow each other (1.9× in P1/P4).

## Decisions needed from you before "go"
1. **fp16 vs bf16.** The record says the frozen WavLM runs under **fp16** autocast (`train_ecapa.py:134`), not bf16,
   in every existing run, the Table 6 references included. RLS filtering is already fp32: it runs on the batch
   before the autocast block. Switching to bf16 now would make every new run differ from its reference row in one
   more way. **Proposed: keep fp16** for comparability and log it. If you want bf16, it applies to the new runs only
   and is stated in the paper.
2. **E2 selection set.** The reference selects on the full 2019 PA Dev (all quality classes). **Proposed: the same full
   Dev**, as instructed. The alternative is Dev restricted to the same class.
3. **E3b composition.** It is compared with "RLS linear response only" (17.17 %), which has *no* second-hop part on
   the pseudo-replays; the room/microphone channel goes on 50 % of *both* classes, as in every run. **Proposed: the
   spline filter replaces the linear response in exactly that setting** (no non-linearity, no extra hop on the
   replays), so the filter's shape is the only difference. "Same second hop" in your text could also mean adding
   the hop to the replays, which would make the control comparable to linear + hop instead; one of the two.
4. **E5 and 2021 PA.** If the AASIST/LCNN RLS rows go into Table 3, which has 2021 PA columns, they need 2021 PA
   scores (+ ~5 min ECAPA-equivalent per run; more for AASIST). **Proposed: score 2021 PA for E5.**
5. **E4a.** Seeds 1 and 2 of the four single-device detectors were trained before (Table 4 means use them), but their
   checkpoints are gone, and their stored EERs come from the old probability scoring. The retrained seeds will not
   reproduce them exactly (non-deterministic cuDNN). **Proposed:** E4 uses the three checkpoints that exist after
   the retraining. Table 4 is recomputed from them (log-odds) only if you want; otherwise it stays as recorded and
   the difference is logged.
6. **How the rules are read.** Each threshold (10 pp, 5 pp) is applied to the difference of seed means, with its
   bootstrap CI reported beside it. "Significant" means the 95 % CI excludes 0.

## E1 details fixed now
- Second hop = the RLS `hop` part as in training: synthetic RIR (T60 U(0.15, 0.7) s, DRR U(0, 12) dB), mild random
  microphone response, white noise at U(20, 45) dB SNR, RMS rescaled. One draw per original, generator seed
  20261119, applied to the full-length 16 kHz original; written outside the repo.
- Replays: the existing scores (`revision2/c1a/scores`, `scores_diag`), unchanged.
- M-AILABS format: `sf.info` container/subtype counts of the downloaded originals; plus the M-AILABS documentation
  on the source recordings (LibriVox audiobooks), checked and quoted, not assumed.
