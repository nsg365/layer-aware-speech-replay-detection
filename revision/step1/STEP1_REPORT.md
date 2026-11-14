# Step 1: re-analysis from existing scores (no training)

All numbers below come from the files in this folder, produced by the scripts named in each section
from `outputs/cm_scores_logit/`, `outputs/asv_trial_scores/` and `outputs/meta/`. The unweighted EER
code reproduces every stored EER exactly (checked on 20 run/test pairs before use).

## 1a. Cluster bootstrap: `paired_bootstrap.py` → `paired.md`, `paired.json`

**Method.**
- Resampling unit: speakers. On 2017 V2 Eval it is two-way: 24 speakers × 57 replay configurations.
- Other test sets: ReMASC Eval 11 speakers, 2021 PA 67 speakers.
- 1,000 resamples, shared by all systems on a test set, so the differences are paired.
- Seeds are pooled: within each resample, the EER is averaged over the seeds.

**Claims that do not survive at 95%** (paper wording → evidence):

| Claim in the paper | A − B (pp) | 95% CI | p |
|---|---|---|---|
| Size-matched ReMASC (3k) beats 2017 V2 train on 2017 V2 Eval ("not a matter of quantity") | −5.39 | [−11.53, +0.30] | 0.070 |
| The ReMASC advantage holds for AASIST (abstract, Table 4) | −6.64 | [−14.03, +0.64] | 0.068 |
| RLS-only beats in-domain 2017 V2 training (Sec. 6) | −6.13 | [−13.70, +1.08] | 0.108 |
| ReMASC + RLS gives the lowest 2017 V2 Eval error (contributions, Sec. 6) | −2.71 vs ReMASC alone | [−5.68, +0.33] | 0.100 |
| RLS gains on ReMASC Eval (34.5 vs 37.6) | −3.08 vs 2019 PA | [−14.44, +4.73] | 0.524 |
| 2019 PA + RLS improves ReMASC Eval | −1.86 | [−5.18, +1.17] | 0.252 |

**Claims that survive:**
- ReMASC Core vs 2017 V2 train (ECAPA) on 2017 V2 Eval: −6.35, CI [−12.56, −1.08], p = 0.018. The
  paper's seed-0, clip-level interval [−8.3, −6.0] was far too narrow.
- ReMASC Core vs 2019 PA: significant on all four test sets.
- RLS-only vs 2019 PA: significant on 2017 V2 Eval (−18.80) and on both 2021 subsets.
- RLS-only vs ReMASC Core on 2017 V2 Eval: −1.22, CI [−5.55, +3.49]. The two are indistinguishable;
  "as good as" is supported, "slightly better" is not.
- RawBoost pseudo-replays vs RLS: worse on 2017 V2 Eval (+21.72) and ReMASC Eval (+17.36).
- 2019 PA + RLS vs 2019 PA: better on 2017 V2 Eval and on both 2021 subsets.
- The reversals for LCNN and GMM (ReMASC worse than 2017 V2 train) are significant.

**Null results the paper already states as nulls, confirmed:**
- hop-only control vs 2019 PA;
- linear only vs full RLS;
- RLS from ReMASC genuine clips vs from 2019 PA clips, on ReMASC Eval;
- K = 256 vs a new loudspeaker per clip.

**Significant in the unfavourable direction, already stated in the paper:** ReMASC + RLS is worse than
ReMASC alone on both 2021 subsets.

**Caveat on precision.** ReMASC Eval has 11 speaker clusters, so its intervals are wide.

## 1b. Min t-DCF: `tdcf_tables.py` → `tdcf.md`, `tdcf.json`

**Setup.**
- ASVspoof 2019 cost model.
- The ASV threshold is fixed on the held-out ReMASC Core speakers (0.356652) for every test set. The
  official convention takes the test set's own ASV EER point, which the revision rules exclude.

**Findings.**
- t-DCF ranks the systems as the EER does on 2017 V2 Eval: ReMASC Core 0.369, ECAPA on 2017 V2 train
  0.510, 2019 PA 0.928, RLS-only 0.413.
- Almost every system not trained on ReMASC has min t-DCF ≥ 0.92 on ReMASC Eval and the real 2021 PA
  subset, i.e. hardly better than no CM (1.0). The RLS-only detector is among them (0.969 and 0.967).
- Rows that look like gains in EER but are near 1.0 in t-DCF should not be described as useful
  detection.
- The 2019 PA Dev column of Table 6 is n/a for most rows: those runs used 2019 PA Dev for selection,
  so their scores on it were never saved.

## 1c. SASV-EER computation: `SASV_METRICS.md`

- **The code matches the paper's description.** Two problems were found:
  1. In a hard cascade, every CM-rejected trial gets the same score, so the "SASV-EER" is an operating
     point set by the CM threshold, not an equal-error rate. This affects the fixed-threshold paragraph.
  2. **Tables 8 and 9 set each CM threshold on the test set's own genuine trials** (10% rejected).
     Under the revision rules this is threshold setting on test data. The fixed-threshold version (P3)
     must become the main per-attack result.

## 1d. ReMASC Eval without the TTS speaker: `remasc_tts.py` → `remasc_tts.md`

- **5,306 of the 14,162 replays remain** after removing speaker 0 (2,118 genuine clips either way).
- Removing them lowers most EERs but **changes no ranking** in Table 4 or 6.
  - ECAPA ReMASC Core: 14.47 → 8.72.
  - ECAPA 2019 PA: 37.40 → 32.64.
  - RLS-only: 34.51 → 32.80, against the 2019 PA reference 37.58 → 34.50.
- Two rows get worse without TTS:
  - RLS from ReMASC genuine clips: 33.08 → 40.78;
  - the hop-only control: 40.81 → 46.07.
  So their apparent ReMASC Eval performance came partly from the TTS replays.

## 1e. Energy-band baselines: `server_audio_stats.py` → `server/audio_stats.json`

- Run on the server (commit in `server/audio_stats.log`).
- Each score is the clip's share of energy in a band, on 40 dB-trimmed audio.
- The sign is chosen on 2017 V2 Dev or on the held-out ReMASC Core speakers. The chosen sign was
  "higher share = genuine" in every case.

| Band | 2017 V2 Dev | 2017 V2 Eval | ReMASC held-out | ReMASC Eval | ReMASC Eval without TTS |
|---|---|---|---|---|---|
| Energy below 200 Hz | 38.59 | **36.68** | 45.88 | 52.18 | 52.41 |
| Energy below 300 Hz | 40.17 | 41.31 | 48.74 | 55.64 | 54.23 |
| Energy above 4 kHz | 43.97 | 52.84 | 46.72 | 53.26 | 50.94 |

- **On 2017 V2 Eval, bass energy alone gives 36.7% EER.** That is better than the 2019 PA-trained
  detectors (34–41% in Table 4, except AASIST 27.8%), but far from RLS (15.4%) or ReMASC (15.2%).
- **On ReMASC Eval no band is better than chance.** None of the detectors reduces to a band-energy
  rule.

## 1f. Device-ablation R², one point per subset: `device_r2.py` → `device_r2.md`

| Model | R² per run (paper, 27 points) | R² per subset (15 points) |
|---|---|---|
| Number of devices | 0.308 | 0.351 |
| Additive per-device | 0.675 | 0.613 |
| Any Sony kept | 0.798 | 0.860 |

- The claim holds and is slightly stronger per subset.
- Two caveats:
  1. 10 of the 15 subsets have one seed.
  2. One iPod-only seed has 60.95% EER on 2017 V2 Eval, i.e. inverted scores (`ecapa_remasc_ablation.json`).

## 1g. RLS loudspeaker responses: `rls_response_figure.py` → `rls_responses.{pdf,png}`

**What the figure shows.**
- 50 random RLS loudspeakers (seed 0), each normalised to 0 dB over 300–3400 Hz.
- Overlaid: estimated responses of the five ReMASC playback devices, from `server/audio_stats.json`.
- Each estimate is the replay-minus-genuine long-term spectrum within each (environment, recorder)
  cell of the 32 Core training speakers, averaged over 10 / 14 / 14 / 14 / 4 cells.

**Observation, an estimate rather than a measurement.**
- **Low frequencies.** No ReMASC device shows the bass roll-off that most RLS loudspeakers have. Below
  200 Hz the replays are level with or above the genuine clips: −2 to +10 dB, highest for the vehicle
  speaker and the headphones.
- **Treble.** Headphones and iPod rise by 5–10 dB above 3 kHz. The two Sony loudspeakers stay within a
  few dB of flat.
- **Interpretation.** The ReMASC replays do not look like the loudspeakers RLS simulates, which is
  consistent with RLS's weak ReMASC Eval result. These curves also contain everything else that differs
  between a replay and a genuine recording in ReMASC: the source recorder (DR-05 or iPod), the replay
  room and the noise floor. So they cannot separate the loudspeaker from the rest. No measured
  loudspeaker responses are available.

## Small discrepancies found on the way

- Several Table 4 means differ from the recomputed means by 0.01. Examples: ECAPA 2019 PA on ReMASC
  Eval 37.39 vs 37.40; AASIST 2017 train on 2017 27.56 vs 27.55; LCNN 2019 PA on 2021 trim 52.56 vs
  52.57; GMM 2019 PA on ReMASC 47.74 vs 47.73.
  - Probable cause: the paper averaged per-seed EERs that were already rounded.
  - Step 3 will use the recomputed values.
