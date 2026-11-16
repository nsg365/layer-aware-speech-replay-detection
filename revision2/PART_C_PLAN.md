# Review round 2, Part C: a blind test for RLS — plan (nothing run; 2026-11-16)

Protocol for every option: the existing 2019 PA, 2017 V2 train, ReMASC Core and RLS detectors (SpeechBrain ECAPA
for the first three, our ECAPA for RLS; 3 seeds each, the 12 checkpoints of Table 6), scored once with
`eval_ecapa.py --logits`; no retraining, no selection, no threshold set on the new data. Reported: EER per detector
(mean ± sd, cluster bootstrap over speakers for differences), min t-DCF with the held-out-ReMASC ASV threshold
where ASV trials can be built, cascade acceptance at the P3 / B2 thresholds fixed on 2017 V2 Dev, and a per-device
breakdown where metadata exist. The result goes in the paper whatever it is.

## What was checked

| Candidate | What it is | Obtainable? | Looked at before? |
|---|---|---|---|
| **ASVspoof 2019 PA real replays** | 540 bona fide + 2,160 real replays, 26 speakers, 33 rooms at 3 sites, devices of quality B/C (Nautsch et al. 2021, Sec. VI); the 2019 "hidden track", excluded from ranking | **Not in the public release.** The DataShare record (10283/3336) has only LA.zip, PA.zip and docs; its README lists PA train/dev/eval and protocols only, no real-replay directory or protocol. The real data were never distributed as far as the record shows. | never |
| **ReplayDF, bona fide only** | M-AILABS audiobook speech replayed through 109 loudspeaker–microphone setups, 6 languages; `wav/<UID>/benign/` with a `meta.csv` per setup, sine sweep and RIR per setup (`aux/`) | **Yes:** Hugging Face `mueller91/ReplayDF`, git-lfs clone, no gating; 23.9 GB, 53,130 files (bona fide + spoof); licence CC BY-NC 4.0 (card tag; the card text says BY-NC-SA). The un-replayed M-AILABS originals are **not included** and come from M-AILABS itself (free). | never |
| ASVspoof 2021 PA, full evaluation set | 94,068 bona fide + 627,264 real replays, 67 speakers, 9 rooms × 3 mics × 6 distances; full metadata; ODC-By | already on the server (download script fetched the whole eval set); never scored | partly: the hidden *trim* subset is drawn from these recordings at distance D4 |

## Recommendation: C1 = ReplayDF bona fide replays, with the 2021 PA full set as a labelled second test

**C1a. ReplayDF (blind).** Genuine class: the M-AILABS originals of the replayed bona fide clips (the same
utterances before replay); replay class: `benign/` recordings of all 109 setups. This is exactly the replay
detection task, on devices, rooms, microphones, languages and speech none of our detectors or analyses have seen.
Breakdown per setup from `meta.csv` (and per loudspeaker/microphone type if the metadata name them); cluster
bootstrap over setups. Caveats to state: audiobook studio speech as the genuine class (a domain shift that affects
all four detectors alike); non-English material; the TTS half of ReplayDF is not used.
- Data: clone only `wav/*/benign`, `wav/*/meta.csv` and `aux/*` (git-lfs sparse; roughly half of 23.9 GB), plus
  the matching M-AILABS originals (sizes known after the clone; expected a few GB). Both outside the repo.
- GPU: scoring at the P3 rate (about 10,800 clips/min per 4-layer checkpoint): ~26,000 benign clips + their
  originals ≈ 52,000 clips × 12 checkpoints ≈ **1.0 GPU h** (est.); plus audio conversion to 16 kHz on CPU.
- Licence: CC BY-NC 4.0 permits this academic use with attribution; the paper cites Müller et al. 2025.

**C1b. ASVspoof 2021 PA full evaluation set (partly blind).** Already on the server, full metadata, real replays
at six talker-to-ASV distances of which five are unseen. Not fully blind: the hidden-trim subset we used is a
trimmed draw from these recordings at D4, so D4 rows would be reported separately. Scoring all 721,332 clips is
≈ 12 checkpoints × 67 min ≈ **13 GPU h**; a fixed random 10 % stratified by (label, distance), drawn with a logged
seed before scoring, is **≈ 1.3 GPU h** and gives ≥ 1,500 bona fide per distance. Proposed: the 10 % draw.

**Not proposed:** the 2019 PA real replays (not available); ReplayDF's spoof half (deepfake detection, out of scope).

## Steps, in order (after approval)
1. User: `ls ~/nihar_sagar/ASVspoof2019_PA/PA` to confirm there is no `*real*` directory in our copy either.
2. Clone ReplayDF (benign + meta + aux) and M-AILABS originals on the server; log sizes, commit of the HF repo,
   and the mapping original → replay in `revision2/c1/`.
3. Convert to 16 kHz mono; build protocol files; score the 12 checkpoints; push.
4. Local analysis: EER, bootstrap over setups, per-setup/per-device tables, cascade at the Dev-90 % thresholds
   (ASV trials per M-AILABS speaker as for 2017 V2 if ≥ 10 genuine clips per speaker).
5. Same for the 2021 PA 10 % draw.
Total GPU ≈ 2.3 h (est.), under the 1-hour-per-run threshold per checkpoint but above it in sum, hence this plan.
