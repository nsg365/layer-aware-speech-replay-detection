# Review round 2, Part A: fact checks (2026-11-16; no training, nothing run)

Sources checked today: the official ASVspoof 2021 eval-package README (github.com/asvspoof-challenge/2021,
eval-package/README.md), the ASVspoof 2021 overview (arXiv 2210.02437v3, PA sections), the ASVspoof 2019 database
paper (arXiv 1911.01601v4, PA section), our keys copy `outputs/meta/pa2021_hidden_meta.txt`, `revision/AUDIT.md`,
`revision/audit/diag_2021_hidden.txt`, `revision/step1/server_audio_stats.py`, `codebase_wavelm/run_rls.sh` (commit
50b0ece), `codebase_wavelm/run_remasc_ablation.sh`, `revision/audit/server_checks.txt`, the four arXiv/ISCA/PMC pages
of the references in A5.

## A1. ASVspoof 2021 PA hidden subsets

**Definition (README, verbatim):** "`notrim hidden`: hidden subset 1 that contains simulated trials without
trimming"; "`trim hidden`: hidden subset 2 that contains real-replayed but trimmed trials". Overview paper: both
restricted to talker-to-ASV distance D4 (90°, 0.5 m) and attacker-to-ASV distance d4; the trimmed subset was drawn
from the real evaluation utterances, with an energy VAD removing non-speech and speech segments under 50 ms; the
simulated subset keeps non-speech. The simulated data were made "with the same tool used for the ASVspoof 2019 PA
database", but with room impulse responses and background noise **estimated from swept-sine recordings made in the
nine real rooms with the real microphones** (not Roomsimove-synthesised rooms); the paper does not name the
simulated replay devices.

**Same trials?** No. From our keys copy: 0 trial IDs in common; each subset has 9,045 bona fide / 58,320 spoof,
the same 67 speakers, and identical counts for every factor (D4/d4 only; 9 attacker rooms × 6,480; 3 attacker mics,
3 replay devices s2–s4 × 19,440; distances c2 18,720 / c3 19,440 / c4 20,160). So they are two parallel sets with
the same design, one real and one simulated, not one set with and without trimming. Whether they share source
utterances is not stated anywhere in the record.

**Why the 2019 PA model gets 12.5 % on 2019 PA Dev but 48.6 % on the 2021 simulated subset, while real-trained
models get 23–25 %:** the labels are right; the 2021 simulation is a different distribution from 2019's. 2019 PA
rooms are Roomsimove simulations of size/T60/distance classes; the 2021 simulated subset uses measured responses of
real rooms and microphones. The overview paper itself reports that most challenge systems were worse on the
simulated hidden subset than on the real data (pooled min t-DCF, top-5: 0.998, 0.996, 0.779, 0.773 simulated vs
0.809, 0.811, 0.680, 0.614 real; one exception 0.656 vs 0.722) and offers "useful artefacts that discriminate real
recorded bona fide from real replayed spoofed data may have been lost during the simulation process". Our
diagnostic (`diag_2021_hidden.txt`, seed 0, threshold at the model's own Dev EER point) shows the mechanism: the
2019 PA model gives the two classes almost the same scores on the simulated subset (median log-odds genuine −2.91,
replay −2.80; EER 50.8 %) and its genuine acceptance depends on the ASV room (21 % in R9 to 93 % in R5), i.e. it
reacts to the room, not to the replay; the ReMASC model separates the classes (−2.73 vs −13.37) and is flat across
rooms (37–54 %). The 2019 PA model has learned the 2019 simulator, and the 2021 simulator is not it.

**Sentences and tables to change:** none for correctness. Two places should be made more precise (Part D):
Table 1's "simulated" entry for notrim → "simulated, measured room responses"; Sec. 6 "The second hop alone helps
only on the simulated 2021 PA subset (31.2 %), whose replays are simulated rooms" → "...whose replays are simulated
from measured room responses". The audit's earlier note stands: the 2021 simulated subset must not be described as
2019-like.

## A2. How ASVspoof 2019 PA simulates replay devices (Wang et al. 2020, PA section) and how RLS differs

ASVspoof 2019 PA builds its replays offline in three stages. Rooms are simulated with Roomsimove from 27 classes of
room size (2–5, 5–10, 10–20 m²), reverberation time (50–200, 200–600, 600–1000 ms) and talker-to-ASV distance
(10–50, 50–100, 100–150 cm); the attacker records at 10–50, 50–100 or >100 cm (classes A/B/C). Replay devices come
in three quality classes defined by occupied bandwidth, lowest reproduced frequency and linear-to-non-linear power
ratio: *perfect* (linear, full band), *high* (bandwidth >10 kHz, lowest frequency <600 Hz, LNLR >100 dB) and *low*
(the opposite). Each device is a **measured** loudspeaker: 40 real devices (Bluetooth, headphone, mobile, tablet,
laptop, larger loudspeakers) at two volumes, characterised with synchronised swept sines as a generalised polynomial
Hammerstein model, i.e. a linear response H1 plus harmonic responses H2–H5 for the non-linearity; the replay is
convolved with all of them. Devices are split into known (train/dev) and unknown (eval); microphone artefacts are
ignored; simulation at 96 kHz, then 16 kHz. RLS differs on every axis: its loudspeakers are parametric, not
measured (a bass and a treble roll-off and 2–5 peaking resonances drawn from physical ranges, plus a memoryless
soft-clipping or cubic non-linearity), a new one is drawn for every clip at training time on the GPU rather than
fixed in a corpus, there are no quality classes, the second room is a synthetic exponentially decaying impulse
response rather than a modelled room, and the same room/microphone channel is applied to both classes as a
control. The paragraph for related work (D4) will be a condensed version of this.

## A3. How the ReMASC device responses were estimated (`revision/step1/server_audio_stats.py`)

Method, two sentences: *For every clip of the 32 ReMASC Core training speakers, the mean log-power STFT spectrum
(1024-point, hop 256, 40 dB-trimmed audio) was computed. Within each (environment, recorder) cell, the estimated
response of playback device d is the mean spectrum of the replays through d minus the mean spectrum of the genuine
clips in the same cell, averaged over the cells that contain both (10/14/14/14/4 cells for devices 1–5); it
therefore includes the replay room and the second microphone, not the loudspeaker alone.* In the figure each curve
is shifted to 0 dB mean over 300–3400 Hz.

## A4. Three "why" questions

- **Four playback devices, not the vehicle speaker.** Device 5 exists only in the vehicle environment (ReMASC
  meta), so a subset containing it would confound device with environment; the sweep used `IDS=1,2,3,4`
  (`run_remasc_ablation.sh` header; AUDIT (e) item 4). It is still in "all devices" training.
- **TTS in ReMASC Core.** None. Column 6 of the 17,175 Core replays: 9,970 DR-05, 7,205 iPod, 0 TTS
  (`server_checks.txt`); the TTS speaker (id 0) occurs only in Eval (8,856 replays).
- **30-epoch budget for simulation-only.** Set in `run_rls.sh` at commit 50b0ece (13 Nov, before any RLS result)
  and never changed. The script comment gives the reasoning: 5,400 genuine + 5,400 pseudo-replays per epoch
  (168 batches), so 30 epochs = 322,560 examples, close to the baselines' 360,000; the final epoch is kept because
  the training data contain no replay to select on. It is a budget match by construction, not a tuned value;
  322,560 is 10 % under the baselines' budget, which the paper should say.

## A5. Reference venues (checked today)

| Key | Record | Bib | OK? |
|---|---|---|---|
| neri2025acoustic | arXiv 2509.14789 comments: "Accepted for publication in IEEE International Workshop on Multimedia Processing (IEEE MMSP) 2026"; v3 21 Jul 2026 | Proc. IEEE International Workshop on Multimedia Signal Processing (MMSP), 2026 | Yes (MMSP's official name is "Multimedia Signal Processing") |
| zhang2026echofake | arXiv 2510.19414 comments: "ICASSP 2026"; authors Zhang, Huang, Ren; v2 11 May 2026 | Proc. ICASSP, 2026 | Yes |
| muller2025replay | ISCA archive PDF, Interspeech 2025; 8 authors as listed | Proc. Interspeech, 2025 | Yes (author list matches) |
| go2023pretraining | PMC: Sensors 2023, 23(16), 7280, DOI 10.3390/s23167280 | Sensors 23(16):7280, 2023 | Yes (DOI could be added) |
