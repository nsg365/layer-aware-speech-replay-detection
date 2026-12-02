# What Replay Detectors Really Learn

B.Tech Project (7th semester, July–December 2026), Department of EECE, IIT Dharwad.
Mentor: Prof. Dileep A. D. Co-mentor: Prof. Gopal Krishna Kamath M.

**Status (3 Dec 2026): paused.** The semester is over: the final presentation is done, the report is written and the
paper was submitted to ICPRAM 2027 on 29 Nov 2026 (double-blind, decision pending). Work continues in January 2027.
Section [Where we stopped](#where-we-stopped-december-2026) says exactly where, and [Next steps](#next-steps-january-2027)
says what comes next. Read [Coming back after the break](#coming-back-after-the-break) first.

---

## The project in one minute

A **replay attack** plays a recording of the target speaker to a speaker verification (ASV) system. The voice is the
right one, so the ASV system accepts it, and a separate **replay detector** (countermeasure, CM) has to catch it.
Replay detectors trained on one corpus fail on recordings from devices they have not seen. The project asks **what
replay detectors learn from their training replays**. The answer we arrive at: mostly the **colouring of the playback
loudspeaker** (how it boosts or cuts each frequency).

The story, in the order it happened:

1. **Groundwork (Jul–Aug).** Literature survey, the datasets, and a CQCC-GMM baseline on ASVspoof 2017 V2 (a
   reproduction check of the official baseline, not a contribution).
2. **Models on 2019 PA (Sep–early Oct).** LCNN on constant-Q spectrograms, linear probes on single WavLM layers (early
   layers carry the most replay information), and CQT + WavLM fusion (best in-domain, 4.59% EER on 2019 PA Dev).
3. **The cross-corpus check (Oct).** Every model trained on 2019 PA fails on real replays (2017 V2 Eval, 35–50% EER).
   Two artefacts of 2019 PA, **zero-padding** and **trailing silence**, explain most of the in-domain accuracy. Model
   changes (ECAPA-TDNN back-end, bi-resolution + WSSL, gradient reversal, mean teacher) do not close the gap.
4. **Training on real replays (late Oct–early Nov).** An ECAPA-TDNN on WavLM layers 0–4 trained on **ReMASC** reaches
   **15.2%** on 2017 V2 Eval without any 2017 data. A 135-run ablation shows that **which playback devices** are in
   training matters, not how many. 2019 PA fails because its replays are near-flat.
5. **Random Loudspeaker Simulation, RLS (Nov).** Turn genuine speech into training replays through randomly generated
   loudspeakers. On 2017 V2, RLS (14.2%) is not significantly different from real-replay training; on ReMASC Eval and
   real 2021 PA it falls short. **Complete ASV + CM system:** line-output and most headphone replays get past every
   detector we train.

---

## Main results

EER (%), mean ± std over seeds, main model = SpeechBrain ECAPA-TDNN on frozen WavLM-Base+ layers 0–4, silence trimmed
at 40 dB (paper Table 2; `paper/main.tex`, label `tab:factorial`). In-domain results in *italics*.

| Training data | 2017 V2 Eval | ReMASC Eval | 2021 PA trim (real) |
|---|---|---|---|
| 2019 PA (5 seeds) | 34.32 ± 1.99 | 37.40 ± 1.98 | 45.88 ± 1.38 |
| 2017 V2 train | *21.54 ± 2.42* | 37.64 ± 1.77 | 29.40 ± 1.50 |
| ReMASC Core | 15.20 ± 0.30 | *14.47 ± 0.49* | 25.74 ± 1.25 |
| **RLS, simulation only** (no replay recordings) | **14.15 ± 0.80** | 34.27 ± 0.35 | 36.08 ± 0.96 |

Other headline numbers (all in the paper and report):
- Diversity ablation: having a Sony loudspeaker in training explains R² = 0.80 of the 2017 V2 EER across ReMASC
  playback subsets; the number of devices explains 0.33.
- A random smooth filter of the same strength as the RLS loudspeaker is 16.2 pp worse on 2017 V2 (p = 0.002): the
  loudspeaker-like *shape* of the colouring matters.
- ReplayDF (fully blind, 109 setups): RLS 3.76% against the studio originals; level with 2019 PA (9.95 vs 9.51%) once
  the originals get a room and microphone.
- Complete system on 2017 V2 Eval: line-output replays 83–94% accepted, headphone replays 63–79%, for every detector.

---

## Deliverables (`deliverables/`)

| File | What it is |
|---|---|
| `paper_ICPRAM2027_submitted.pdf` / `.docx` | The paper as submitted on 29 Nov 2026 (anonymous). Source: `paper/` |
| `BTP_report.pdf` | BTP report (53 pages). Source: `report/` |
| `BTP_presentation.pdf` | Final presentation (Beamer, 34 slides + backups). Source: `presentation/main.tex` |
| `BTP_presentation.pptx` | The same slides as pictures in PowerPoint, with the script as speaker notes |
| `BTP_presentation_script.pdf` | What to say on each slide, glossary and likely questions. Source: `presentation/presentation_script.md` |

Earlier write-ups: weekly progress reports in `reports/` (LaTeX), the literature survey in `literature_survey.md`.

---

## Repository map

```
codebase/               Phase 1: CQCC-GMM baseline on ASVspoof 2017 V2 (CPU; config in codebase/config/)
codebase_wavelm/        Everything after Phase 1 (the main code)
  train_ecapa.py          THE main training script: ECAPA-TDNN on WavLM layers; --train_on 2019pa|2017v2|remasc;
                          silence trimming; RLS (--rls); gradient reversal; ReMASC subsets; bi-resolution (--arch bires)
  eval_ecapa.py           re-score saved checkpoints on any test set, write per-clip score files
  augment/rls.py          Random Loudspeaker Simulation (loudspeaker model, second hop, spline control, worst case)
  augment/rawboost.py     RawBoost baseline
  models/                 ECAPA (ours and SpeechBrain backends), LCNN, AASIST, fusion models, bi-resolution
  train.py, train_baseline.py, probe_layers*.py, train_fusion.py, score_fusion_sweep.py, train_biresolution.py,
  train_mean_teacher.py   Phase 2–3 experiments (2019 PA models, probes, fusion, WSSL, mean teacher)
  train_gmm.py            CQCC-GMM with EM on the GPU (for the four-model comparison)
  sasv_eval.py, sasv_per_attack.py, export_sasv_trials.py   complete ASV + CM system (Phase 5b)
  remasc_ablation_plan.py, summarize_remasc_ablation.py      the diversity ablation (Phase 4)
  scripts/                feature caching; prepare_remasc.py (streams ReMASC out of its 92 GB zip)
  run_*.sh                one runner per experiment group (rounds 0–1; see the header of each)
scripts/                collect_runs.py, push_results.sh (server -> git), download_asvspoof2021_pa.sh
revision/ revision2/ revision3/ revision4/
                        the paper-revision rounds (Nov 2026). Each has a RUNLOG.md (every run: date, command,
                        commit, seeds, output) and one folder per experiment (run_*.sh, *_analysis.py, results,
                        scores, paired bootstrap tables). revision4/ = final rerun with SpeechBrain ECAPA; the paper
                        uses revision4/ and revision4/remapped/ (see revision4/remapped/README.md).
outputs/                rounds 0–1 results: *.json, per-clip CM scores (cm_scores_logit/), logs/, figures/
results/runs.jsonl      every run of rounds 0–1, one line per test set (scripts/collect_runs.py)
protocols/sasv/         SASV enrolment and trial lists
protocol_V2/            ASVspoof 2017 V2 protocol files and the dataset's own README/instructions
paper/                  final paper source (SCITEPRESS); every number has a "% source:" comment pointing to its file
report/                 BTP report source (report/main.tex + chapters/)
presentation/           slides (main.tex), figures, presentation_script.md, tools/ (script PDF, pptx builder)
docs/                   revision_plan.md (the master plan of the revision rounds, incl. the RLS parameter ranges),
                        asvspoof2017_v2_roadmap.md (early dataset notes)
papers/                 reference papers (incl. Muralikrishna's thesis, the source of bi-resolution + WSSL)
deliverables/           finished PDFs / pptx (see above)
```

Not in git: datasets, feature caches (`*.npy`), model checkpoints (`*.pt`), zips. Per-clip **score files are in
git**, so every analysis can be rerun without retraining.

---

## Setup

### Machines

- **Mac (local):** analysis, plots, LaTeX. Python venv `btp7thSem/` (Python 3.14), packages in `requirements.txt`
  (`pip freeze` of that venv). No training here.
- **Lab GPU server (one GPU, GPU 0 only; shell is fish):** all training, feature extraction and scoring. The repo is
  cloned at `~/nihar_sagar/codebase_wavelm` (note: the clone itself is named `codebase_wavelm`; inside it is the
  `codebase_wavelm/` code folder). Datasets are in `~/nihar_sagar/`. Conda env **`nihar_sagar`** — the runners in
  `revision3/common.sh` refuse to start without it. The server env is saved in `env/` (Python 3.11.17, torch 2.11.0
  for CUDA 12.8, transformers, speechbrain, librosa, soundfile, scipy, scikit-learn); the rebuild command is under
  [Where we stopped](#where-we-stopped-december-2026).

Pretrained models are downloaded from Hugging Face on first use and cached in `~/.cache/huggingface`:
`microsoft/wavlm-base-plus` (front-end) and `speechbrain/spkrec-ecapa-voxceleb` (the ASV system of Phase 5b).

### Datasets

| Corpus | Where to get it | Where the code expects it (server) |
|---|---|---|
| ASVspoof 2017 V2 | Edinburgh DataShare (ASVspoof 2017 V2) | `~/nihar_sagar/ASVspoof2017_V2_{train,dev,eval}/`, protocols in `protocol_V2/` |
| ASVspoof 2019 PA | Edinburgh DataShare (ASVspoof 2019, PA.zip) | `~/nihar_sagar/ASVspoof2019_PA/PA/` |
| ReMASC (Core + Eval) | IEEE DataPort; converted with `codebase_wavelm/scripts/prepare_remasc.py` (first channel, 16 kHz, 39,786 clips, 3.5 GB) | `~/nihar_sagar/ReMASC_16k/{core,eval}/` |
| ASVspoof 2021 PA Eval + keys | Zenodo 4834716; `scripts/download_asvspoof2021_pa.sh` (45 GB, checks MD5s) | `~/nihar_sagar/ASVspoof2021_PA/` |
| ReplayDF (bona fide half) + M-AILABS originals | Hugging Face `mueller91/ReplayDF`; `revision2/c1a/fetch_replaydf.sh`, then `revision2/c1a/run_c1a.sh` | `~/nihar_sagar/external/replaydf_c1a/16k/` |
| AutoEq headphone responses (only revision/p11) | github.com/jaakkopasanen/AutoEq; `revision/p11/build_bank.py` | `~/nihar_sagar/external/` |

The runners find the data through `revision3/common.sh`. On another machine, set these instead: `PA2019_DIR`,
`AUDIO_2017` (the 2017 V2 **eval** folder; train/dev are its siblings), `REMASC_DIR`, `PA2021_DIR`, `PROTO_DIR`,
`EXT_DIR` (for ReplayDF).

---

## How a run works

1. Every training run is one call to `codebase_wavelm/train_ecapa.py` (or `run_baselines.sh` for AASIST/LCNN/GMM).
   The run name encodes the settings, e.g. `ecapa_sb_wavlm_L0-4_c512_trim40_rlsonly_seed1` = SpeechBrain ECAPA,
   WavLM layers 0–4, 512 channels, 40 dB trim, RLS simulation only, seed 1 (no suffix = seed 0).
2. A run writes its EERs into the `results.json` of its experiment folder, one per-clip score file per test set into
   `<folder>/scores/` (`<run>__<testset>.txt`, log-odds scores), and its checkpoint into `outputs/checkpoints/` (not in
   git).
3. Runners skip finished runs (the run name is already in `results.json`), so a stopped job can just be restarted.
   Each runner appends a row to its folder's `RUNLOG.md`.
4. **Server -> Mac:** on the server, `./scripts/push_results.sh` commits and pushes results, logs and scores. On the
   Mac, `git pull`, then run the analysis scripts locally.
5. Analyses (`*_analysis.py`, `paired_bootstrap.py`, `sasv_per_attack.py`, ...) only read score files. The paired
   cluster bootstrap uses 1,000 resamples with rng seed 20261114.

Conventions: EER at the threshold where false acceptance = false rejection (0% perfect, 50% chance); differences in
percentage points (pp); 3 seeds per result (5 for the 2019 PA headline); "significant" = 95% bootstrap CI of the paired
difference excludes zero; the epoch is always selected on data of the *training* corpus, never on a test corpus.

---

## Reproducing the results

### Level 1: rebuild the documents (minutes, Mac)

```bash
cd paper && latexmk -pdf main.tex                        # = deliverables/paper_ICPRAM2027_submitted.pdf
cd report && latexmk -lualatex main.tex                  # = deliverables/BTP_report.pdf
cd presentation && latexmk -lualatex main.tex            # = deliverables/BTP_presentation.pdf
cd presentation/tools && lualatex presentation_script.tex   # script PDF (fonts: TeX Gyre Pagella/Heros)
python presentation/tools/make_pptx.py presentation/main.pdf presentation/presentation_script.md \
       deliverables/BTP_presentation.pptx                # needs: pip install python-pptx pymupdf
```

`presentation/tools/presentation_script.tex` was generated from `presentation_script.md`; if you edit the markdown,
edit the .tex the same way (or regenerate it).

### Level 2: recompute every table and figure from the saved scores (minutes to an hour, Mac)

Nothing is retrained. Every paper number has a `% source:` comment in `paper/main.tex` naming the file it comes from;
each of those files is written by the analysis script next to it, and the exact command is in that round's
`RUNLOG.md`. The main entry points:

| Paper item | Source file(s) | Script |
|---|---|---|
| Table 2 (four models × corpora) | `revision4/results.json` (ECAPA), `outputs/baselines.json` (AASIST, LCNN, GMM) | `revision4/analysis/sb_compare.py` |
| Fig. 2, Table 3 (diversity ablation, R²) | `revision/p8/ablation_merged.csv`, `p8b.json` | `revision/p8/p8b_analysis.py`, `codebase_wavelm/plot_diversity_ablation.py` |
| Table 4 (2017 V2 device groups) | `revision3/e4/e4.md`, `revision4/remapped/revision3/t4/` | `revision3/e4/e4_analysis.py` |
| Fig. 3 (RLS vs. real responses) | `revision/step1/server/audio_stats.json`, `revision3/e4/groups_2017.json` | `revision2/b5/rls_responses_ranges.py` |
| Table 5 (RLS parts and controls) | `revision4/remapped/revision3/e3/e3.md`, `revision4/remapped/revision3/t4/table6_deltas.md` | `revision3/e3/e3_analysis.py`, `revision4/analysis/sb_compare.py` |
| Sec. 6 text (ranges, worst case, K sweep, layers) | `revision4/remapped/revision/p*/paired.md`, `revision4/analysis/k_layers.json` | `revision/p*/p*_analysis.py`, `revision4/analysis/k_layers.py` |
| Table 6 (ASV alone; min t-DCF of ASV + CM) | `revision4/remapped/revision/step1/tdcf.md`, `revision4/remapped/revision2/c1b/c1b.md` | `revision/step1/tdcf_tables.py`, `revision2/c1b/c1b_analysis.py` |
| Table 7 (ReplayDF) | `revision4/eval_replaydf.json`, `revision4/remapped/revision2/c1a/c1a.md` | `revision2/c1a/c1a_analysis.py` |
| Fig. 4, Tables 8–9 (which replays get through) | `revision4/remapped/revision2/b2/` (`B2.md`, `per_attack_dev90.json`) | `codebase_wavelm/sasv_per_attack.py`, `revision2/b2/matched_thresholds.py` |
| Table 10 (published results) | `revision3/e6/literature.md` | (hand-collected from the cited papers) |
| Paired bootstrap tests | `revision4/remapped/revision/step1/paired.md`, `revision*/*/paired.md` | `revision/step1/paired_bootstrap.py`, `revision3/rcommon.py` |
| Number check of the whole paper | `revision3/audit/audit.md` | `btp7thSem/bin/python revision3/audit/number_audit.py` |

`revision4/remapped/` holds the analyses of rounds 1–3 rerun on the SpeechBrain scores (read its README): the paper
uses those, not the older files with the same names in `revision*/`.

### Level 3: retrain (days, server GPU)

- Final paper runs (SpeechBrain ECAPA): `./revision4/run_sb.sh` — blocks A–E, about 44 GPU hours in total (one RLS run
  ≈ 20 min, one ReMASC run longer). `BLOCKS="A" ./revision4/run_sb.sh` runs only the headline rows.
- AASIST / LCNN / GMM rows of Table 4: `codebase_wavelm/run_baselines.sh` (steps `lcnn`, `aasist`, `gmm`).
- Diversity ablation: `codebase_wavelm/run_remasc_ablation.sh`, then `revision/p8/run_p8.sh b` for seeds 1–2.
- Phases 1–3 (untrimmed, single runs): CQCC-GMM `cd codebase && python training/train_gmm.py`; the rest via
  `codebase_wavelm/run_*.sh` (each header lists its runs). These numbers are in the report, not the paper.
- Run everything inside `tmux`, with `conda activate nihar_sagar` and `NUM_WORKERS` set to what the server can take.

Seeds make the runs repeatable on the same machine, but not bit-identical across GPUs or library versions (cuDNN,
fp16 autocast for the frozen WavLM). Expect differences well inside the reported standard deviations.

---

## Where we stopped (December 2026)

- **Done:** all experiments of the paper (round 4 complete), the paper (submitted to ICPRAM 2027, 29 Nov 2026), the
  BTP report, the final presentation (given), and the presentation script.
- **Waiting:** the ICPRAM decision. The submitted PDF is anonymous; the acknowledgement already discloses AI use.
- **Paper source = submitted version.** `paper/main.tex` rebuilds the submitted PDF (checked word for word).
- **Not finished / known gaps:**
  - The bi-resolution LCNN row (Phase 3) is a single run: its seeds 1–2 failed because `outputs/cqt_cache` had been
    deleted on the server (`revision/RUNLOG.md`, P8a).
  - The checkpoints of the single-device ReMASC runs (Table 3) are gone, so Table 5 retrained seeds 1–2.
  - Nothing of IJCNN 2027 is started. Note that ICPRAM and IJCNN forbid overlapping submissions.
- **Server environment saved (3 Dec 2026):** `env/server_requirements.txt` (pip freeze) and
  `env/server_environment.yml` (conda export) of the `nihar_sagar` env: Python 3.11.17, torch/torchaudio 2.11.0+cu128,
  transformers 5.19.0, speechbrain 1.1.2. To rebuild it (the `+cu128` wheels need PyTorch's index):
  ```fish
  conda create -n nihar_sagar python=3.11.17
  conda activate nihar_sagar
  pip install -r env/server_requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
  ```

## Next steps (January 2027)

1. **ICPRAM outcome.** If accepted: camera-ready (author names and affiliations instead of "Anonymous", page limit,
   SCITEPRESS forms). If rejected: revise using the reviews and pick the next venue.
2. **Richer device models for RLS.** RLS falls short on ReMASC Eval and real 2021 PA because its loudspeakers do not
   look like those devices (no treble rise, too much bass loss; Fig. 3). Try measured loudspeaker responses and
   responses that rise at high frequencies. (Widening the ranges towards ReMASC's devices was tried in revision/p9 and
   did not help.)
3. **Replays without a loudspeaker.** Line-output and most headphone replays get past every detector. They need cues
   other than loudspeaker colouring, e.g. from the second recording chain.
4. **Combined training.** ReMASC + 2017 V2 + RLS together, tested on corpora none of them has seen (2021 PA, ReplayDF).
5. **Joint ASV and CM scoring** instead of the hard cascade, evaluated with the same fixed-threshold protocol.
6. **Replayed deepfakes.** RLS as a label-preserving augmentation for deepfake detectors (ReplayDF spoof half,
   EchoFake).

## Coming back after the break

1. `git pull` on the Mac. On the server: `git fetch && git reset --hard origin/main` (the history was rewritten on
   3 Dec 2026, so a plain `git pull` on an old clone will fail or merge two histories).
2. Check the datasets are still in `~/nihar_sagar/` and the conda env `nihar_sagar` still exists (else rebuild it
   from `env/server_requirements.txt`).
3. Smoke test (server, about 10 minutes): `conda activate nihar_sagar; bash scripts/smoke_test.sh`. It trains the
   main model with RLS for one epoch and scores it, writing to `~/smoke_test` (outside the repo). If it finishes, the
   env, GPU, datasets and model downloads all work. (`./revision4/run_sb.sh` itself would do nothing: every run is
   already in `revision4/results.json` and is skipped.)
4. Read the report (`deliverables/BTP_report.pdf`) chapters 6–9 and `docs/revision_plan.md` to get back into the
   details, then pick from [Next steps](#next-steps-january-2027).
