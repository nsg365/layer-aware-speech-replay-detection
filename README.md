# What Replay Detectors Really Learn: Playback-Device Colouring Across Corpora

Code, subset manifests, training configurations, seeds, per-clip score files and analysis scripts for the paper

> Nihar Sagar G and Dileep Aroor Dinesh. *What Replay Detectors Really Learn: Playback-Device Colouring Across
> Corpora.* ICPRAM 2027. PDF: [`deliverables/paper_ICPRAM2027_camera_ready.pdf`](deliverables/paper_ICPRAM2027_camera_ready.pdf)

The work was done as a B.Tech project (July–December 2026) at IIT Dharwad (mentor: Prof. Dileep A. D.; co-mentor:
Prof. Gopal Krishna Kamath M.). The project report and slides are in [`deliverables/`](deliverables/).

---

## In one minute

A **replay attack** plays a recording of the target speaker to a speaker verification (ASV) system. The voice is the
right one, so the ASV system accepts it, and a separate **replay detector** (countermeasure, CM) has to catch it.
Replay detectors trained on one corpus fail on recordings from devices they have not seen. We ask **what replay
detectors learn from their training replays**, and find that it is mostly the **colouring of the playback
loudspeaker** (how it boosts or cuts each frequency):

- All four detectors trained on ASVspoof 2019 PA fail on real replays (2017 V2 Eval, 28–41% EER): its simulated
  replays are nearly flat.
- An ECAPA-TDNN on WavLM layers 0–4 trained on the real replays of **ReMASC** reaches **15.2%** on 2017 V2 Eval
  without any 2017 data. A 135-run ablation shows that **which playback devices** are in training matters, not how
  many.
- **Random Loudspeaker Simulation (RLS)** turns genuine speech into training replays through randomly generated
  loudspeakers. With no replay recordings at all it reaches **14.2%** on 2017 V2 Eval, but falls short on ReMASC Eval
  and real 2021 PA, whose devices it does not resemble.
- In a complete ASV + CM system, line-output and most headphone replays get past every detector we train.

## Main results

EER (%), mean ± std over seeds; main model = SpeechBrain ECAPA-TDNN on frozen WavLM-Base+ layers 0–4, silence
trimmed at 40 dB (paper Table 2). In-domain results in *italics*.

| Training data | 2017 V2 Eval | ReMASC Eval | 2021 PA trim (real) |
|---|---|---|---|
| 2019 PA (5 seeds) | 34.32 ± 1.99 | 37.40 ± 1.98 | 45.88 ± 1.38 |
| 2017 V2 train | *21.54 ± 2.42* | 37.64 ± 1.77 | 29.40 ± 1.50 |
| ReMASC Core | 15.20 ± 0.30 | *14.47 ± 0.49* | 25.74 ± 1.25 |
| **RLS, simulation only** (no replay recordings) | **14.15 ± 0.80** | 34.27 ± 0.35 | 36.08 ± 0.96 |

---

## Repository map

```
src/                    the main code
  train_ecapa.py          main training script: ECAPA-TDNN on WavLM layers; --train_on 2019pa|2017v2|remasc;
                          silence trimming; RLS (--rls); gradient reversal; ReMASC subsets; bi-resolution
  eval_ecapa.py           re-score saved checkpoints on any test set, write per-clip score files
  augment/rls.py          Random Loudspeaker Simulation (loudspeaker model, second hop, spline control, worst case)
  augment/rawboost.py     RawBoost baseline
  models/                 ECAPA (SpeechBrain backend), LCNN, AASIST (from clovaai/aasist, MIT), fusion, bi-resolution
  train_gmm.py            CQCC-GMM with EM on the GPU
  sasv_eval.py, sasv_per_attack.py, export_sasv_trials.py   complete ASV + CM system
  remasc_ablation_plan.py, summarize_remasc_ablation.py      the ReMASC diversity ablation (subset manifests)
  scripts/                feature caching; prepare_remasc.py (streams ReMASC out of its zip)
  run_*.sh                one runner per experiment group (see the header of each)
baseline_cqcc_gmm/      early CQCC-GMM baseline on ASVspoof 2017 V2 (reproduction of the official baseline)
revision/ ... revision5/
                        the experiment rounds behind the paper (see the table below)
outputs/                early-round results: *.json, per-clip CM scores, figures
results/runs.jsonl      every early-round run, one line per test set (scripts/collect_runs.py)
protocols/sasv/         speaker-verification enrolment and trial lists (ours)
protocol_V2/            ASVspoof 2017 V2 protocol files, with the dataset's own README and instructions
paper/                  paper source (SCITEPRESS); every number has a "% source:" comment naming its file
report/, presentation/  B.Tech report and slides (sources)
docs/, reports/         planning notes and progress reports written during the project
deliverables/           finished PDFs (paper, report, slides, literature review)
env/                    the exact training environment (pip freeze and conda export)
```

Not included: datasets, feature caches, model checkpoints and run logs. The **per-clip score files are included**, so
every table and figure can be recomputed without retraining.

### The experiment rounds

The paper was built up over several rounds of experiments (November–December 2026), each in its own folder. Each
round has a `RUNLOG.md` (every run: date, command, commit, seeds, output), and each experiment folder holds its
runner, analysis script, results, per-clip scores and paired bootstrap tables.

| Folder | Round | What it contains |
|---|---|---|
| `revision/` | 1 | `step1/`: re-analysis of the saved scores (cluster bootstrap, ASV + CM metrics, t-DCF). `p1/`–`p12/`: RLS variants and controls, CM thresholds fixed without test data (`p3`), the diversity ablation with 3 seeds (`p8`), WavLM layer probes (`p10`), measured headphone responses (`p11`). |
| `revision2/` | 2 | Matched operating points and the threshold sweep (`b2`), ReMASC Eval with and without TTS (`b3`), min t-DCF (`b4`), the RLS response figure (`b5`), ReplayDF (`c1a`), the complete ASV + CM system (`c1b`). |
| `revision3/` | 3 | ReplayDF with genuine clips through the second hop (`e1`), 2019 PA training by device quality (`e2`), the strength-matched spline control (`e3`), single-device ReMASC detectors against the 2017 V2 device groups (`e4`), RLS with AASIST and LCNN (`e5`), published results (`e6`), the number check (`audit/`). |
| `revision4/` | 4 | **Every ECAPA result rerun with the SpeechBrain ECAPA-TDNN; the paper's numbers come from here.** `remapped/` holds the analyses of rounds 1–3 rerun on these scores (see its README). |
| `revision5/` | camera-ready | Analyses added for the reviewers (joint fit of the playback devices, Holm correction of the primary contrasts) and the redrawn Fig. 4. |

---

## Setup

**Analysis only** (recomputing tables and figures from the saved scores): Python 3 with the packages in
`requirements.txt`; no GPU needed.

**Training** (one GPU): the environment we trained with is saved in `env/` (Python 3.11.17, torch/torchaudio
2.11.0 for CUDA 12.8, transformers 5.19.0, speechbrain 1.1.2):

```bash
conda create -n nihar_sagar python=3.11.17
conda activate nihar_sagar
pip install -r env/server_requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

The runners check that this conda environment is active. To use another name, `export CONDA_ENV=<your env name>`.
Pretrained models are downloaded from Hugging Face on first use: `microsoft/wavlm-base-plus` (front-end) and
`speechbrain/spkrec-ecapa-voxceleb` (the ASV system).

A quick check that everything works (about 10 minutes on one GPU): `bash scripts/smoke_test.sh` trains the main model
with RLS for one epoch and scores it, writing to `~/smoke_test`.

### Datasets

| Corpus | Where to get it | Environment variable |
|---|---|---|
| ASVspoof 2017 V2 | Edinburgh DataShare (ASVspoof 2017 V2); protocols also in `protocol_V2/` | `AUDIO_2017` (the **eval** folder; train/dev are its siblings), `PROTO_DIR` |
| ASVspoof 2019 PA | Edinburgh DataShare (ASVspoof 2019, PA.zip) | `PA2019_DIR` (the `PA/` folder) |
| ReMASC (Core + Eval) | IEEE DataPort; convert with `src/scripts/prepare_remasc.py` (first channel, 16 kHz, 39,786 clips) | `REMASC_DIR` (with `core/`, `eval/`) |
| ASVspoof 2021 PA Eval + keys | Zenodo 4834716; `scripts/download_asvspoof2021_pa.sh` (45 GB, checks MD5s) | `PA2021_DIR` |
| ReplayDF (bona fide half) + M-AILABS originals | Hugging Face `mueller91/ReplayDF`; `revision2/c1a/fetch_replaydf.sh` | `EXT_DIR` |
| AutoEq headphone responses (revision/p11 only) | github.com/jaakkopasanen/AutoEq; `revision/p11/build_bank.py` | `EXT_DIR` |

The runners look for the data next to the repository first (`../ReMASC_16k`, `../ASVspoof2019_PA/PA`, ...; see
`revision3/common.sh`); the variables above override that.

---

## How a run works

1. Every training run is one call to `src/train_ecapa.py` (or `run_baselines.sh` for AASIST/LCNN/GMM).
   The run name encodes the settings, e.g. `ecapa_sb_wavlm_L0-4_c512_trim40_rlsonly_seed1` = SpeechBrain ECAPA,
   WavLM layers 0–4, 512 channels, 40 dB trim, RLS simulation only, seed 1 (no suffix = seed 0).
2. A run writes its EERs into the `results.json` of its experiment folder, one per-clip score file per test set into
   `<folder>/scores/` (`<run>__<testset>.txt`, log-odds scores), and its checkpoint into `outputs/checkpoints/`.
3. Runners skip finished runs (the run name is already in `results.json`), so a stopped job can be restarted.
4. Analyses (`*_analysis.py`, `paired_bootstrap.py`, `sasv_per_attack.py`, ...) only read score files. The paired
   cluster bootstrap uses 1,000 resamples with rng seed 20261114.

Conventions: EER at the threshold where false acceptance = false rejection; differences in percentage points (pp);
3 seeds per result (5 for the 2019 PA headline); "significant" = 95% bootstrap CI of the paired difference excludes
zero; the epoch is always selected on data of the *training* corpus, never on a test corpus.

---

## Reproducing the paper

### From the saved scores (no GPU)

Nothing is retrained. Every number in `paper/main.tex` has a `% source:` comment naming the file it comes from; each
of those files is written by the analysis script next to it, and the exact command is in that round's `RUNLOG.md`.

| Paper item | Source file(s) | Script |
|---|---|---|
| Table 2 (four models × corpora) | `revision4/results.json` (ECAPA), `outputs/baselines.json` (AASIST, LCNN, GMM) | `revision4/analysis/sb_compare.py` |
| Fig. 2, Table 3 (diversity ablation, R²) | `revision/p8/ablation_merged.csv`, `revision/p8/p8b.json`, `revision5/r2_point2/playback_joint_fit.md` | `revision/p8/p8b_analysis.py`, `src/plot_diversity_ablation.py`, `revision5/r2_point2/playback_joint_fit.py` |
| Table 4 (2017 V2 device groups) | `revision3/e4/e4.md`, `revision4/remapped/revision3/t4/` | `revision3/e4/e4_analysis.py` |
| Algorithm 1, Fig. 1 (RLS, complete system) | `src/augment/rls.py`; Fig. 1 is drawn in `paper/main.tex` | |
| Fig. 3 (RLS vs. real responses) | `revision/step1/server/audio_stats.json`, `revision3/e4/groups_2017.json` | `revision2/b5/rls_responses_ranges.py` |
| Table 5 (RLS parts and controls) | `revision4/remapped/revision3/e3/e3.md`, `revision4/remapped/revision3/t4/table6_deltas.md` | `revision3/e3/e3_analysis.py`, `revision4/analysis/sb_compare.py` |
| Section 6 text (ranges, worst case, K sweep, layers) | `revision4/remapped/revision/p*/paired.md`, `revision4/analysis/k_layers.json` | `revision/p*/p*_analysis.py`, `revision4/analysis/k_layers.py` |
| Table 6 (ASV alone; min t-DCF of ASV + CM) | `revision4/remapped/revision/step1/tdcf.md`, `revision4/remapped/revision2/c1b/c1b.md` | `revision/step1/tdcf_tables.py`, `revision2/c1b/c1b_analysis.py` |
| Table 7 (ReplayDF) | `revision4/eval_replaydf.json`, `revision4/remapped/revision2/c1a/c1a.md` | `revision2/c1a/c1a_analysis.py` |
| Fig. 4, Tables 8–9 (which replays get through) | `revision4/remapped/revision2/b2/` (`B2.md`, `sweep_2017.json`, `per_attack_dev90.json`) | `src/sasv_per_attack.py`, `revision2/b2/matched_thresholds.py`, `revision5/figures/sweep_2017.py` |
| Table 10 (published results) | `revision3/e6/literature.md` | (collected from the cited papers) |
| Paired bootstrap tests | `revision4/remapped/revision/step1/paired.md`, `revision*/*/paired.md` | `revision/step1/paired_bootstrap.py`, `revision3/rcommon.py` |
| Holm correction of the five primary contrasts | `revision5/r2_point4/primary_contrasts.md` | `revision5/r2_point4/primary_contrasts.py` |
| Number check of the whole paper | `revision3/audit/audit.md` | `revision3/audit/number_audit.py` |

`revision4/remapped/` holds the analyses of the earlier rounds rerun on the SpeechBrain scores (see its README): the
paper uses those, not the older files with the same names in `revision*/`.

The paper itself: `cd paper && latexmk -pdf main.tex`.

### Retraining (one GPU, days)

- Final paper runs (SpeechBrain ECAPA): `./revision4/run_sb.sh` (blocks A–E, about 44 GPU hours in total; one RLS
  run takes about 20 minutes). `BLOCKS="A" ./revision4/run_sb.sh` runs only the headline rows.
- AASIST / LCNN / GMM rows of Table 2: `src/run_baselines.sh` (steps `lcnn`, `aasist`, `gmm`).
- Diversity ablation: `src/run_remasc_ablation.sh`, then `revision/p8/run_p8.sh b` for seeds 1–2.
- Earlier models (untrimmed, single runs; in the report, not the paper): CQCC-GMM via
  `cd baseline_cqcc_gmm && python training/train_gmm.py`; the rest via `src/run_*.sh`.

Seeds make the runs repeatable on the same machine, but not bit-identical across GPUs or library versions (cuDNN,
fp16 autocast for the frozen WavLM). Expect differences well inside the reported standard deviations.

### Known gaps

- The checkpoints of the single-device ReMASC runs (Table 3) were lost, so Table 4 retrained seeds 1–2.
- The bi-resolution LCNN row of the report is a single run.

---

## Future work

1. **Richer device models for RLS.** RLS falls short on ReMASC Eval and real 2021 PA because its loudspeakers do not
   look like those devices (no treble rise, too much bass loss; Fig. 3). Measured loudspeaker responses and responses
   that rise at high frequencies are the next things to try. (Widening the ranges towards ReMASC's devices, in
   revision/p9, did not help.)
2. **Replays without a loudspeaker.** Line-output and most headphone replays get past every detector; they need cues
   other than loudspeaker colouring, e.g. from the second recording chain.
3. **Combined training** on ReMASC + 2017 V2 + RLS, tested on corpora none of them has seen.
4. **Joint ASV and CM scoring** instead of the hard cascade, with the same fixed-threshold protocol.
5. **Replayed deepfakes:** RLS as a label-preserving augmentation for deepfake detectors.

---

## Citation

```bibtex
@inproceedings{sagar2027replay,
  title     = {What Replay Detectors Really Learn: Playback-Device Colouring Across Corpora},
  author    = {Sagar G, Nihar and Dinesh, Dileep Aroor},
  booktitle = {Proceedings of the International Conference on Pattern Recognition Applications and Methods (ICPRAM)},
  publisher = {SCITEPRESS},
  year      = {2027}
}
```

## License

Code: MIT (see [LICENSE](LICENSE)). `src/models/aasist.py` is adapted from
[clovaai/aasist](https://github.com/clovaai/aasist) (MIT, NAVER Corp.). The datasets are not included and keep their
own licences; `protocol_V2/` is part of ASVspoof 2017 V2 (CC BY-NC 4.0) and is redistributed
with its README.
