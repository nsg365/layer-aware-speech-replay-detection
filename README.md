# Generalisable Speech Replay Attack Detection

B.Tech Project, 7th semester, IIT Dharwad. Advisor: Prof. Dileep A D.

Replay detectors trained on ASVspoof 2019 PA (simulated replay) fail on real recordings. This project traces that failure to dataset shortcuts and to the lack of replay-device diversity in training, shows that an ECAPA-TDNN on early WavLM layers trained on the device-diverse ReMASC corpus reaches 15.2% EER on ASVspoof 2017 V2 Eval without any 2017 data, and places the detector in front of a speaker verification system (spoofing-aware speaker verification, SASV).

## Layout

```
codebase/            CQCC-GMM baseline on ASVspoof 2017 V2 (first milestone)
codebase_wavelm/     everything after that
  train.py                  LCNN on CQT (2019 PA)
  probe_layers*.py          linear probes on single WavLM layers (in-domain and cross-domain)
  train_fusion.py           CQT + WavLM fusion (concat, gated, cross-attention, branch-balanced)
  score_fusion_sweep.py     score-level fusion of WavLM-only and LCNN
  train_biresolution.py     bi-resolution models and the within-sample similarity loss
  train_ecapa.py            ECAPA-TDNN on frame-level WavLM layers: 2019 PA / 2017 V2 / ReMASC training,
                            silence trimming, gradient reversal, fine-tuning, ReMASC ablation subsets
  train_mean_teacher.py     mean-teacher adaptation with unlabelled 2017 V2 audio
  eval_cross_dataset.py     cross-dataset evaluation of the CQT/fusion models
  eval_ecapa.py             cross-dataset evaluation of ECAPA models, per-clip score files
  probe_embedding_env.py    environment probe on trained ECAPA embeddings
  remasc_shortcut_check.py  trivial clip properties (duration, silence, level, DC) used as scores
  remasc_ablation_plan.py, summarize_remasc_ablation.py   diversity ablation on ReMASC
  speaker_stats.py          genuine / replayed clips per speaker (2017 V2, 2019 PA, ReMASC)
  sasv_eval.py              speaker verification with replays (pretrained ECAPA ASV + replay detector)
  plot_score_distributions.py   genuine vs replay score histograms per detector and test set
  phase0_2017_breakdown.py  bootstrap EER intervals, paired tests, 2017 V2 Eval EER per playback device /
                            environment / recorder code (from the per-clip score files)
  phase0_playback_subsets.py    playback-device count vs identity in the diversity ablation
  phase0_remasc_composition.py  ReMASC Eval composition, EER with and without the TTS speaker (server)
  export_sasv_trials.py     SASV enrolment and trial lists (written to protocols/sasv/)
  run_phase0_server.sh      Phase 0 jobs that need the lab server (scores, ReMASC metadata, playback reruns)
  scripts/                  feature caching and ReMASC preparation (streamed from the archive)
  run_*.sh                  runners for each experiment group
outputs/             result JSON files, per-clip CM scores, training logs, figures
results/runs.jsonl   every run, one line per test set (scripts/collect_runs.py); paper tables come from here
protocols/sasv/      SASV trial lists
reports/             weekly progress reports (LaTeX) and figures
papers/              reference papers
protocol_V2/         ASVspoof 2017 V2 protocol files
```

Datasets (`ASVspoof2017_V2_*`, `ASVspoof2019_PA`, ReMASC) and feature caches are not in git.

## Main results (EER %, ECAPA-TDNN on WavLM layers 0-4, silence-trimmed)

| Training data | 2017 V2 Eval | ReMASC Eval |
|---|---|---|
| 2019 PA (5 seeds) | 34.32 ± 1.99 | 37.39 ± 1.98 |
| 2017 V2 train (3 seeds) | 23.18 ± 1.46 | 37.64 ± 1.76 |
| ReMASC Core, size-matched to 2017 train (3 seeds) | 16.15 ± 0.90 | 19.83 ± 3.34 |
| ReMASC Core, all (3 seeds) | 15.20 ± 0.30 | 14.47 ± 0.49 |

Details for every experiment are in the reports under `reports/`.
