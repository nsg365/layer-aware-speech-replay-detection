# Replay Attack Detection via Blind Subband Channel Estimation

**B.Tech Project — 7th Semester (Aug–Nov 2026)**

## Overview

A physically-grounded replay attack detection system that estimates the composite replay channel
via homomorphic deconvolution in subbands, and uses Itakura-Saito spectral divergence for
detection — replacing black-box neural classification with mathematically principled channel
estimation and hypothesis testing.

## Project Structure

```
BTP/
├── src/                          # Core source modules
│   ├── audio_utils.py            # Audio I/O, resampling, STFT
│   ├── features.py               # MFCC, LFCC, cepstrum (from scratch)
│   ├── channel_estimation.py     # Subband decomposition, liftering, channel cepstrum
│   ├── channel_features.py       # Feature extraction pipeline
│   ├── divergence.py             # IS, KL, Bhattacharyya divergences
│   ├── detector.py               # GMM, hypothesis test, threshold
│   ├── evaluation.py             # EER, t-DCF, DET curves
│   └── visualization.py          # Plotting utilities
├── notebooks/                    # Jupyter exploration notebooks
├── experiments/                  # Experiment configs and training scripts
├── results/                      # Saved results, figures, tables
├── configs/                      # Hyperparameter YAML configs
├── data/                         # Dataset symlinks (not committed)
│   └── ASVspoof2019PA/           # ASVspoof 2019 Physical Access
├── figures/                      # Generated figures for report
├── report/                       # LaTeX report source
├── literature_survey.md          # Literature survey document
└── README.md
```

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Key Dependencies

- **NumPy / SciPy**: Core DSP, cepstral analysis
- **librosa**: Audio I/O, reference implementations
- **PyTorch**: Neural baselines only
- **scikit-learn**: GMM, evaluation metrics
- **matplotlib / seaborn**: Visualization

## Approach

1. **Signal Model**: Replay = genuine speech convolved with extra channel (speaker + room + mic)
2. **Channel Estimation**: Homomorphic deconvolution via cepstral liftering, per-subband
3. **Detection**: Itakura-Saito divergence between test and reference channel spectra
4. **Decision**: Neyman-Pearson hypothesis test on weighted subband divergences

## Dataset

ASVspoof 2019 Physical Access (PA) — [Official Site](https://www.asvspoof.org/)
