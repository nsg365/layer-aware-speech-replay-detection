"""
visualization.py — Plotting Utilities for Audio Anti-Spoofing
==============================================================

Provides consistent, publication-quality plots for:
    - Waveforms
    - Spectrograms (magnitude, log-power, Mel)
    - Cepstra and channel estimates
    - DET curves
    - Feature distributions
    - Confusion matrices
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
import matplotlib.pyplot as plt
import matplotlib
from pathlib import Path

# Use non-interactive backend for saving figures
matplotlib.use("Agg")

# Publication-quality defaults
plt.rcParams.update({
    "figure.figsize": (10, 4),
    "figure.dpi": 150,
    "font.size": 11,
    "font.family": "serif",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def plot_waveform(
    signal: NDArray[np.float64],
    sr: int = 16000,
    title: str = "Waveform",
    save_path: str | Path | None = None,
) -> None:
    """Plot time-domain waveform with time axis in seconds."""
    # TODO: Implement in Week 1
    raise NotImplementedError("Implement in Week 1")


def plot_spectrogram(
    spec: NDArray[np.float64],
    sr: int = 16000,
    hop_length: int = 160,
    y_axis: str = "hz",
    title: str = "Spectrogram",
    save_path: str | Path | None = None,
) -> None:
    """
    Plot a spectrogram with proper time and frequency axes.

    Parameters
    ----------
    spec : NDArray
        Spectrogram matrix, shape (num_frames, n_freq_bins)
    y_axis : str
        'hz': linear frequency axis
        'mel': Mel-scale frequency axis
        'log': logarithmic frequency axis
    """
    # TODO: Implement in Week 1
    raise NotImplementedError("Implement in Week 1")


def plot_cepstrum(
    cepstrum: NDArray[np.float64],
    sr: int = 16000,
    title: str = "Cepstrum",
    save_path: str | Path | None = None,
) -> None:
    """
    Plot cepstrum with quefrency axis in milliseconds.

    Annotate:
    - Low-quefrency region (vocal tract)
    - Mid-quefrency region (channel)
    - Pitch peak (if visible)
    """
    # TODO: Implement in Week 2
    raise NotImplementedError("Implement in Week 2")


def plot_genuine_vs_replay(
    genuine_spec: NDArray[np.float64],
    replay_spec: NDArray[np.float64],
    sr: int = 16000,
    hop_length: int = 160,
    title: str = "Genuine vs Replay",
    save_path: str | Path | None = None,
) -> None:
    """Side-by-side spectrogram comparison of genuine and replay."""
    # TODO: Implement in Week 1
    raise NotImplementedError("Implement in Week 1")


def plot_channel_comparison(
    genuine_channel: NDArray[np.float64],
    replay_channel: NDArray[np.float64],
    subband_boundaries: list[tuple[float, float]],
    title: str = "Estimated Channel: Genuine vs Replay",
    save_path: str | Path | None = None,
) -> None:
    """
    Plot estimated channel spectra for genuine and replay,
    with subband boundaries marked.
    """
    # TODO: Implement in Week 4
    raise NotImplementedError("Implement in Week 4")


def plot_det_curve(
    frr: NDArray[np.float64],
    far: NDArray[np.float64],
    eer: float | None = None,
    system_name: str = "System",
    save_path: str | Path | None = None,
) -> None:
    """
    Plot Detection Error Trade-off curve on normal deviate scale.

    DET curves are preferred over ROC in the anti-spoofing community
    because they spread the operating region of interest more evenly.
    """
    # TODO: Implement in Week 3
    raise NotImplementedError("Implement in Week 3")
