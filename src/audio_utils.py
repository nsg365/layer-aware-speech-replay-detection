"""
audio_utils.py — Audio I/O, Resampling, and Time-Frequency Transforms
======================================================================

This module provides the foundational audio processing utilities for the
replay attack detection project. Every function here implements operations
from first principles (using numpy/scipy), with librosa used only for
audio I/O.

Why from scratch?
-----------------
Understanding exactly what each transform computes — down to the indexing
and normalisation — is essential for a research project. Library calls
hide critical details (window normalisation, padding, frequency axis
conventions) that affect downstream feature extraction.

Module Structure:
    - Audio I/O: load, save, resample
    - Time-domain: waveform statistics, pre-emphasis
    - Frequency-domain: DFT, STFT, spectrogram, power spectrum
    - Visualisation helpers: waveform plot, spectrogram plot
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from pathlib import Path
from typing import Optional


# =============================================================================
# Constants
# =============================================================================
SAMPLE_RATE: int = 16_000  # ASVspoof standard sample rate (16 kHz)


# =============================================================================
# Audio I/O
# =============================================================================
def load_audio(
    filepath: str | Path,
    sr: int = SAMPLE_RATE,
    mono: bool = True,
) -> tuple[NDArray[np.float64], int]:
    """
    Load an audio file and return the waveform as a numpy array.

    Parameters
    ----------
    filepath : str or Path
        Path to the audio file (.flac, .wav, etc.)
    sr : int
        Target sample rate. If the file has a different sample rate,
        it will be resampled.
    mono : bool
        If True, convert to mono by averaging channels.

    Returns
    -------
    waveform : NDArray[np.float64]
        Audio samples, shape (num_samples,)
    sr : int
        Sample rate of the returned audio

    Notes
    -----
    We use librosa for I/O only. All subsequent processing is from scratch.
    """
    # TODO: Implement in Week 1
    raise NotImplementedError("Implement in Week 1")


def pre_emphasis(
    signal: NDArray[np.float64],
    coeff: float = 0.97,
) -> NDArray[np.float64]:
    """
    Apply pre-emphasis filter to boost high frequencies.

    The pre-emphasis filter is a first-order high-pass filter:
        y[n] = x[n] - coeff * x[n-1]

    Why pre-emphasis?
    -----------------
    Speech has a natural spectral tilt of approximately -6 dB/octave due to
    the glottal source. Pre-emphasis flattens this tilt, giving high frequencies
    (where replay artifacts often reside) more energy relative to low frequencies.
    This improves the numerical conditioning of subsequent spectral analysis.

    Parameters
    ----------
    signal : NDArray
        Input signal, shape (num_samples,)
    coeff : float
        Pre-emphasis coefficient. Standard value is 0.97.
        Must satisfy 0 < coeff < 1.

    Returns
    -------
    NDArray
        Pre-emphasised signal, shape (num_samples,)
    """
    # TODO: Implement in Week 1
    raise NotImplementedError("Implement in Week 1")


# =============================================================================
# Windowing
# =============================================================================
def frame_signal(
    signal: NDArray[np.float64],
    frame_length: int,
    hop_length: int,
) -> NDArray[np.float64]:
    """
    Segment a signal into overlapping frames.

    Parameters
    ----------
    signal : NDArray
        Input signal, shape (num_samples,)
    frame_length : int
        Length of each frame in samples.
        Typical: 400 samples = 25ms at 16kHz
    hop_length : int
        Number of samples between successive frames.
        Typical: 160 samples = 10ms at 16kHz

    Returns
    -------
    frames : NDArray
        Framed signal, shape (num_frames, frame_length)

    Notes
    -----
    - Zero-pad the signal if the last frame is incomplete.
    - Overlap = frame_length - hop_length

    Computational complexity: O(num_frames * frame_length)
    With strided tricks: O(1) memory overhead (view, no copy)
    """
    # TODO: Implement in Week 1
    raise NotImplementedError("Implement in Week 1")


def apply_window(
    frames: NDArray[np.float64],
    window_type: str = "hamming",
) -> NDArray[np.float64]:
    """
    Apply a window function to each frame.

    Why windowing?
    --------------
    The DFT assumes the signal is periodic. Cutting a signal into frames
    creates discontinuities at frame boundaries, causing spectral leakage.
    Window functions taper the frame edges to zero, reducing leakage at the
    cost of slightly reduced frequency resolution.

    Parameters
    ----------
    frames : NDArray
        Framed signal, shape (num_frames, frame_length)
    window_type : str
        Window function: 'hamming', 'hann', 'blackman'

    Returns
    -------
    NDArray
        Windowed frames, shape (num_frames, frame_length)
    """
    # TODO: Implement in Week 1
    raise NotImplementedError("Implement in Week 1")


# =============================================================================
# Frequency-Domain Transforms
# =============================================================================
def compute_stft(
    signal: NDArray[np.float64],
    n_fft: int = 512,
    frame_length: int = 400,
    hop_length: int = 160,
    window_type: str = "hamming",
) -> NDArray[np.complex128]:
    """
    Compute the Short-Time Fourier Transform (STFT).

    The STFT of a signal x at time frame m and frequency bin k is:

        X[m, k] = Σ_{n=0}^{N-1} x[mH + n] · w[n] · exp(-j·2π·k·n/N)

    where:
        - m: frame index
        - k: frequency bin index (0 to N/2)
        - H: hop length
        - w[n]: window function
        - N: FFT size (n_fft)

    Parameters
    ----------
    signal : NDArray
        Input signal, shape (num_samples,)
    n_fft : int
        FFT size. Determines frequency resolution: Δf = sr / n_fft
        For sr=16000 and n_fft=512: Δf = 31.25 Hz
    frame_length : int
        Frame length in samples (can differ from n_fft; zero-padded if shorter)
    hop_length : int
        Hop length in samples
    window_type : str
        Window function type

    Returns
    -------
    stft_matrix : NDArray[np.complex128]
        Complex STFT matrix, shape (num_frames, n_fft // 2 + 1)
        We return only the positive frequencies (real signal → conjugate symmetry)
    """
    # TODO: Implement in Week 1
    raise NotImplementedError("Implement in Week 1")


def compute_magnitude_spectrum(
    stft_matrix: NDArray[np.complex128],
) -> NDArray[np.float64]:
    """Compute magnitude spectrum |X[m, k]| from complex STFT."""
    return np.abs(stft_matrix)


def compute_power_spectrum(
    stft_matrix: NDArray[np.complex128],
) -> NDArray[np.float64]:
    """
    Compute power spectrum |X[m, k]|² from complex STFT.

    Why power spectrum instead of magnitude?
    ----------------------------------------
    The power spectrum has a direct physical interpretation: it represents
    the energy density at each frequency. When we take the logarithm for
    cepstral analysis, log(|X|²) = 2·log(|X|), so the choice between
    magnitude and power only affects a scaling factor. However, power spectrum
    is the standard in speech processing literature.
    """
    return np.abs(stft_matrix) ** 2


def compute_log_power_spectrum(
    stft_matrix: NDArray[np.complex128],
    floor: float = 1e-10,
) -> NDArray[np.float64]:
    """
    Compute log power spectrum: log(|X[m, k]|²).

    The floor prevents log(0) = -inf.

    This is the domain where the replay channel becomes ADDITIVE:
        log|Y_replay(f)|² = log|S(f)|² + log|C(f)|²
    """
    power = compute_power_spectrum(stft_matrix)
    return np.log(np.maximum(power, floor))
