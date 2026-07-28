"""
features.py — Cepstral Feature Extraction from First Principles
================================================================

This module implements spectral and cepstral feature extraction WITHOUT
relying on librosa's feature functions. We use only numpy and scipy.

Why from scratch?
-----------------
Our project's novelty rests on understanding exactly how the cepstral domain
separates source (vocal tract) from channel (room + device). If you use
librosa.feature.mfcc(), you cannot explain:
  - What the DCT does and why it decorrelates filter bank energies
  - How liftering separates source from channel in quefrency
  - Why the Mel scale hurts replay detection (poor high-freq resolution)
  - What happens when you change the number of filters or cepstral order

Every function here is a building block you fully understand.

Module Structure:
    - Filter banks: Mel, Linear, Constant-Q
    - Cepstral features: MFCC, LFCC
    - Cepstrum: real cepstrum, complex cepstrum
    - Liftering: low-pass, high-pass, band-pass
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


# =============================================================================
# Filter Banks
# =============================================================================
def hz_to_mel(hz: float | NDArray) -> float | NDArray:
    """
    Convert frequency in Hz to Mel scale.

    The Mel scale is a perceptual scale of pitch. Two popular formulas exist:

    O'Shaughnessy (1987):  mel = 2595 * log10(1 + hz / 700)
    Slaney (1998):         linear below 1000 Hz, logarithmic above

    We use O'Shaughnessy's formula (standard in most implementations).

    Why Mel scale?
    --------------
    Human pitch perception is approximately logarithmic above ~1000 Hz.
    The Mel filter bank spaces filters according to this perception, giving
    high resolution at low frequencies (where formants are) and low resolution
    at high frequencies.

    For REPLAY DETECTION, this is actually a DISADVANTAGE: replay artifacts
    (speaker roll-off, high-freq distortion) are concentrated above 4 kHz
    where the Mel scale has poor resolution. This is why LFCC (linear scale)
    often outperforms MFCC for anti-spoofing.
    """
    # TODO: Implement in Week 2
    raise NotImplementedError("Implement in Week 2")


def mel_to_hz(mel: float | NDArray) -> float | NDArray:
    """Convert Mel scale back to Hz."""
    # TODO: Implement in Week 2
    raise NotImplementedError("Implement in Week 2")


def create_mel_filterbank(
    n_filters: int,
    n_fft: int,
    sr: int,
    f_min: float = 0.0,
    f_max: float | None = None,
) -> NDArray[np.float64]:
    """
    Create a Mel-spaced triangular filter bank.

    Parameters
    ----------
    n_filters : int
        Number of Mel filters (typically 20-40)
    n_fft : int
        FFT size
    sr : int
        Sample rate
    f_min, f_max : float
        Frequency range for the filter bank

    Returns
    -------
    filterbank : NDArray
        Filter bank matrix, shape (n_filters, n_fft // 2 + 1)
        Each row is one triangular filter in the frequency domain
    """
    # TODO: Implement in Week 2
    raise NotImplementedError("Implement in Week 2")


def create_linear_filterbank(
    n_filters: int,
    n_fft: int,
    sr: int,
    f_min: float = 0.0,
    f_max: float | None = None,
) -> NDArray[np.float64]:
    """
    Create a linearly-spaced triangular filter bank (for LFCC).

    Same structure as Mel filter bank, but filters are uniformly spaced
    in Hz rather than Mel. This gives equal weight to all frequency bands,
    including the high-frequency region where replay artifacts reside.
    """
    # TODO: Implement in Week 2
    raise NotImplementedError("Implement in Week 2")


# =============================================================================
# Cepstral Feature Extraction
# =============================================================================
def compute_mfcc(
    signal: NDArray[np.float64],
    sr: int = 16000,
    n_mfcc: int = 20,
    n_filters: int = 40,
    n_fft: int = 512,
    frame_length: int = 400,
    hop_length: int = 160,
) -> NDArray[np.float64]:
    """
    Compute Mel-Frequency Cepstral Coefficients from scratch.

    Pipeline:
        signal → pre-emphasis → framing → windowing → FFT → power spectrum
        → Mel filter bank → log → DCT → MFCC

    The DCT step is crucial: it decorrelates the filter bank energies,
    concentrating the spectral envelope information into a few coefficients.
    The first coefficient (c₀) represents overall energy.
    Coefficients c₁–c₁₂ capture the broad spectral shape (formants).
    Higher coefficients capture finer spectral detail.

    Parameters
    ----------
    signal : NDArray
        Input audio signal
    sr : int
        Sample rate
    n_mfcc : int
        Number of cepstral coefficients to return
    n_filters : int
        Number of Mel filters
    n_fft : int
        FFT size
    frame_length : int
        Frame length in samples
    hop_length : int
        Hop length in samples

    Returns
    -------
    mfcc : NDArray
        MFCC features, shape (num_frames, n_mfcc)
    """
    # TODO: Implement in Week 2
    raise NotImplementedError("Implement in Week 2")


def compute_lfcc(
    signal: NDArray[np.float64],
    sr: int = 16000,
    n_lfcc: int = 20,
    n_filters: int = 40,
    n_fft: int = 512,
    frame_length: int = 400,
    hop_length: int = 160,
) -> NDArray[np.float64]:
    """
    Compute Linear Frequency Cepstral Coefficients.

    Same pipeline as MFCC but with a linearly-spaced filter bank.
    This is the standard baseline feature for ASVspoof challenges
    because it gives equal resolution across all frequency bands.

    Returns
    -------
    lfcc : NDArray
        LFCC features, shape (num_frames, n_lfcc)
    """
    # TODO: Implement in Week 2
    raise NotImplementedError("Implement in Week 2")


# =============================================================================
# Cepstrum and Liftering (Core to Our Method)
# =============================================================================
def compute_real_cepstrum(
    signal: NDArray[np.float64],
    n_fft: int = 512,
) -> NDArray[np.float64]:
    """
    Compute the real cepstrum of a signal.

    The real cepstrum is defined as:
        ĉ[n] = IDFT{ log|DFT{x[n]}| }

    This is the foundation of homomorphic deconvolution. In the cepstral
    domain, convolution becomes addition:

        If y(t) = x(t) * h(t), then ĉ_y[n] = ĉ_x[n] + ĉ_h[n]

    This property allows us to SEPARATE the vocal source from the channel
    by operating in different quefrency regions.

    Parameters
    ----------
    signal : NDArray
        Input signal (one frame), shape (n_fft,)
    n_fft : int
        FFT size

    Returns
    -------
    cepstrum : NDArray
        Real cepstrum, shape (n_fft,)
        Index n is the "quefrency" (units of samples, interpretable as time)
    """
    # TODO: Implement in Week 2
    raise NotImplementedError("Implement in Week 2")


def lifter(
    cepstrum: NDArray[np.float64],
    cutoff_low: int,
    cutoff_high: int | None = None,
    mode: str = "bandpass",
) -> NDArray[np.float64]:
    """
    Apply a lifter (cepstral filter) to isolate quefrency components.

    Liftering is the cepstral equivalent of filtering. It selects
    specific quefrency ranges:

    - Low-pass lifter (mode='lowpass'):
        Keep quefrencies 0 to cutoff_low
        → Extracts smooth spectral envelope (vocal tract + device response)

    - High-pass lifter (mode='highpass'):
        Keep quefrencies above cutoff_low
        → Extracts pitch harmonics and fine spectral structure

    - Band-pass lifter (mode='bandpass'):
        Keep quefrencies between cutoff_low and cutoff_high
        → Extracts CHANNEL information (room impulse response)
        → THIS IS THE KEY OPERATION FOR OUR METHOD

    Parameters
    ----------
    cepstrum : NDArray
        Input cepstrum, shape (n_fft,) or (num_frames, n_fft)
    cutoff_low : int
        Lower quefrency cutoff (in samples)
    cutoff_high : int, optional
        Upper quefrency cutoff (for bandpass mode)
    mode : str
        'lowpass', 'highpass', or 'bandpass'

    Returns
    -------
    NDArray
        Liftered cepstrum (same shape as input)
    """
    # TODO: Implement in Week 2
    raise NotImplementedError("Implement in Week 2")
