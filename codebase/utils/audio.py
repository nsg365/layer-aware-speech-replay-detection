"""
Audio loading and preprocessing utilities for ASVspoof 2017 V2.

All audio in this dataset is 16-bit PCM mono WAV at 16 kHz.
"""

import numpy as np
import soundfile as sf


def load_wav(path: str, sr: int = 16000) -> np.ndarray:
    """
    Load a WAV file and return as a 1-D float64 numpy array.

    Parameters
    ----------
    path : str
        Path to the .wav file.
    sr : int
        Expected sample rate. Raises ValueError if file SR differs.

    Returns
    -------
    np.ndarray
        1-D waveform array, dtype float64, values in [-1, 1].
    """
    waveform, file_sr = sf.read(path, dtype="float64")
    if file_sr != sr:
        raise ValueError(
            f"Expected sample rate {sr}, got {file_sr} for {path}"
        )
    # Ensure mono
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)
    return waveform


def pad_or_truncate(waveform: np.ndarray, target_length: int) -> np.ndarray:
    """
    Pad (with zeros) or truncate a waveform to a fixed length.

    Parameters
    ----------
    waveform : np.ndarray
        1-D waveform array.
    target_length : int
        Desired number of samples.

    Returns
    -------
    np.ndarray
        Waveform of exactly `target_length` samples.
    """
    length = len(waveform)
    if length >= target_length:
        return waveform[:target_length]
    else:
        padded = np.zeros(target_length, dtype=waveform.dtype)
        padded[:length] = waveform
        return padded
