"""
Audio loading and preprocessing utilities for ASVspoof.
Works on both macOS (afconvert fallback) and Linux (ffmpeg/sox fallback).
"""

import numpy as np
import soundfile as sf
import subprocess
import os
import uuid

def load_wav(path: str, sr: int = 16000) -> np.ndarray:
    """
    Robust audio loader. Tries soundfile first, then platform-appropriate fallback.
    """
    try:
        waveform, file_sr = sf.read(path, dtype="float32")
        if file_sr != sr:
            raise ValueError(f"Expected sample rate {sr}, got {file_sr} for {path}")
    except Exception:
        # Fallback: try afconvert (macOS) then ffmpeg (Linux)
        tmp_wav = f"/tmp/{uuid.uuid4().hex}.wav"
        try:
            if os.path.exists("/usr/bin/afconvert"):
                # macOS native
                subprocess.check_call(
                    ["afconvert", "-f", "WAVE", "-d", "LEF32@16000", path, tmp_wav],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
            else:
                # Linux: use ffmpeg or sox
                subprocess.check_call(
                    ["ffmpeg", "-y", "-i", path, "-ar", str(sr), "-ac", "1",
                     "-f", "wav", tmp_wav],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
            waveform, _ = sf.read(tmp_wav, dtype="float32")
        except Exception as fallback_e:
            raise RuntimeError(f"Cannot decode {path}: {fallback_e}") from fallback_e
        finally:
            if os.path.exists(tmp_wav):
                os.remove(tmp_wav)

    # Ensure mono
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)
    return waveform

def pad_or_truncate(waveform: np.ndarray, target_length: int) -> np.ndarray:
    length = len(waveform)
    if length >= target_length:
        return waveform[:target_length]
    else:
        padded = np.zeros(target_length, dtype=waveform.dtype)
        padded[:length] = waveform
        return padded
