#!/usr/bin/env python3
"""
Comparative Spectrogram & Acoustic Analysis Script for Speech Replay Detection.
Dataset: ASVspoof 2017 Version 2.0 (Physical Access / Replay Attack).

This script compares a genuine speech utterance against its matching replayed spoof
counterpart (same speaker, same spoken phrase) and plots:
1. Time-domain waveforms
2. Log-magnitude Short-Time Fourier Transform (STFT) spectrograms (0 - 8 kHz)
3. Power Spectral Density (PSD) via Welch's method
4. Differential Spectral Energy (Spoof - Genuine in dB)
"""

import os
import wave
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import signal
import pandas as pd


def load_wav(filepath):
    """Load a 16-bit mono PCM WAV file and normalize to float in [-1.0, 1.0]."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Audio file not found: {filepath}")
    with wave.open(filepath, 'rb') as wf:
        sr = wf.getframerate()
        nframes = wf.getnframes()
        data = wf.readframes(nframes)
        audio = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
    return audio, sr


def plot_comparison(gen_path, spf_path, output_png='spectrogram_comparison.png', title_extra=""):
    gen_audio, sr_gen = load_wav(gen_path)
    spf_audio, sr_spf = load_wav(spf_path)
    
    assert sr_gen == sr_spf, f"Sample rate mismatch: {sr_gen} vs {sr_spf}"
    sr = sr_gen
    
    dur_gen = len(gen_audio) / sr
    dur_spf = len(spf_audio) / sr
    max_dur = max(dur_gen, dur_spf)
    
    # STFT Parameters
    nperseg = 512   # 32 ms window at 16 kHz
    noverlap = 384  # 75% overlap (8 ms hop)
    
    f_gen, t_gen, Sxx_gen = signal.spectrogram(gen_audio, fs=sr, window='hann', nperseg=nperseg, noverlap=noverlap)
    f_spf, t_spf, Sxx_spf = signal.spectrogram(spf_audio, fs=sr, window='hann', nperseg=nperseg, noverlap=noverlap)
    
    # Log magnitude in dB
    Sxx_gen_db = 10 * np.log10(np.maximum(Sxx_gen, 1e-10))
    Sxx_spf_db = 10 * np.log10(np.maximum(Sxx_spf, 1e-10))
    
    # Power Spectral Density (PSD)
    f_psd_gen, Pxx_gen = signal.welch(gen_audio, fs=sr, nperseg=1024)
    f_psd_spf, Pxx_spf = signal.welch(spf_audio, fs=sr, nperseg=1024)
    
    fig, axes = plt.subplots(3, 2, figsize=(14, 10), gridspec_kw={'height_ratios': [1, 2, 1.2]})
    fig.suptitle(f"Acoustic Replay Attack Comparison {title_extra}", fontsize=14, fontweight='bold', y=0.99)
    
    # 1. Waveforms
    t_axis_gen = np.linspace(0, dur_gen, len(gen_audio))
    t_axis_spf = np.linspace(0, dur_spf, len(spf_audio))
    
    axes[0, 0].plot(t_axis_gen, gen_audio, color='#184C78', lw=0.8)
    axes[0, 0].set_title(f'Genuine Waveform ({os.path.basename(gen_path)})', fontsize=11, fontweight='bold')
    axes[0, 0].set_ylabel('Amplitude')
    axes[0, 0].set_xlim(0, max_dur)
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].plot(t_axis_spf, spf_audio, color='#C62828', lw=0.8)
    axes[0, 1].set_title(f'Replayed Spoof Waveform ({os.path.basename(spf_path)})', fontsize=11, fontweight='bold')
    axes[0, 1].set_ylabel('Amplitude')
    axes[0, 1].set_xlim(0, max_dur)
    axes[0, 1].grid(True, alpha=0.3)
    
    # 2. Spectrograms
    im1 = axes[1, 0].pcolormesh(t_gen, f_gen, Sxx_gen_db, shading='gouraud', cmap='inferno', vmin=-80, vmax=0)
    axes[1, 0].set_title('Genuine Log-Spectrogram (Clean Formants & Silence)', fontsize=11, fontweight='bold')
    axes[1, 0].set_ylabel('Frequency (Hz)')
    axes[1, 0].set_ylim(0, 8000)
    fig.colorbar(im1, ax=axes[1, 0], format='%+2.0f dB')
    
    im2 = axes[1, 1].pcolormesh(t_spf, f_spf, Sxx_spf_db, shading='gouraud', cmap='inferno', vmin=-80, vmax=0)
    axes[1, 1].set_title('Replayed Log-Spectrogram (High-Freq Roll-Off & Reverb)', fontsize=11, fontweight='bold')
    axes[1, 1].set_ylabel('Frequency (Hz)')
    axes[1, 1].set_ylim(0, 8000)
    fig.colorbar(im2, ax=axes[1, 1], format='%+2.0f dB')
    
    # 3. PSD Comparison
    axes[2, 0].plot(f_psd_gen, 10*np.log10(Pxx_gen), label='Genuine', color='#184C78', lw=1.6)
    axes[2, 0].plot(f_psd_spf, 10*np.log10(Pxx_spf), label='Replayed Spoof', color='#C62828', lw=1.6, ls='--')
    axes[2, 0].set_title('Power Spectral Density (PSD) Comparison', fontsize=11, fontweight='bold')
    axes[2, 0].set_xlabel('Frequency (Hz)')
    axes[2, 0].set_ylabel('Power/Freq (dB/Hz)')
    axes[2, 0].set_xlim(0, 8000)
    axes[2, 0].grid(True, alpha=0.3)
    axes[2, 0].legend()
    
    # 4. Spectral Difference (Replay - Genuine in dB)
    min_len = min(len(Pxx_gen), len(Pxx_spf))
    diff_psd = 10*np.log10(Pxx_spf[:min_len]) - 10*np.log10(Pxx_gen[:min_len])
    axes[2, 1].plot(f_psd_gen[:min_len], diff_psd, color='#2E7D32', lw=1.6)
    axes[2, 1].axhline(0, color='black', lw=0.8, ls=':')
    axes[2, 1].set_title('Spectral Energy Difference [Spoof - Genuine] (dB)', fontsize=11, fontweight='bold')
    axes[2, 1].set_xlabel('Frequency (Hz)')
    axes[2, 1].set_ylabel('Difference (dB)')
    axes[2, 1].set_xlim(0, 8000)
    axes[2, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_png, dpi=300)
    print(f"[✓] Saved comparative plot to: {output_png}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Plot Genuine vs Replayed Audio Spectrograms")
    parser.add_argument('--genuine', type=str, default='ASVspoof2017_V2_train/T_1000001.wav', help='Path to genuine WAV')
    parser.add_argument('--spoof', type=str, default='ASVspoof2017_V2_train/T_1001509.wav', help='Path to spoof WAV')
    parser.add_argument('--output', type=str, default='spectrogram_comparison_M0002_S05.png', help='Output PNG image path')
    
    args = parser.parse_args()
    plot_comparison(args.genuine, args.spoof, args.output)
