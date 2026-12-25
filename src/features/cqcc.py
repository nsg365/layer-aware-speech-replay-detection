"""
Constant Q Cepstral Coefficients (CQCC) feature extraction.

Faithful Python implementation of the enhanced ASVspoof 2017 V2 baseline
(Delgado et al., Odyssey 2018; Todisco et al., Interspeech 2016).

Pipeline:
1. CQT (Constant Q Transform) with geometric frequency bins
2. Log-power spectrum
3. Uniform frequency resampling (from geometric scale to uniform/linear scale)
4. DCT-II along uniform frequency axis to obtain cepstral coefficients
5. Optional CQT domain frame log-energy
6. Static + Delta + Delta-Delta features
7. Optional utterance-level CMVN (Cepstral Mean and Variance Normalization)
"""

import numpy as np
import librosa
from scipy.interpolate import interp1d
from scipy.fftpack import dct


def extract_cqcc(
    y: np.ndarray,
    sr: int = 16000,
    fmin: float = 15.625,
    fmax: float = 8000.0,
    bins_per_octave: int = 96,
    num_octaves: int = 9,
    hop_length: int = 256,
    resample_density: int = 16,
    n_ceps: int = 19,
    include_energy: bool = True,
    delta_width: int = 5,
    apply_cmvn: bool = True,
) -> np.ndarray:
    """
    Extract CQCC features from audio signal.

    Parameters
    ----------
    y : np.ndarray
        1-D audio waveform array (sampled at sr).
    sr : int
        Sample rate (default: 16000).
    fmin : float
        Minimum frequency for CQT in Hz (default: 15.625 Hz = 8000 / 2^9).
    fmax : float
        Maximum frequency for CQT in Hz (default: 8000.0).
    bins_per_octave : int
        Bins per octave for CQT (default: 96).
    num_octaves : int
        Number of octaves to analyze (default: 9).
    hop_length : int
        Hop length in samples for CQT (default: 256).
    resample_density : int
        Sampling density in the first octave for uniform resampling (default: 16).
    n_ceps : int
        Number of static cepstral coefficients to keep (default: 19, corresponding to C1-C19).
    include_energy : bool
        Whether to append CQT frame log-energy as 20th static coefficient (default: True).
    delta_width : int
        Filter width for delta and delta-delta computation (default: 5).
    apply_cmvn : bool
        Whether to apply utterance-level CMVN (default: True).

    Returns
    -------
    np.ndarray
        CQCC feature matrix of shape (T_frames, D_features).
        Typically (T, 60) when n_ceps=19, include_energy=True (20*3 = 60).
    """
    n_bins = bins_per_octave * num_octaves

    # Ensure float64
    y = y.astype(np.float64)

    import warnings

    # 1. Constant Q Transform
    # librosa.cqt computes complex STFT-like representation with variable window lengths
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        cqt_complex = librosa.cqt(
            y,
            sr=sr,
            fmin=fmin,
            n_bins=n_bins,
            bins_per_octave=bins_per_octave,
            hop_length=hop_length,
            scale=True,
        )
    cqt_power = np.abs(cqt_complex) ** 2  # Shape: (K, T)
    log_cqt_power = np.log(cqt_power + 1e-10)

    # 2. Geometric to Uniform Frequency Resampling
    # Geometric frequencies of CQT bins: f_k = fmin * 2^(k / B)
    f_geom = fmin * (2.0 ** (np.arange(n_bins) / bins_per_octave))
    # Number of uniform frequency points
    num_uniform_points = int(resample_density * (2.0 ** num_octaves - 1.0))
    f_uniform = np.linspace(f_geom[0], f_geom[-1], num=num_uniform_points)

    # Cubic interpolation across frequency axis (axis=0)
    interp_func = interp1d(
        f_geom, log_cqt_power, axis=0, kind="cubic", fill_value="extrapolate"
    )
    uniform_spec = interp_func(f_uniform)  # Shape: (K_uniform, T)

    # 3. Discrete Cosine Transform (DCT Type-II with orthogonal normalization)
    cepstrum = dct(uniform_spec, type=2, axis=0, norm="ortho")  # Shape: (K_uniform, T)

    # Keep static coefficients C1 to C_n (indices 1 to n_ceps inclusive, dropping C0)
    static_cqcc = cepstrum[1 : n_ceps + 1, :]  # Shape: (n_ceps, T)

    # 4. Optional CQT Domain Frame Log-Energy (Parseval's relation)
    # log E(n) = log( (1/K) * sum_{k=1}^K |X_CQ(k,n)|^2 )
    if include_energy:
        log_energy = np.log(np.mean(cqt_power, axis=0, keepdims=True) + 1e-10)
        static_features = np.vstack([static_cqcc, log_energy])  # Shape: (n_ceps + 1, T)
    else:
        static_features = static_cqcc

    # 5. Delta and Delta-Delta (Acceleration) Computation
    delta = librosa.feature.delta(static_features, order=1, width=delta_width)
    delta_delta = librosa.feature.delta(static_features, order=2, width=delta_width)

    # Concatenate [Static, Delta, Delta-Delta]
    # Shape: (3 * D_static, T) -> transpose to (T, 3 * D_static)
    features = np.vstack([static_features, delta, delta_delta]).T

    # 6. Utterance-level Cepstral Mean and Variance Normalization (CMVN)
    if apply_cmvn:
        mean = np.mean(features, axis=0, keepdims=True)
        std = np.std(features, axis=0, keepdims=True) + 1e-8
        features = (features - mean) / std

    return features
