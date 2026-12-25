import numpy as np
import librosa
import warnings

def extract_log_cqt(
    y: np.ndarray,
    sr: int = 16000,
    fmin: float = 15.625,
    bins_per_octave: int = 48, # 48 bins per octave is common for LCNN
    num_octaves: int = 9,
    hop_length: int = 256
) -> np.ndarray:
    """
    Extract log-power Constant Q Transform (CQT) for LCNN.
    Returns: np.ndarray of shape (freq_bins, time_frames)
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        C = np.abs(librosa.cqt(
            y,
            sr=sr,
            fmin=fmin,
            n_bins=bins_per_octave * num_octaves, # 48 * 9 = 432 bins
            bins_per_octave=bins_per_octave,
            hop_length=hop_length,
            window='hann'
        ))
    
    log_C = librosa.amplitude_to_db(C, ref=np.max)
    return log_C
