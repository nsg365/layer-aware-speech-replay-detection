"""
divergence.py — Spectral Divergence Measures for Replay Detection
==================================================================

This module implements information-theoretic divergence measures between
spectral distributions. These serve as the detection criterion:

    Genuine speech → small divergence from reference channel
    Replay speech  → large divergence (extra channel distortion)

The Itakura-Saito divergence is the primary measure because it is the
natural distance for spectral envelopes (scale-invariant, penalises
spectral peaks correctly, and has deep connections to information geometry).

Module Structure:
    - Itakura-Saito divergence
    - KL divergence (for comparison)
    - Bhattacharyya distance (for comparison)
    - Log-spectral distance
    - Subband divergence vector computation
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def itakura_saito_divergence(
    p: NDArray[np.float64],
    q: NDArray[np.float64],
    eps: float = 1e-10,
) -> float:
    """
    Compute the Itakura-Saito (IS) divergence between two spectra.

    d_IS(P, Q) = (1/K) * Σ_k [ P(k)/Q(k) - log(P(k)/Q(k)) - 1 ]

    Properties:
    - d_IS(P, Q) ≥ 0, with equality iff P = Q
    - NOT symmetric: d_IS(P, Q) ≠ d_IS(Q, P)
    - Scale-invariant: d_IS(αP, αQ) = d_IS(P, Q)
    - Bregman divergence (connects to information geometry)
    - Penalises under-estimation of spectral peaks more than over-estimation

    Why IS for anti-spoofing?
    -------------------------
    1. It is the natural distance for power spectral densities
    2. It was originally designed for speech quality assessment
    3. It is related to the KL divergence between AR-modelled signals
    4. Replay channel distortions (peaks from speaker resonances, valleys
       from roll-off) are exactly what IS penalises most

    Parameters
    ----------
    p : NDArray
        Test spectrum (power spectral density), shape (K,)
    q : NDArray
        Reference spectrum (power spectral density), shape (K,)
    eps : float
        Small constant to prevent division by zero

    Returns
    -------
    float
        IS divergence (non-negative scalar)
    """
    # TODO: Implement in Week 7
    raise NotImplementedError("Implement in Week 7")


def kl_divergence(
    p: NDArray[np.float64],
    q: NDArray[np.float64],
    eps: float = 1e-10,
) -> float:
    """
    Compute KL divergence between two normalised spectra.

    d_KL(P || Q) = Σ_k P(k) * log(P(k) / Q(k))

    Requires P, Q to be probability distributions (sum to 1).
    We normalise internally.
    """
    # TODO: Implement in Week 7
    raise NotImplementedError("Implement in Week 7")


def log_spectral_distance(
    p: NDArray[np.float64],
    q: NDArray[np.float64],
    eps: float = 1e-10,
) -> float:
    """
    Compute log-spectral distance (LSD) between two spectra.

    LSD = sqrt( (1/K) * Σ_k [10*log10(P(k)/Q(k))]² )

    A simple, symmetric measure commonly used in speech coding.
    Included for comparison with IS divergence.
    """
    # TODO: Implement in Week 7
    raise NotImplementedError("Implement in Week 7")


def compute_subband_divergences(
    test_channel_spectra: list[NDArray[np.float64]],
    ref_channel_spectra: list[NDArray[np.float64]],
    divergence_fn: str = "itakura_saito",
) -> NDArray[np.float64]:
    """
    Compute divergence between test and reference channel spectra
    in each subband, producing the detection feature vector.

    This is the core detection function:
        d = [d_IS^(1), d_IS^(2), ..., d_IS^(B)]

    For genuine speech: all d_IS^(b) are small
    For replay speech:  d_IS^(b) are large, especially in subbands
                        where the replay device distorts most

    Parameters
    ----------
    test_channel_spectra : list of NDArray
        Estimated channel spectra per subband for the test utterance
    ref_channel_spectra : list of NDArray
        Reference channel spectra per subband (from enrollment)
    divergence_fn : str
        Which divergence to use: 'itakura_saito', 'kl', 'log_spectral'

    Returns
    -------
    divergence_vector : NDArray
        Per-subband divergences, shape (n_subbands,)
    """
    # TODO: Implement in Week 7
    raise NotImplementedError("Implement in Week 7")
