"""
evaluation.py — Evaluation Metrics for Anti-Spoofing Systems
=============================================================

Implements the standard evaluation metrics used in the ASVspoof challenge:
    - Equal Error Rate (EER)
    - t-DCF (tandem Detection Cost Function)
    - DET curves
    - Confusion matrix, Precision, Recall, F1

All metrics are implemented from scratch for full understanding.

Module Structure:
    - Score-level metrics: EER, min t-DCF
    - Curve plotting: DET, ROC
    - Threshold-based metrics: confusion matrix, precision, recall, F1
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def compute_eer(
    genuine_scores: NDArray[np.float64],
    spoof_scores: NDArray[np.float64],
) -> tuple[float, float]:
    """
    Compute Equal Error Rate (EER).

    EER is the operating point where:
        FAR(τ) = FRR(τ)

    where:
        FAR(τ) = P(score ≥ τ | spoof)    — False Acceptance Rate
        FRR(τ) = P(score < τ | genuine)   — False Rejection Rate

    Implementation:
    1. Combine all scores and sort
    2. For each threshold τ, compute FAR and FRR
    3. Find the threshold where FAR ≈ FRR (interpolate if needed)

    Parameters
    ----------
    genuine_scores : NDArray
        Scores for genuine utterances (higher = more likely genuine)
    spoof_scores : NDArray
        Scores for spoofed utterances

    Returns
    -------
    eer : float
        Equal Error Rate (between 0 and 1)
    threshold : float
        Threshold at which EER is achieved

    Notes
    -----
    Computational complexity: O(N log N) where N = total number of scores
    (dominated by sorting)
    """
    # TODO: Implement in Week 3
    raise NotImplementedError("Implement in Week 3")


def compute_det_curve(
    genuine_scores: NDArray[np.float64],
    spoof_scores: NDArray[np.float64],
) -> tuple[NDArray, NDArray, NDArray]:
    """
    Compute Detection Error Trade-off (DET) curve.

    Returns FRR and FAR at all thresholds for plotting.

    Returns
    -------
    frr : NDArray
        False Rejection Rates
    far : NDArray
        False Acceptance Rates
    thresholds : NDArray
        Corresponding thresholds
    """
    # TODO: Implement in Week 3
    raise NotImplementedError("Implement in Week 3")


def compute_min_tdcf(
    cm_genuine_scores: NDArray[np.float64],
    cm_spoof_scores: NDArray[np.float64],
    asv_genuine_scores: NDArray[np.float64] | None = None,
    asv_spoof_scores: NDArray[np.float64] | None = None,
    cost_model: dict | None = None,
) -> tuple[float, float]:
    """
    Compute minimum tandem Detection Cost Function (min t-DCF).

    The t-DCF evaluates the CM in the context of a downstream ASV system.
    If ASV scores are not provided, uses the default ASV error rates
    from the ASVspoof 2019 evaluation plan.

    Parameters
    ----------
    cm_genuine_scores, cm_spoof_scores : NDArray
        Countermeasure scores
    asv_genuine_scores, asv_spoof_scores : NDArray, optional
        ASV system scores (use defaults if not provided)
    cost_model : dict, optional
        Cost parameters. Defaults to ASVspoof 2019 values.

    Returns
    -------
    min_tdcf : float
        Minimum t-DCF value
    threshold : float
        CM threshold at which min t-DCF is achieved
    """
    # TODO: Implement in Week 3
    raise NotImplementedError("Implement in Week 3")
