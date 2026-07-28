"""
detector.py — Replay Detection Decision Module
================================================

Combines channel estimation with divergence-based scoring to produce
a genuine/replay decision.

Two detection approaches:
1. GMM-based: Train separate GMMs on genuine and replay channel features,
   use log-likelihood ratio as score (baseline, Week 6)
2. Divergence-based: Compare test channel spectrum against reference via
   IS divergence, use weighted subband divergence as score (novel, Week 8)

Module Structure:
    - Reference model: compute enrollment statistics
    - GMM detector: train and score
    - Divergence detector: compute divergence score
    - Decision: threshold-based accept/reject
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


class ReplayDetector:
    """
    Complete replay detection system.

    Usage:
        detector = ReplayDetector(n_subbands=6, method='divergence')
        detector.enroll(genuine_utterances)     # enrollment phase
        score = detector.score(test_utterance)  # verification phase
        decision = detector.decide(score)       # accept or reject
    """

    def __init__(
        self,
        n_subbands: int = 6,
        method: str = "divergence",
        threshold: float | None = None,
    ):
        """
        Parameters
        ----------
        n_subbands : int
            Number of frequency subbands for channel estimation
        method : str
            'gmm': GMM log-likelihood ratio
            'divergence': IS divergence-based scoring
        threshold : float, optional
            Decision threshold. If None, must be set via calibration.
        """
        self.n_subbands = n_subbands
        self.method = method
        self.threshold = threshold
        self.reference_channel = None  # Set during enrollment
        self.subband_weights = None    # Learned from training data

    def enroll(self, genuine_utterances: list[NDArray[np.float64]], sr: int = 16000) -> None:
        """
        Enrollment phase: compute reference channel statistics
        from a set of genuine utterances.

        For each genuine utterance:
        1. Estimate subband channel spectra
        2. Average across utterances to get reference channel

        The reference represents what a "genuine channel" looks like
        for this specific speaker + environment.
        """
        # TODO: Implement in Week 8
        raise NotImplementedError("Implement in Week 8")

    def score(self, test_utterance: NDArray[np.float64], sr: int = 16000) -> float:
        """
        Compute detection score for a test utterance.

        1. Estimate subband channel spectra for test utterance
        2. Compute IS divergence against reference in each subband
        3. Compute weighted sum of subband divergences

        Returns
        -------
        score : float
            Detection score. Higher = more likely replay.
        """
        # TODO: Implement in Week 8
        raise NotImplementedError("Implement in Week 8")

    def decide(self, score: float) -> str:
        """
        Make accept/reject decision based on score and threshold.

        Returns
        -------
        decision : str
            'genuine' if score < threshold, 'replay' otherwise
        """
        if self.threshold is None:
            raise ValueError("Threshold not set. Run calibrate() first.")
        return "genuine" if score < self.threshold else "replay"

    def calibrate(
        self,
        genuine_scores: NDArray[np.float64],
        spoof_scores: NDArray[np.float64],
    ) -> float:
        """
        Set threshold to achieve EER on a development set.

        Returns
        -------
        threshold : float
            Calibrated decision threshold
        """
        # TODO: Implement in Week 8
        raise NotImplementedError("Implement in Week 8")
