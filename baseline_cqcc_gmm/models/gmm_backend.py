"""
Gaussian Mixture Model (GMM) Backend for ASVspoof Replay Attack Detection.

Implements two GMMs:
- lambda_bona : trained on genuine (bonafide) training frames
- lambda_spoof : trained on spoofed (replay) training frames

Log-Likelihood Ratio (LLR) scoring for utterance X = [x_1, ..., x_T]:
    LLR(X) = (1/T) * sum_{t=1}^T [ log p(x_t | lambda_bona) - log p(x_t | lambda_spoof) ]
"""

import os
from typing import Optional
import joblib
import numpy as np
from sklearn.mixture import GaussianMixture


class GMMReplayDetector:
    """
    Two-class GMM classifier for acoustic replay detection.
    """

    def __init__(
        self,
        n_components: int = 512,
        covariance_type: str = "diag",
        max_iter: int = 100,
        random_state: int = 42,
        n_init: int = 1,
        verbose: int = 1,
    ):
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.max_iter = max_iter
        self.random_state = random_state

        self.gmm_bona = GaussianMixture(
            n_components=n_components,
            covariance_type=covariance_type,
            max_iter=max_iter,
            random_state=random_state,
            n_init=n_init,
            verbose=verbose,
        )
        self.gmm_spoof = GaussianMixture(
            n_components=n_components,
            covariance_type=covariance_type,
            max_iter=max_iter,
            random_state=random_state,
            n_init=n_init,
            verbose=verbose,
        )
        self.is_fitted = False

    def fit(self, X_bona: np.ndarray, X_spoof: np.ndarray) -> "GMMReplayDetector":
        """
        Fit both genuine and spoof GMMs on pooled feature frames.

        Parameters
        ----------
        X_bona : np.ndarray
            Array of shape (N_bona_frames, D_features)
        X_spoof : np.ndarray
            Array of shape (N_spoof_frames, D_features)
        """
        print(f"Fitting Genuine GMM on {X_bona.shape[0]} frames (dim={X_bona.shape[1]})...")
        self.gmm_bona.fit(X_bona)

        print(f"Fitting Spoof GMM on {X_spoof.shape[0]} frames (dim={X_spoof.shape[1]})...")
        self.gmm_spoof.fit(X_spoof)

        self.is_fitted = True
        return self

    def score_utterance(self, X: np.ndarray) -> float:
        """
        Compute average frame Log-Likelihood Ratio (LLR) for utterance feature matrix X.

        Parameters
        ----------
        X : np.ndarray
            Array of shape (T_frames, D_features)

        Returns
        -------
        float
            LLR score. Higher score indicates greater likelihood of being genuine.
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before scoring.")

        log_prob_bona = self.gmm_bona.score_samples(X)   # Shape: (T,)
        log_prob_spoof = self.gmm_spoof.score_samples(X) # Shape: (T,)

        llr = np.mean(log_prob_bona - log_prob_spoof)
        return float(llr)

    def score_batch(self, feature_list: list[np.ndarray]) -> np.ndarray:
        """
        Score a list of utterance feature matrices.

        Parameters
        ----------
        feature_list : list of np.ndarray
            Each element has shape (T_i, D)

        Returns
        -------
        np.ndarray
            1-D array of LLR scores.
        """
        return np.array([self.score_utterance(X) for X in feature_list])

    def save(self, save_dir: str):
        """Save fitted GMM models to disk."""
        os.makedirs(save_dir, exist_ok=True)
        joblib.dump(self.gmm_bona, os.path.join(save_dir, "gmm_bona.joblib"))
        joblib.dump(self.gmm_spoof, os.path.join(save_dir, "gmm_spoof.joblib"))
        print(f"GMM models saved to {save_dir}")

    @classmethod
    def load(cls, save_dir: str) -> "GMMReplayDetector":
        """Load fitted GMM models from disk."""
        detector = cls()
        detector.gmm_bona = joblib.load(os.path.join(save_dir, "gmm_bona.joblib"))
        detector.gmm_spoof = joblib.load(os.path.join(save_dir, "gmm_spoof.joblib"))
        detector.n_components = detector.gmm_bona.n_components
        detector.is_fitted = True
        print(f"GMM models loaded from {save_dir}")
        return detector
