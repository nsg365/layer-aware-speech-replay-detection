"""
Evaluation metrics for ASVspoof Replay Attack Detection.

Implements the official vectorized cumulative sum DET curve and Equal Error Rate (EER)
calculation matching the ASVspoof challenge evaluation scripts (eval_metrics.py).
"""

from typing import Tuple
import os
import tempfile
import numpy as np

# Set MPLCONFIGDIR to avoid font cache rebuild issues in sandboxed/multiprocess runs
if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "btp_mpl")


def compute_det_curve(
    target_scores: np.ndarray, nontarget_scores: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute False Rejection Rate (FRR) and False Acceptance Rate (FAR)
    vectorized via cumulative sums, matching official ASVspoof eval_metrics.py.

    Parameters
    ----------
    target_scores : np.ndarray
        1-D array of scores for genuine (bonafide) trials.
    nontarget_scores : np.ndarray
        1-D array of scores for spoofed (replay) trials.

    Returns
    -------
    frr : np.ndarray
        False rejection rates for each threshold.
    far : np.ndarray
        False acceptance rates for each threshold.
    thresholds : np.ndarray
        Corresponding decision thresholds.
    """
    n_targets = len(target_scores)
    n_nontargets = len(nontarget_scores)

    if n_targets == 0 or n_nontargets == 0:
        raise ValueError("Both target_scores and nontarget_scores must be non-empty.")

    scores = np.concatenate((target_scores, nontarget_scores))
    labels = np.concatenate((np.ones(n_targets), np.zeros(n_nontargets)))

    # Sort in ascending order
    indices = np.argsort(scores, kind="mergesort")
    scores = scores[indices]
    labels = labels[indices]

    # Target trials with score < threshold are falsely rejected (Missed target)
    tar_trial_sums = np.cumsum(labels)
    # Nontarget trials with score >= threshold are falsely accepted (False alarm)
    nontar_trial_sums = n_nontargets - (np.arange(1, len(scores) + 1) - tar_trial_sums)

    frr = np.concatenate((np.atleast_1d(0.0), tar_trial_sums / n_targets))
    far = np.concatenate((np.atleast_1d(1.0), nontar_trial_sums / n_nontargets))
    thresholds = np.concatenate((np.atleast_1d(scores[0] - 1e-4), scores))

    return frr, far, thresholds


def compute_eer(
    target_scores: np.ndarray, nontarget_scores: np.ndarray
) -> Tuple[float, float]:
    """
    Compute Equal Error Rate (EER) in percentage and the corresponding threshold.

    Parameters
    ----------
    target_scores : np.ndarray
        1-D array of genuine trial scores.
    nontarget_scores : np.ndarray
        1-D array of spoof trial scores.

    Returns
    -------
    eer : float
        Equal Error Rate in percentage (e.g. 11.69 for 11.69%).
    threshold : float
        Threshold where FRR == FAR.
    """
    frr, far, thresholds = compute_det_curve(target_scores, nontarget_scores)

    # Find the threshold where FRR and FAR are closest
    abs_diffs = np.abs(frr - far)
    min_index = np.argmin(abs_diffs)

    eer = float(np.mean((frr[min_index], far[min_index])) * 100.0)
    threshold = float(thresholds[min_index])

    return eer, threshold


def plot_score_distribution(
    target_scores: np.ndarray,
    nontarget_scores: np.ndarray,
    eer: float,
    threshold: float,
    save_path: str,
    title: str = "Score Distribution",
):
    """Plot histogram of genuine vs spoof scores with EER threshold marked."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 5))
    plt.hist(
        target_scores,
        bins=50,
        alpha=0.6,
        color="forestgreen",
        label=f"Genuine (N={len(target_scores)})",
        density=True,
    )
    plt.hist(
        nontarget_scores,
        bins=50,
        alpha=0.6,
        color="crimson",
        label=f"Spoof (N={len(nontarget_scores)})",
        density=True,
    )
    plt.axvline(
        threshold,
        color="black",
        linestyle="--",
        linewidth=1.5,
        label=f"EER Thresh ({threshold:.3f}) | EER: {eer:.2f}%",
    )
    plt.xlabel("Log-Likelihood Ratio (LLR)")
    plt.ylabel("Density")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_det_curve(
    target_scores: np.ndarray,
    nontarget_scores: np.ndarray,
    eer: float,
    save_path: str,
    title: str = "Detection Error Tradeoff (DET)",
):
    """Plot DET curve on logarithmic scales."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frr, far, _ = compute_det_curve(target_scores, nontarget_scores)

    # Avoid 0 for log scaling
    far = np.clip(far, 1e-4, 1.0)
    frr = np.clip(frr, 1e-4, 1.0)

    plt.figure(figsize=(7, 7))
    plt.plot(far * 100.0, frr * 100.0, color="royalblue", lw=2, label=f"DET (EER = {eer:.2f}%)")
    plt.plot([0.01, 100], [0.01, 100], color="grey", linestyle="--", alpha=0.7, label="EER line")
    plt.scatter([eer], [eer], color="red", zorder=5, label=f"EER operating point ({eer:.2f}%)")

    plt.xscale("log")
    plt.yscale("log")
    plt.xlim([0.1, 100])
    plt.ylim([0.1, 100])
    plt.xlabel("False Acceptance Rate (%)")
    plt.ylabel("False Rejection Rate (%)")
    plt.title(title)
    plt.legend()
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
