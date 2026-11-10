"""
Bootstrap confidence intervals for the EER and a paired bootstrap test between two systems scored on
the same clips. Resampling is stratified by class: genuine and replayed clips are resampled
separately, so every resample keeps the original class sizes.
"""
import numpy as np

from evaluation.metrics import compute_eer


def read_scores(path):
    """Score file from eval_ecapa.py --scores_dir: '<file_id> <label 1=genuine 0=replay> <score>'."""
    ids, labels, scores = [], [], []
    with open(path) as f:
        for line in f:
            fid, lab, s = line.split()
            ids.append(fid)
            labels.append(int(lab))
            scores.append(float(s))
    return np.array(ids), np.array(labels), np.array(scores)


def eer(labels, scores):
    return compute_eer(scores[labels == 1], scores[labels == 0])[0]


def _resample(labels, n_boot, seed):
    rng = np.random.default_rng(seed)
    gen, spf = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    for _ in range(n_boot):
        yield np.concatenate((rng.choice(gen, len(gen)), rng.choice(spf, len(spf))))


def eer_ci(labels, scores, n_boot=1000, seed=0, alpha=0.05):
    """EER and its percentile bootstrap (1 - alpha) interval, all in %."""
    boots = np.array([eer(labels[i], scores[i]) for i in _resample(labels, n_boot, seed)])
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return eer(labels, scores), float(lo), float(hi)


def paired_test(labels, scores_a, scores_b, n_boot=1000, seed=0, alpha=0.05):
    """
    EER(a) - EER(b) on the same clips, its bootstrap interval, and a two-sided p-value: twice the
    share of resamples on the far side of zero (floored at 1/n_boot).
    """
    diffs = np.array([eer(labels[i], scores_a[i]) - eer(labels[i], scores_b[i])
                      for i in _resample(labels, n_boot, seed)])
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    p = 2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0))
    return (eer(labels, scores_a) - eer(labels, scores_b), float(lo), float(hi),
            float(max(min(p, 1.0), 1.0 / n_boot)))
