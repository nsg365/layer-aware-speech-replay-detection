"""
Shared code for the Step 1 re-analyses: score files, cluster labels (speakers, replay configurations),
weighted EER (for cluster bootstrap resamples) and the ASVspoof 2019 t-DCF. Reads only files already in
outputs/ and the protocols; no audio, no training.
"""
import os
import collections
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCORES = os.path.join(ROOT, "outputs", "cm_scores_logit")
ASV = os.path.join(ROOT, "outputs", "asv_trial_scores")
TESTS = ("2017_eval", "remasc_eval", "2021pa_hidden_trim", "2021pa_hidden_notrim", "2019_dev")


def seeds(run, n=3):
    return [run] + [f"{run}_seed{i}" for i in range(1, n)]


def read_scores(run, test):
    """{clip: (label 1 genuine / 0 replay, log-odds score)} or None if the file does not exist."""
    path = os.path.join(SCORES, f"{run}__{test}.txt")
    if not os.path.exists(path):
        return None
    out = {}
    for line in open(path):
        a = line.split()
        out[a[0]] = (int(a[1]), float(a[2]))
    return out


def clusters(test):
    """{clip: (speaker, replay configuration or None)} for the test set."""
    out = {}
    if test == "2017_eval":
        for line in open(os.path.join(ROOT, "protocol_V2", "ASVspoof2017_V2_eval.trl.txt")):
            p = line.split()
            cfg = None if p[1] == "genuine" else "-".join(p[4:7])
            out[os.path.splitext(p[0])[0]] = (p[2], cfg)
    elif test == "remasc_eval":
        for line in open(os.path.join(ROOT, "outputs", "meta", "remasc_eval_meta.txt")):
            p = line.split()
            out[p[0]] = (p[2], None)
    elif test.startswith("2021pa_hidden_"):
        trim = test.rsplit("_", 1)[1]
        for line in open(os.path.join(ROOT, "outputs", "meta", "pa2021_hidden_meta.txt")):
            p = line.split()
            if p[10] == trim:
                out[p[1]] = (p[0], None)
    elif test == "2019_dev":
        path = os.path.join(ROOT, "ASVspoof2019_PA", "PA", "ASVspoof2019_PA_cm_protocols",
                            "ASVspoof2019.PA.cm.dev.trl.txt")
        for line in open(path):
            p = line.split()
            out[p[1]] = (p[0], None)
    else:
        raise ValueError(test)
    return out


class TestSet:
    """Clips of one test set in a fixed order, with integer cluster indices for fast resampling."""

    def __init__(self, test, clips):
        meta = clusters(test)
        missing = [c for c in clips if c not in meta]
        if missing:
            raise ValueError(f"{test}: {len(missing)} clips without cluster labels, e.g. {missing[:3]}")
        self.test, self.clips = test, list(clips)
        spk = [meta[c][0] for c in self.clips]
        cfg = [meta[c][1] for c in self.clips]
        self.spk_names = sorted(set(spk))
        self.spk = np.array([self.spk_names.index(s) for s in spk])
        names = sorted({c for c in cfg if c is not None})
        self.cfg_names = names
        idx = {c: i for i, c in enumerate(names)}
        self.cfg = np.array([idx[c] if c is not None else -1 for c in cfg])  # -1: genuine, no configuration

    def resample_weights(self, rng, by_config):
        """Clip weights for one two-way (speaker x configuration) cluster bootstrap resample."""
        ws = np.bincount(rng.integers(len(self.spk_names), size=len(self.spk_names)),
                         minlength=len(self.spk_names))[self.spk].astype(float)
        if by_config and self.cfg_names:
            wc = np.bincount(rng.integers(len(self.cfg_names), size=len(self.cfg_names)),
                             minlength=len(self.cfg_names))
            ws = ws * np.where(self.cfg >= 0, wc[np.maximum(self.cfg, 0)], 1)
        return ws


class Scored:
    """One system (one seed) on one test set: scores sorted once, EER for any clip weights."""

    def __init__(self, scores, labels):
        order = np.argsort(scores, kind="mergesort")
        self.order, self.s, self.y = order, scores[order], labels[order]
        # positions where a new distinct score starts (thresholds between ties are not allowed)
        self.cut = np.r_[0, np.flatnonzero(np.diff(self.s)) + 1]

    def eer(self, w=None):
        """EER (%) with optional clip weights (in the original clip order), as in sasv_eval.eer_threshold:
        the ROC point minimising |FNR - FPR|, reported as their mean."""
        w = np.ones(len(self.s)) if w is None else w[self.order]
        pos, neg = w * (self.y == 1), w * (self.y == 0)
        P, N = pos.sum(), neg.sum()
        if P == 0 or N == 0:
            return np.nan
        # threshold at each distinct score: accept scores >= threshold
        cpos = np.r_[0, np.cumsum(pos)][self.cut]   # positives strictly below the threshold
        cneg = np.r_[0, np.cumsum(neg)][self.cut]
        fnr, fpr = cpos / P, (N - cneg) / N
        fnr, fpr = np.r_[fnr, 1.0], np.r_[fpr, 0.0]   # threshold above every score
        i = np.argmin(np.abs(fnr - fpr))
        return 50.0 * (fnr[i] + fpr[i])


def load_system(runs, test, n_seeds=None):
    """Seeds of a system on a test set: (common clip list, [Scored per seed], labels) or None."""
    per = [read_scores(r, test) for r in runs]
    per = [p for p in per if p is not None]
    if not per:
        return None
    return per


# ---------------------------------------------------------------------------------------------
# ASVspoof 2019 t-DCF (Kinnunen et al. 2018; constants of the ASVspoof 2019 evaluation package)
# ---------------------------------------------------------------------------------------------
COST = {"Pspoof": 0.05, "Cmiss_asv": 1, "Cfa_asv": 10, "Cmiss_cm": 1, "Cfa_cm": 10}
COST["Ptar"] = (1 - COST["Pspoof"]) * 0.99
COST["Pnon"] = (1 - COST["Pspoof"]) * 0.01


def asv_error_rates(test, threshold):
    """Pmiss_asv, Pfa_asv, Pmiss_spoof_asv of the ASV system at a fixed threshold."""
    kinds, scores = [], []
    for line in open(os.path.join(ASV, f"{test}.txt")):
        _, _, k, s = line.split()
        kinds.append(k); scores.append(float(s))
    kinds, scores = np.array(kinds), np.array(scores)
    return ((scores[kinds == "target"] < threshold).mean(), (scores[kinds == "nontarget"] >= threshold).mean(),
            (scores[kinds == "spoof"] < threshold).mean())


def min_tdcf(cm_scores, cm_labels, asv_rates):
    """Normalised minimum t-DCF over CM thresholds (ASVspoof 2019 formulation)."""
    pmiss_asv, pfa_asv, pmiss_spoof_asv = asv_rates
    c = COST
    C1 = c["Ptar"] * (c["Cmiss_cm"] - c["Cmiss_asv"] * pmiss_asv) - c["Pnon"] * c["Cfa_asv"] * pfa_asv
    C2 = c["Cfa_cm"] * c["Pspoof"] * (1 - pmiss_spoof_asv)
    if C1 < 0 or C2 < 0:
        raise ValueError("negative t-DCF coefficient: ASV error rates too high")
    bona, spoof = np.sort(cm_scores[cm_labels == 1]), np.sort(cm_scores[cm_labels == 0])
    thr = np.r_[-np.inf, np.unique(np.r_[bona, spoof]), np.inf]
    pmiss_cm = np.searchsorted(bona, thr, side="left") / len(bona)          # bona fide below threshold
    pfa_cm = 1 - np.searchsorted(spoof, thr, side="left") / len(spoof)     # spoof at or above threshold
    tdcf = C1 * pmiss_cm + C2 * pfa_cm
    return float(tdcf.min() / min(C1, C2))
