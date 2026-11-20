"""
Round 3: shared analysis code. Score files are looked up in every known score directory (outputs/, revision/p*,
revision2/*, revision3/e*); EERs and paired cluster-bootstrap differences exactly as in the paper (revision/step1/
common.py: 1,000 resamples, seed 20261114, seeds pooled; 2017 V2 Eval: speakers x replay configurations; ReMASC:
speakers; 2021 PA: speakers). ReplayDF uses the setup bootstrap of revision3/e1/e1_analysis.py.
"""
import os
import sys
import glob
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "revision", "step1"))
import common
from common import seeds, Scored, TestSet

B, SEED = 1000, 20261114
DIRS = ([os.path.join(ROOT, "outputs", "cm_scores_logit")] + sorted(glob.glob(os.path.join(ROOT, "revision", "p*", "scores")))
        + sorted(glob.glob(os.path.join(ROOT, "revision2", "*", "scores*"))) + sorted(glob.glob(os.path.join(ROOT, "revision3", "e*", "scores"))))
SB, OURS = "ecapa_sb_wavlm_L0-4_c512_trim40", "ecapa_wavlm_L0-4_c512_trim40"


def read(run, test):
    for d in DIRS:
        p = os.path.join(d, f"{run}__{test}.txt")
        if os.path.exists(p):
            return {l.split()[0]: (int(l.split()[1]), float(l.split()[2])) for l in open(p)}
    raise FileNotFoundError(f"{run}__{test}")


def system(runs, test, clips=None):
    per = [read(r, test) for r in runs]
    clips = clips or sorted(set.intersection(*[set(p) for p in per]))
    y = np.array([per[0][c][0] for c in clips])
    return clips, y, [Scored(np.array([p[c][1] for c in clips]), y) for p in per]


def eer_stats(runs, test):
    _, _, sc = system(runs, test)
    e = [s.eer() for s in sc]
    return {"mean": round(float(np.mean(e)), 2), "sd": round(float(np.std(e, ddof=1)), 2) if len(e) > 1 else None,
            "seeds": [round(v, 2) for v in e], "n": len(e)}


def paired(a_runs, b_runs, test):
    """A - B (seed means), its 95 % interval and two-sided p, cluster bootstrap shared by both systems."""
    per_a = [read(r, test) for r in a_runs]; per_b = [read(r, test) for r in b_runs]
    clips = sorted(set.intersection(*[set(p) for p in per_a + per_b]))
    ts = TestSet(test, clips)
    y = np.array([per_a[0][c][0] for c in clips])
    sa = [Scored(np.array([p[c][1] for c in clips]), y) for p in per_a]
    sb = [Scored(np.array([p[c][1] for c in clips]), y) for p in per_b]
    rng = np.random.default_rng(SEED)
    d = []
    for _ in range(B):
        w = ts.resample_weights(rng, by_config=(test == "2017_eval"))
        d.append(np.mean([s.eer(w) for s in sa]) - np.mean([s.eer(w) for s in sb]))
    d = np.array(d); p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    diff = np.mean([s.eer() for s in sa]) - np.mean([s.eer() for s in sb])
    return {"diff": round(float(diff), 2), "ci": [round(float(np.percentile(d, 2.5)), 2), round(float(np.percentile(d, 97.5)), 2)],
            "p": "< 0.002" if p == 0 else f"{p:.3f}", "significant": bool(np.percentile(d, 2.5) > 0 or np.percentile(d, 97.5) < 0)}
