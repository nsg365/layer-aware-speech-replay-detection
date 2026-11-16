"""
Shared row lists for review round 2 (revision2/): the rows of the paper's Table 3 (four models x training corpus)
and Table 5 (RLS) as of commit bd7d62c, with their run names and the score directory each run lives in.
Scores are read from outputs/cm_scores_logit first, then from revision/p*/scores.
"""
import os
import sys
import glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "revision", "step1"))
import common  # noqa: E402
from common import seeds  # noqa: E402

SCORE_DIRS = [common.SCORES] + sorted(glob.glob(os.path.join(ROOT, "revision", "p*", "scores")))
SB, OURS = "ecapa_sb_wavlm_L0-4_c512_trim40", "ecapa_wavlm_L0-4_c512_trim40"

TABLE3 = []
for model, base in [("ECAPA", SB), ("AASIST", "aasist_trim40_min360k"), ("LCNN", "lcnn_trim40_min360k"),
                    ("GMM", "cqccgmm_trim40")]:
    TABLE3 += [(f"{model} | 2019 PA", seeds(base, 5 if base == SB else 3)),
               (f"{model} | 2017 V2 train", seeds(f"train2017_{base}")),
               (f"{model} | ReMASC, 3k", seeds(f"trainremasc_{base}_n1507")),
               (f"{model} | ReMASC Core", seeds(f"trainremasc_{base}"))]

TABLE5 = [
    ("Reference: 2019 PA", seeds(OURS)),
    ("Reference: ReMASC Core", seeds(f"trainremasc_{OURS}")),
    ("Reference: 2017 V2 train (360k)", seeds(f"train2017_{OURS}_ep120")),
    ("Reference: 2017 V2 train + dev (360k)", seeds(f"train2017_{OURS}_trainplusdev_ep77")),
    ("Second hop only (control)", seeds(f"{OURS}_rlsonly_hop")),
    ("Non-linearity only", seeds(f"{OURS}_rlsonly_non")),
    ("Linear response only", seeds(f"{OURS}_rlsonly_lin")),
    ("  bass roll-off only", seeds(f"{OURS}_rlsonly_bas")),
    ("  treble roll-off only", seeds(f"{OURS}_rlsonly_tre")),
    ("  resonances only", seeds(f"{OURS}_rlsonly_pea")),
    ("  bass + treble roll-off", seeds(f"{OURS}_rlsonly_bastre")),
    ("  control: first-order high-pass", seeds(f"{OURS}_rlsonly_hig")),
    ("Linear + non-linearity", seeds(f"{OURS}_rlsonly_linnon")),
    ("Full RLS", seeds(f"{OURS}_rlsonly")),
    ("RawBoost instead of the loudspeaker", seeds(f"{OURS}_rlsonly_rawboost")),
    ("Measured headphones instead of the loudspeaker", seeds(f"{OURS}_rlsonly_meas1")),
    ("Half measured headphones, half RLS", seeds(f"{OURS}_rlsonly_meas0.5")),
    ("Small-loudspeaker ranges only", seeds(f"{OURS}_rlsonly_p4small")),
    ("Large-loudspeaker ranges only", seeds(f"{OURS}_rlsonly_p4large")),
    ("Full RLS, half worst-case", seeds(f"{OURS}_rlsonly_worst0.5")),
    ("Wider: bass to 40 Hz, treble rise", seeds(f"{OURS}_rlsonly_p9wide")),
    ("Wider + far-field room", seeds(f"{OURS}_rlsonly_p9wide_far")),
    ("2019 PA + RawBoost augmentation", seeds(f"{OURS}_rawboostaug")),
    ("2019 PA + RLS (added)", seeds(f"{OURS}_rlsadd")),
    ("ReMASC Core + RLS (added)", seeds(f"trainremasc_{OURS}_rlsadd")),
    ("Simulation only from ReMASC Core genuine clips", seeds(f"trainremasc_{OURS}_rlsonly")),
]
TESTS = ("2017_eval", "remasc_eval", "2021pa_hidden_trim", "2021pa_hidden_notrim")


def read_scores(run, test):
    """{clip: (label, log-odds)} from whichever score directory has the file, else None."""
    for d in SCORE_DIRS:
        common.SCORES = d
        sc = common.read_scores(run, test)
        if sc is not None:
            return sc
    return None
