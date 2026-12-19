import os, sys, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
sys.path.insert(0, ROOT + "/revision2"); sys.path.insert(0, ROOT + "/revision")
import common2
from common import Scored
common2.SCORE_DIRS.insert(0, ROOT + "/revision4/scores")
spk = {p[0]: p[2] for p in (l.split() for l in open(ROOT + "/outputs/meta/remasc_eval_meta.txt"))}
def seeds(b, n=3): return [b] + [f"{b}_seed{i}" for i in range(1, n)]
SB = "ecapa_sb_wavlm_L0-4_c512_trim40"
for name, runs in [("2019 PA", seeds(SB, 5)), ("2017 V2 train", seeds("train2017_" + SB)),
                   ("ReMASC Core", seeds("trainremasc_" + SB)), ("RLS sim only", seeds(SB + "_rlsonly")),
                   ("2017 V2 360k", seeds("train2017_" + SB + "_ep120")), ("2017 V2 train+dev", seeds("train2017_" + SB + "_trainplusdev_ep77"))]:
    f, n = [], []
    for r in runs:
        sc = common2.read_scores(r, "remasc_eval")
        if sc is None: print("missing", r); continue
        c = sorted(sc); y = np.array([sc[k][0] for k in c]); s = np.array([sc[k][1] for k in c])
        keep = np.array([spk[k] != "0" for k in c])
        f.append(Scored(s, y).eer()); n.append(Scored(s[keep], y[keep]).eer())
    print(f"{name:18s} {len(f)} all {np.mean(f):.2f}±{np.std(f,ddof=1):.2f}  noTTS {np.mean(n):.2f}±{np.std(n,ddof=1):.2f}")
