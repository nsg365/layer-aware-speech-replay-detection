"""
Round 3, T1/E4: the Section 5.2 comparison "iPod-trained detector vs small-loudspeaker RLS on 2017 V2's laptop,
tablet and phone speakers" with the 3 seeds of E4 (it used seed 0 only, revision2/b1). All genuine clips against
that group's replays; cluster bootstrap as the paper (speakers x configurations, 1,000 resamples, seed 20261114).
  btp7thSem/bin/python revision3/t4/devgroup_paired.py   (writes revision3/t4/devgroup_paired.json)
"""
import os
import sys
import json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(HERE))
from rcommon import read, Scored, TestSet, SB, OURS, B, SEED

GROUP = "P08 P10 P11 P16 P18 P20 P21".split()
A = [f"trainremasc_{SB}_pb2_n1300{s}" for s in ("", "_seed1", "_seed2")]
R = [f"{OURS}_rlsonly_p4small{s}" for s in ("", "_seed1", "_seed2")]


def main():
    play = {os.path.splitext(l.split()[0])[0]: l.split()[5] for l in open(os.path.join(ROOT, "protocol_V2", "ASVspoof2017_V2_eval.trl.txt"))}
    pa = [read(r, "2017_eval") for r in A]; pr = [read(r, "2017_eval") for r in R]
    clips = sorted(c for c in set.intersection(*[set(p) for p in pa + pr]) if pa[0][c][0] == 1 or play.get(c) in GROUP)
    ts = TestSet("2017_eval", clips); y = np.array([pa[0][c][0] for c in clips])
    sa = [Scored(np.array([p[c][1] for c in clips]), y) for p in pa]; sr = [Scored(np.array([p[c][1] for c in clips]), y) for p in pr]
    rng = np.random.default_rng(SEED)
    d = np.array([np.mean([s.eer(w) for s in sa]) - np.mean([s.eer(w) for s in sr]) for w in (ts.resample_weights(rng, True) for _ in range(B))])
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    res = {"ipod_eer": [round(s.eer(), 2) for s in sa], "rls_small_eer": [round(s.eer(), 2) for s in sr],
           "diff": round(float(np.mean([s.eer() for s in sa]) - np.mean([s.eer() for s in sr])), 2),
           "ci": [round(float(np.percentile(d, 2.5)), 2), round(float(np.percentile(d, 97.5)), 2)], "p": "< 0.002" if p == 0 else f"{p:.3f}"}
    json.dump(res, open(os.path.join(HERE, "devgroup_paired.json"), "w"), indent=1)
    print(res)


if __name__ == "__main__":
    main()
