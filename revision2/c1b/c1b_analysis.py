"""
Round 2, C1b analysis: the four Table 6 detectors (3 seeds) on the 10 % stratified draw of the ASVspoof 2021 PA
full evaluation set (revision2/c1b; real replays). EER per detector; cluster bootstrap over the 67 speakers for the
paired differences (1,000 resamples, seeds pooled, as in the paper); EER per talker-to-ASV distance (D1-D6, both
classes restricted to that distance), with D4 reported apart because the paper's real hidden subset is a trimmed
draw of the D4 recordings. No threshold is set on these data.
  btp7thSem/bin/python revision2/c1b/c1b_analysis.py   (writes revision2/c1b/c1b.{md,json})
"""
import os
import sys
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "revision", "step1"))
from common import seeds, Scored

OUT = os.path.dirname(os.path.abspath(__file__))
B, SEED = 1000, 20261114
SB = "ecapa_sb_wavlm_L0-4_c512_trim40"
SYS = {"2019 PA": seeds(SB), "2017 V2 train": seeds(f"train2017_{SB}"), "ReMASC Core": seeds(f"trainremasc_{SB}"),
       "RLS (simulation only)": seeds("ecapa_wavlm_L0-4_c512_trim40_rlsonly")}
COMP = [("RLS (simulation only)", "2019 PA"), ("RLS (simulation only)", "2017 V2 train"), ("RLS (simulation only)", "ReMASC Core"),
        ("ReMASC Core", "2017 V2 train"), ("ReMASC Core", "2019 PA")]


def main():
    meta = {l.split()[1]: l.split() for l in open(os.path.join(OUT, "meta.txt"))}
    clips = sorted(meta)
    spk_names = sorted({meta[c][0] for c in clips}); spk = np.array([spk_names.index(meta[c][0]) for c in clips])
    dist = np.array([meta[c][4].upper() for c in clips])
    scores = {}
    for name, runs in SYS.items():
        per = []
        for r in runs:
            sc = {l.split()[0]: (int(l.split()[1]), float(l.split()[2])) for l in open(os.path.join(OUT, "scores", f"{r}__2021pa_eval10.txt"))}
            per.append((np.array([sc[c][1] for c in clips]), np.array([sc[c][0] for c in clips])))
        scores[name] = per
    rng = np.random.default_rng(SEED)
    W = [np.bincount(rng.integers(len(spk_names), size=len(spk_names)), minlength=len(spk_names))[spk].astype(float) for _ in range(B)]
    res = {"n_clips": len(clips), "n_speakers": len(spk_names), "eer": {}, "per_distance": {}, "paired": []}
    boot = {}
    for name, per in scores.items():
        sc = [Scored(s, y) for s, y in per]
        e = [x.eer() for x in sc]
        res["eer"][name] = {"mean": round(float(np.mean(e)), 2), "sd": round(float(np.std(e, ddof=1)), 2), "seeds": [round(v, 2) for v in e]}
        boot[name] = np.array([np.mean([x.eer(w) for x in sc]) for w in W])
        res["per_distance"][name] = {}
        for d in sorted(set(dist)):
            m = dist == d
            res["per_distance"][name][d] = round(float(np.mean([Scored(s[m], y[m]).eer() for s, y in per])), 2)
        m = dist != "D4"
        res["per_distance"][name]["all except D4"] = round(float(np.mean([Scored(s[m], y[m]).eer() for s, y in per])), 2)
    for a, b in COMP:
        d = boot[a] - boot[b]; p = 2 * min((d <= 0).mean(), (d >= 0).mean())
        res["paired"].append({"A": a, "B": b, "diff": round(res["eer"][a]["mean"] - res["eer"][b]["mean"], 2),
                              "ci": [round(float(np.percentile(d, 2.5)), 2), round(float(np.percentile(d, 97.5)), 2)],
                              "p": "< 0.002" if p == 0 else f"{p:.3f}"})
    json.dump(res, open(os.path.join(OUT, "c1b.json"), "w"), indent=1)
    ds = sorted(set(dist))
    with open(os.path.join(OUT, "c1b.md"), "w") as f:
        f.write(f"# C1b: ASVspoof 2021 PA full evaluation set, 10 % stratified draw ({len(clips)} clips, {len(spk_names)} speakers; real replays)\n\n"
                "| Detector | EER mean ± sd | seeds | " + " | ".join(ds) + " | all except D4 |\n|---|---|---|" + "---|" * (len(ds) + 1) + "\n")
        for n in SYS:
            e = res["eer"][n]
            f.write(f"| {n} | {e['mean']:.2f} ± {e['sd']:.2f} | {', '.join(f'{v:.2f}' for v in e['seeds'])} | " +
                    " | ".join(f"{res['per_distance'][n][d]:.2f}" for d in ds) + f" | {res['per_distance'][n]['all except D4']:.2f} |\n")
        f.write("\n## Paired differences (cluster bootstrap over speakers, seeds pooled)\n\n| A | B | A - B | 95% CI | p |\n|---|---|---|---|---|\n")
        for r in res["paired"]:
            f.write(f"| {r['A']} | {r['B']} | {r['diff']:+.2f} | [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}] | {r['p']} |\n")
    print(open(os.path.join(OUT, "c1b.md")).read())


if __name__ == "__main__":
    main()
