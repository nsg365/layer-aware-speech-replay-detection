"""
Revision P5 analysis: the matched-budget in-domain 2017 V2 models (revision/p5/scores) against the RLS-only
detector, the original 2017 V2 train model and ReMASC Core (outputs/cm_scores_logit). Same cluster bootstrap
as Step 1a (speakers; speakers x replay configurations on 2017 V2 Eval; 1,000 resamples; seeds pooled).

  btp7thSem/bin/python revision/p5/p5_analysis.py   (writes revision/p5/paired.{json,md})
"""
import os
import sys
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "revision", "step1"))
import common
from common import seeds, TestSet, Scored

B, SEED = 1000, 20261114
OUT = os.path.join(ROOT, "revision", "p5")
P5 = os.path.join(OUT, "scores")
SB, OURS = "ecapa_sb_wavlm_L0-4_c512_trim40", "ecapa_wavlm_L0-4_c512_trim40"
SYS = {  # name -> (score directory, runs)
    "Ours 2017 train, 360k (P5)": (P5, seeds(f"train2017_{OURS}_ep120")),
    "Ours 2017 train+dev, 360k (P5)": (P5, seeds(f"train2017_{OURS}_trainplusdev_ep77")),
    "ECAPA-SB 2017 train, 90k (paper)": (common.SCORES, seeds(f"train2017_{SB}")),
    "RLS only": (common.SCORES, seeds(f"{OURS}_rlsonly")),
    "Ours ReMASC Core": (common.SCORES, seeds(f"trainremasc_{OURS}")),
    "Ours 2019 PA": (common.SCORES, seeds(OURS)),
}
ALL4 = ("2017_eval", "remasc_eval", "2021pa_hidden_trim", "2021pa_hidden_notrim")
COMPARISONS = [
    ("RLS only", "Ours 2017 train, 360k (P5)", ALL4),
    ("RLS only", "Ours 2017 train+dev, 360k (P5)", ALL4),
    ("Ours 2017 train, 360k (P5)", "ECAPA-SB 2017 train, 90k (paper)", ALL4),
    ("Ours ReMASC Core", "Ours 2017 train, 360k (P5)", ALL4),
    ("Ours ReMASC Core", "Ours 2017 train+dev, 360k (P5)", ALL4),
]


def read(d, run, test):
    common.SCORES = d
    return common.read_scores(run, test)


def main():
    curves = {}
    for test in ALL4:
        loaded = {s: [read(d, r, test) for r in runs] for s, (d, runs) in SYS.items()}
        for s, per in loaded.items():
            if any(p is None for p in per):
                raise FileNotFoundError(f"{s} on {test}")
        clips = sorted(set.intersection(*[set(p) for per in loaded.values() for p in per]))
        ts = TestSet(test, clips)
        rng = np.random.default_rng(SEED)
        weights = [ts.resample_weights(rng, by_config=(test == "2017_eval")) for _ in range(B)]
        for s, per in loaded.items():
            sc = [Scored(np.array([p[c][1] for c in clips]), np.array([p[c][0] for c in clips])) for p in per]
            eers = [x.eer() for x in sc]
            curves[(s, test)] = (float(np.mean(eers)), eers, np.array([np.mean([x.eer(w) for x in sc]) for w in weights]))
        print(f"{test}: {len(clips)} clips", flush=True)
    rows = []
    for a, b, tl in COMPARISONS:
        for t in tl:
            (pa, _, ba), (pb, _, bb) = curves[(a, t)], curves[(b, t)]
            d = ba - bb
            p = 2 * min((d <= 0).mean(), (d >= 0).mean())
            rows.append({"A": a, "B": b, "test": t, "eer_A": round(pa, 2), "eer_B": round(pb, 2),
                         "diff": round(pa - pb, 2), "ci_low": round(float(np.percentile(d, 2.5)), 2),
                         "ci_high": round(float(np.percentile(d, 97.5)), 2), "p": float(p),
                         "p_text": f"< {2 / B:g}" if p == 0 else f"{p:.3f}"})
    per_seed = {f"{s} | {t}": [round(e, 2) for e in curves[(s, t)][1]] for s in SYS for t in ALL4}
    json.dump({"rows": rows, "per_seed": per_seed}, open(os.path.join(OUT, "paired.json"), "w"), indent=1)
    with open(os.path.join(OUT, "paired.md"), "w") as f:
        f.write(f"# P5: paired comparisons, cluster bootstrap ({B} resamples, seeds pooled)\n\n## Mean EER (%) over 3 seeds\n\n")
        f.write("| System | " + " | ".join(ALL4) + " |\n|---|" + "---|" * len(ALL4) + "\n")
        for s in SYS:
            f.write(f"| {s} | " + " | ".join(f"{curves[(s, t)][0]:.2f}" for t in ALL4) + " |\n")
        f.write("\n## Paired differences\n\n| A | B | Test | EER A | EER B | A - B | 95% CI | p |\n|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['A']} | {r['B']} | {r['test']} | {r['eer_A']:.2f} | {r['eer_B']:.2f} | {r['diff']:+.2f} | "
                    f"[{r['ci_low']:+.2f}, {r['ci_high']:+.2f}] | {r['p_text']} |\n")
    print(open(os.path.join(OUT, "paired.md")).read())


if __name__ == "__main__":
    main()
