"""
Revision P2 analysis: the RLS linear sub-components (revision/p2/scores, simulation only, no non-linearity or second hop)
against linear-only RLS (same setting), full RLS and the 2019 PA reference (outputs/cm_scores_logit). Same cluster bootstrap
as Step 1a (speakers; speakers x replay configurations on 2017 V2 Eval; 1,000 resamples; seeds pooled).

  btp7thSem/bin/python revision/p2/p2_analysis.py   (writes revision/p2/paired.{json,md})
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
OUT = os.path.join(ROOT, "revision", "p2")
P2 = os.path.join(OUT, "scores")
OURS = "ecapa_wavlm_L0-4_c512_trim40"
SYS = {  # name -> (score directory, runs)
    "Bass only": (P2, seeds(f"{OURS}_rlsonly_bas")),
    "Treble only": (P2, seeds(f"{OURS}_rlsonly_tre")),
    "Resonances only": (P2, seeds(f"{OURS}_rlsonly_pea")),
    "Bass + treble": (P2, seeds(f"{OURS}_rlsonly_bastre")),
    "High-pass control": (P2, seeds(f"{OURS}_rlsonly_hig")),
    "Linear only (all three)": (common.SCORES, seeds(f"{OURS}_rlsonly_lin")),
    "Full RLS": (common.SCORES, seeds(f"{OURS}_rlsonly")),
    "Ours 2019 PA": (common.SCORES, seeds(OURS)),
}
ALL4 = ("2017_eval", "remasc_eval", "2021pa_hidden_trim", "2021pa_hidden_notrim")
COMPARISONS = [(a, "Linear only (all three)", ALL4) for a in
               ("Bass only", "Treble only", "Resonances only", "Bass + treble", "High-pass control")] + [
    ("High-pass control", "Bass only", ALL4),
    ("Bass only", "Ours 2019 PA", ALL4),
    ("Resonances only", "Ours 2019 PA", ALL4),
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
        f.write(f"# P2: paired comparisons, cluster bootstrap ({B} resamples, seeds pooled)\n\n## Mean EER (%) over 3 seeds\n\n")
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
