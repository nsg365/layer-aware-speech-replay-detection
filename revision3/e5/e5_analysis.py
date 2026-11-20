"""
Round 3, E5 analysis: AASIST and LCNN trained on RLS simulation-only data (3 seeds) against the same models trained on
2019 PA (Table 3; ReplayDF scores of those checkpoints from run_e5.sh). EER on 2017 V2 Eval, ReMASC Eval, both 2021 PA
hidden subsets and ReplayDF (C1a); paired cluster bootstrap RLS - 2019 PA per model and test (ReplayDF: setup
bootstrap as E1).
Rule (fixed before the run): the Discussion's advice to invest in loudspeaker diversity rather than architectures stays
only if both models transfer clearly better than their 2019 PA-trained versions; otherwise it is scoped to the learned
front-ends tested. "Clearly better" is read as: significantly better on 2017 V2 Eval and on at least one other real
corpus, and significantly worse on none.
  btp7thSem/bin/python revision3/e5/e5_analysis.py   (writes revision3/e5/e5.{md,json})
"""
import os
import sys
import json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "e1"))
from rcommon import read, Scored, eer_stats, paired
from e1_analysis import setup_weights

TESTS = ["2017_eval", "remasc_eval", "2021pa_hidden_trim", "2021pa_hidden_notrim", "replaydf_bonafide"]
REAL = ["2017_eval", "remasc_eval", "2021pa_hidden_trim", "replaydf_bonafide"]


def runs(base):
    out = []
    for s in ("", "_seed1", "_seed2"):
        try:
            read(base + s, "2017_eval"); out.append(base + s)
        except FileNotFoundError:
            pass
    return out


def paired_replaydf(a, b):
    pa = [read(r, "replaydf_bonafide") for r in a]; pb = [read(r, "replaydf_bonafide") for r in b]
    clips = sorted(pa[0]); y = np.array([pa[0][c][0] for c in clips])
    W = setup_weights(clips, y)
    sa = [Scored(np.array([p[c][1] for c in clips]), y) for p in pa]; sb = [Scored(np.array([p[c][1] for c in clips]), y) for p in pb]
    d = np.array([np.mean([s.eer(w) for s in sa]) - np.mean([s.eer(w) for s in sb]) for w in W])
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return {"diff": round(float(np.mean([s.eer() for s in sa]) - np.mean([s.eer() for s in sb])), 2),
            "ci": [round(float(np.percentile(d, 2.5)), 2), round(float(np.percentile(d, 97.5)), 2)],
            "p": "< 0.002" if p == 0 else f"{p:.3f}", "significant": bool(np.percentile(d, 2.5) > 0 or np.percentile(d, 97.5) < 0)}


def main():
    res = {"eer": {}, "paired": {}, "verdict": {}}
    for model in ("aasist", "lcnn"):
        sysm = {f"{model.upper()} RLS (simulation only)": runs(f"{model}_trim40_rlsonly"),
                f"{model.upper()} 2019 PA (Table 3)": runs(f"{model}_trim40_min360k")}
        for name, r in sysm.items():
            res["eer"][name] = {t: eer_stats(r, t) for t in TESTS}
        a, b = sysm.values()
        pr = {}
        for t in TESTS:
            pr[t] = paired_replaydf(a, b) if t == "replaydf_bonafide" else paired(a, b, t)
        res["paired"][model] = pr
        better = [t for t in REAL if pr[t]["significant"] and pr[t]["diff"] < 0]
        worse = [t for t in REAL if pr[t]["significant"] and pr[t]["diff"] > 0]
        res["verdict"][model] = {"n_rls_seeds": len(a), "significantly_better": better, "significantly_worse": worse,
                                 "clearly_better": "2017_eval" in better and len(better) >= 2 and not worse}
    both = all(v["clearly_better"] for v in res["verdict"].values())
    res["rule"] = ("both models clearly better with RLS than with 2019 PA: the advice stays" if both else
                   "not both clearly better: the advice is scoped to the learned front-ends tested")
    json.dump(res, open(os.path.join(HERE, "e5.json"), "w"), indent=1)
    fmt = lambda e: f"{e['mean']:.2f} ± {e['sd']:.2f}" if e["sd"] is not None else f"{e['mean']:.2f}"
    with open(os.path.join(HERE, "e5.md"), "w") as f:
        f.write("# E5: RLS (simulation only) with AASIST and LCNN\n\n| System | seeds | " + " | ".join(TESTS) + " |\n|---|---|" + "---|" * len(TESTS) + "\n")
        for n, row in res["eer"].items():
            f.write(f"| {n} | {row['2017_eval']['n']} | " + " | ".join(fmt(row[t]) for t in TESTS) + " |\n")
        f.write("\n## RLS - 2019 PA (paired cluster bootstrap)\n\n| Model | Test | A - B | 95% CI | p |\n|---|---|---|---|---|\n")
        for m, pr in res["paired"].items():
            for t, r in pr.items():
                f.write(f"| {m} | {t} | {r['diff']:+.2f} | [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}] | {r['p']} |\n")
        f.write(f"\nVerdicts: {res['verdict']}\n\n**Rule:** {res['rule']}\n")
    print(open(os.path.join(HERE, "e5.md")).read())


if __name__ == "__main__":
    main()
