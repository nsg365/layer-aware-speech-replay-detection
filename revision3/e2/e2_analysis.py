"""
Round 3, E2 analysis: ECAPA (ours) trained on 2019 PA genuine + the replays of one replay-device quality class
(A perfect, B high, C low; 3 seeds each), against the Table 6 references (2019 PA, all classes; full RLS, simulation
only). EER on 2017 V2 Eval, ReMASC Eval, ReplayDF (C1a, studio genuine); paired bootstrap of each class against full
RLS and against all-class 2019 PA on 2017 V2 Eval and ReMASC Eval.
Rule (fixed before the run): if one class gets close to RLS on 2017 V2, the gap between 2019 PA and RLS is explained
by the near-flat high-quality class(es) and the Discussion says so; if no class gets close, quality class does not
explain it. "Close" is read as: not significantly different from RLS on 2017 V2 Eval (95 % CI includes 0).
  btp7thSem/bin/python revision3/e2/e2_analysis.py   (writes revision3/e2/e2.{md,json})
"""
import os
import sys
import json

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from rcommon import seeds, OURS, eer_stats, paired

ROWS = {"Quality A (perfect) only": seeds(f"{OURS}_e2qA"), "Quality B (high) only": seeds(f"{OURS}_e2qB"),
        "Quality C (low) only": seeds(f"{OURS}_e2qC")}
REF = {"2019 PA, all classes (Table 6)": seeds(OURS), "Full RLS, simulation only (Table 6)": seeds(f"{OURS}_rlsonly")}
TESTS = ["2019_dev", "2017_eval", "remasc_eval", "replaydf_bonafide"]


def main():
    res = {"eer": {}, "paired": {}}
    for name, runs in {**ROWS, **REF}.items():
        res["eer"][name] = {}
        for t in TESTS:
            try:
                res["eer"][name][t] = eer_stats(runs, t)
            except FileNotFoundError:
                res["eer"][name][t] = None
    for name, runs in ROWS.items():
        for rname, rruns in REF.items():
            for t in ("2017_eval", "remasc_eval"):
                res["paired"][f"{name} - {rname} | {t}"] = paired(runs, rruns, t)
    # 2019 PA Dev EER of the selected epoch, as recorded by train_ecapa.py (no Dev score files are written)
    import numpy as np
    rec = {**json.load(open(os.path.join(HERE, "results.json")))}
    for name, runs in ROWS.items():
        v = [rec[r]["eer_2019_dev"] for r in runs]
        res["eer"][name]["2019_dev"] = {"mean": round(float(np.mean(v)), 2), "sd": round(float(np.std(v, ddof=1)), 2), "seeds": v, "n": 3}
    close = [n for n in ROWS if not res["paired"][f"{n} - Full RLS, simulation only (Table 6) | 2017_eval"]["significant"]]
    res["rule"] = (f"close to RLS on 2017 V2 (not significantly different): {', '.join(close)}" if close else
                   "no class gets close to RLS on 2017 V2 (every class significantly worse)")
    json.dump(res, open(os.path.join(HERE, "e2.json"), "w"), indent=1)
    fmt = lambda e: "n/a" if e is None else f"{e['mean']:.2f} ± {e['sd']:.2f}"
    with open(os.path.join(HERE, "e2.md"), "w") as f:
        f.write("# E2: 2019 PA training by replay-device quality class (our ECAPA, 3 seeds, 540,000 examples, Dev selection)\n\n"
                "| Training | 2019 PA Dev | 2017 V2 Eval | ReMASC Eval | ReplayDF |\n|---|---|---|---|---|\n")
        for n in {**ROWS, **REF}:
            f.write(f"| {n} | " + " | ".join(fmt(res["eer"][n][t]) for t in TESTS) + " |\n")
        f.write("\n## Paired differences (cluster bootstrap)\n\n| Comparison | A - B | 95% CI | p |\n|---|---|---|---|\n")
        for k, r in res["paired"].items():
            f.write(f"| {k} | {r['diff']:+.2f} | [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}] | {r['p']} |\n")
        f.write(f"\n**Rule:** {res['rule']}\n")
    print(open(os.path.join(HERE, "e2.md")).read())


if __name__ == "__main__":
    main()
