"""
Round 2, B4: normalised min t-DCF (ASVspoof 2019 cost model; ASV threshold fixed on held-out ReMASC Core speakers)
next to the EER for every row of Tables 3 and 5. Extends revision/step1/tdcf_tables.py.
  btp7thSem/bin/python revision2/b4/tdcf2.py   (writes revision2/b4/tdcf.{json,md})
"""
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common2 import ROOT, TABLE3, TABLE5, TESTS, read_scores
from common import Scored, asv_error_rates, min_tdcf

OUT = os.path.dirname(os.path.abspath(__file__))


def cell(runs, test, rates):
    eers, tdcfs = [], []
    for r in runs:
        sc = read_scores(r, test)
        if sc is None:
            continue
        y = np.array([v[0] for v in sc.values()]); s = np.array([v[1] for v in sc.values()])
        eers.append(Scored(s, y).eer()); tdcfs.append(min_tdcf(s, y, rates))
    if not eers:
        return None
    sd = lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
    return {"seeds": len(eers), "eer": round(float(np.mean(eers)), 2), "eer_sd": round(sd(eers), 2),
            "min_tdcf": round(float(np.mean(tdcfs)), 3), "min_tdcf_sd": round(sd(tdcfs), 3)}


def main():
    thr = json.load(open(os.path.join(ROOT, "outputs", "sasv_asv_only.json")))["calibration"]["asv_threshold"]
    rates = {t: asv_error_rates(t, thr) for t in TESTS}
    out = {"asv_threshold": thr, "rows": []}
    for table, items in (("Table 3", TABLE3), ("Table 5", TABLE5)):
        for name, runs in items:
            out["rows"].append({"table": table, "system": name.strip(), **{t: cell(runs, t, rates[t]) for t in TESTS}})
    json.dump(out, open(os.path.join(OUT, "tdcf.json"), "w"), indent=1)
    fmt = lambda c: "n/a" if c is None else f"{c['min_tdcf']:.3f} ± {c['min_tdcf_sd']:.3f}"
    with open(os.path.join(OUT, "tdcf.md"), "w") as f:
        f.write(f"# B4: normalised min t-DCF, mean ± sd over seeds (ASV threshold {thr:.6f}; EER in revision2/b4/tdcf.json)\n\n"
                "| Table | System | " + " | ".join(TESTS) + " |\n|---|---|" + "---|" * len(TESTS) + "\n")
        for r in out["rows"]:
            f.write(f"| {r['table']} | {r['system']} | " + " | ".join(fmt(r[t]) for t in TESTS) + " |\n")
    print(open(os.path.join(OUT, "tdcf.md")).read())


if __name__ == "__main__":
    main()
