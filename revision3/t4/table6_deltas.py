"""
Round 3, T5 (Table 6 Delta column): every row of Table 6 against full RLS on 2017 V2 Eval, and the parts of the linear
response (plus the high-pass and the E3 spline control) against linear response only, each with its paired cluster
bootstrap 95 % interval (revision3/rcommon.py: 1,000 resamples, seed 20261114, speakers x replay configurations).
Also the E2 quality-class rows against full RLS (already in revision3/e2/e2.json; recomputed here for one source).
  btp7thSem/bin/python revision3/t4/table6_deltas.py   (writes revision3/t4/table6_deltas.{md,json})
"""
import os
import sys
import json

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from rcommon import seeds, OURS, eer_stats, paired

P = f"{OURS}_rlsonly"
ROWS = {"2019 PA": OURS, "ReMASC Core": f"trainremasc_{OURS}", "2017 V2 train (360k)": f"train2017_{OURS}_ep120",
        "2017 V2 train + dev (360k)": f"train2017_{OURS}_trainplusdev_ep77",
        "2019 PA, quality A only": f"{OURS}_e2qA", "2019 PA, quality B only": f"{OURS}_e2qB", "2019 PA, quality C only": f"{OURS}_e2qC",
        "Second hop only": f"{P}_hop", "Non-linearity only": f"{P}_non", "Linear response only": f"{P}_lin",
        "bass only": f"{P}_bas", "treble only": f"{P}_tre", "resonances only": f"{P}_pea", "bass + treble": f"{P}_bastre",
        "high-pass": f"{P}_hig", "spline control (E3)": f"{P}_spl", "Linear + non-linearity": f"{P}_linnon",
        "RawBoost instead of the loudspeaker": f"{P}_rawboost", "Small-loudspeaker ranges": f"{P}_p4small",
        "Large-loudspeaker ranges": f"{P}_p4large", "2019 PA + RawBoost": f"{OURS}_rawboostaug", "2019 PA + RLS": f"{OURS}_rlsadd",
        "ReMASC Core + RLS": f"trainremasc_{OURS}_rlsadd", "Sim. only from ReMASC genuine": f"trainremasc_{OURS}_rlsonly"}
VS_LINEAR = ["bass only", "treble only", "resonances only", "bass + treble", "high-pass", "spline control (E3)"]


def main():
    full = seeds(P); lin = seeds(f"{P}_lin")
    res = {"full_rls": eer_stats(full, "2017_eval"), "rows": {}}
    for name, base in ROWS.items():
        r = seeds(base)
        row = {"runs": r, "eer_2017": eer_stats(r, "2017_eval"), "vs_full_rls": paired(r, full, "2017_eval")}
        if name in VS_LINEAR:
            row["vs_linear"] = paired(r, lin, "2017_eval")
        res["rows"][name] = row
    json.dump(res, open(os.path.join(HERE, "table6_deltas.json"), "w"), indent=1)
    f2 = lambda d: f"{d['diff']:+.2f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]{'*' if d['significant'] else ''}"
    with open(os.path.join(HERE, "table6_deltas.md"), "w") as f:
        f.write(f"# Table 6 deltas on 2017 V2 Eval (full RLS {res['full_rls']['mean']:.2f})\n\n| Row | seeds | 2017 EER | vs full RLS | vs linear only |\n|---|---|---|---|---|\n")
        for n, r in res["rows"].items():
            e = r["eer_2017"]
            f.write(f"| {n} | {e['n']} | {e['mean']:.2f} ± {e['sd']:.2f} | {f2(r['vs_full_rls'])} | {f2(r['vs_linear']) if 'vs_linear' in r else ''} |\n")
    print(open(os.path.join(HERE, "table6_deltas.md")).read())


if __name__ == "__main__":
    main()
