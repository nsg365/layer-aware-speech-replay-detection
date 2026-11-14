"""
Step 1f: device-ablation regressions with one point per playback subset (mean over its seeds), next to
the paper's per-run fit (one point per run, so subsets with 3 seeds count 3 times). Same three models as
codebase_wavelm/phase0_playback_subsets.py: count (EER ~ 1 + k), identity (additive per-device
indicators) and sony (EER ~ 1 + [any Sony kept]); response: 2017 V2 Eval EER.

  btp7thSem/bin/python revision/step1/device_r2.py   (writes revision/step1/device_r2.{json,md})
"""
import os
import sys
import csv
import json
import collections
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                "codebase_wavelm"))
from phase0_playback_subsets import fit, DEVICES, SONY

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "revision", "step1")


def models(points):
    y = np.array([p["eer"] for p in points])
    ind = {d: np.array([float(d in p["subset"]) for p in points]) for d in DEVICES}
    return {"count": fit([np.array([len(p["subset"]) for p in points], dtype=float)], y, ["k"]),
            "identity": fit([ind[d] for d in DEVICES], y, [DEVICES[d] for d in DEVICES]),
            "sony": fit([np.array([float(bool(SONY & set(p["subset"]))) for p in points])], y, ["any Sony kept"])}


def main():
    runs = []
    for r in csv.DictReader(open(os.path.join(ROOT, "outputs", "ecapa_remasc_ablation.csv"))):
        if r["axis"] == "playback":
            runs.append({"subset": tuple(sorted(r["subset"].split(","))), "seed": int(r["seed"]),
                         "eer": float(r["eer_2017_eval"])})
    by = collections.defaultdict(list)
    for r in runs:
        by[r["subset"]].append(r["eer"])
    subsets = [{"subset": s, "eer": float(np.mean(v)), "seeds": len(v)} for s, v in sorted(by.items(), key=lambda kv: (len(kv[0]), kv[0]))]
    out = {"per_run": {"n": len(runs), "models": models(runs)},
           "per_subset": {"n": len(subsets), "models": models(subsets),
                          "subsets": [dict(s, subset=list(s["subset"])) for s in subsets]}}
    json.dump(out, open(os.path.join(OUT, "device_r2.json"), "w"), indent=1)
    with open(os.path.join(OUT, "device_r2.md"), "w") as f:
        f.write("# Playback-device ablation: R² of three models for the 2017 V2 Eval EER\n\n"
                f"Per run: {len(runs)} points (paper). Per subset: {len(subsets)} points, seed means.\n\n"
                "| Model | R² per run | adj. R² per run | R² per subset | adj. R² per subset |\n|---|---|---|---|---|\n")
        for m in ("count", "identity", "sony"):
            a, b = out["per_run"]["models"][m], out["per_subset"]["models"][m]
            f.write(f"| {m} | {a['r2']:.3f} | {a['adj_r2']:.3f} | {b['r2']:.3f} | {b['adj_r2']:.3f} |\n")
        f.write("\nPer-subset coefficients (se):\n\n")
        for m, v in out["per_subset"]["models"].items():
            f.write(f"- {m}: " + ", ".join(f"{k} {c:+.2f} ({v['se'][k]:.2f})" for k, c in v["coef"].items()) + "\n")
        f.write("\n| Subset | Seeds | 2017 V2 Eval EER (mean) |\n|---|---|---|\n")
        for s in subsets:
            f.write(f"| {' + '.join(DEVICES[d] for d in s['subset'])} | {s['seeds']} | {s['eer']:.2f} |\n")
    print(open(os.path.join(OUT, "device_r2.md")).read())


if __name__ == "__main__":
    main()
