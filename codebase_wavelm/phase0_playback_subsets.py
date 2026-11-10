"""
Phase 0.4: device count against device identity in the ReMASC playback-device ablation, from the
existing runs (summarize_remasc_ablation.py CSV), no training.

Prints every trained subset with its 2017 V2 Eval and ReMASC Eval EER, lists the subsets of the
four devices that were never trained, and fits three least-squares models on the 2017 EER:
  count     EER ~ 1 + k
  identity  EER ~ 1 + sum_d b_d [device d kept]    (additive per-device effects)
  sony      EER ~ 1 + [at least one Sony speaker kept]
k is the sum of the four indicators, so k and all four indicators cannot be fitted together.
The ablation has one seed per subset, so every coefficient rests on 14 runs.

  python codebase_wavelm/phase0_playback_subsets.py --csv outputs/ecapa_remasc_ablation.csv --out outputs/phase0
"""
import os
import csv
import json
import argparse
import itertools
import numpy as np

DEVICES = {"1": "ATH-AD700X headphones", "2": "iPod Touch", "3": "Sony SRS-X11", "4": "Sony SRS-X5"}
SONY = {"3", "4"}


def fit(X, y, names):
    X = np.column_stack([np.ones(len(y))] + X)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    r2 = 1 - resid @ resid / ((y - y.mean()) @ (y - y.mean()))
    dof = len(y) - X.shape[1]
    se = np.sqrt(np.diag(resid @ resid / dof * np.linalg.inv(X.T @ X)))
    return {"coef": {n: round(float(c), 2) for n, c in zip(["intercept"] + names, coef)},
            "se": {n: round(float(s), 2) for n, s in zip(["intercept"] + names, se)},
            "r2": round(float(r2), 3), "adj_r2": round(float(1 - (1 - r2) * (len(y) - 1) / dof), 3), "n": len(y)}


def main():
    parser = argparse.ArgumentParser(description="Playback-device count vs identity")
    parser.add_argument("--csv", default="outputs/ecapa_remasc_ablation.csv")
    parser.add_argument("--out", default="outputs/phase0")
    args = parser.parse_args()

    runs = []
    with open(args.csv) as f:
        for r in csv.DictReader(f):
            if r["axis"] == "playback":
                kept = tuple(sorted(r["subset"].split(",")))
                runs.append({"subset": kept, "k": len(kept), "seed": int(r["seed"]),
                             "eer_2017_eval": float(r["eer_2017_eval"]),
                             "eer_remasc_eval": float(r["eer_remasc_eval"]),
                             "eer_core_dev": float(r["eer_core_dev"]) if r["eer_core_dev"] != "nan" else None})
    runs.sort(key=lambda r: (r["k"], r["subset"]))

    print(f"{'k':>2s}  {'playback devices kept':70s} {'2017 Eval':>9s} {'ReMASC Eval':>11s}")
    for r in runs:
        label = " + ".join(DEVICES[d] for d in r["subset"])
        print(f"{r['k']:2d}  {label:70s} {r['eer_2017_eval']:9.2f} {r['eer_remasc_eval']:11.2f}")
    trained = {r["subset"] for r in runs}
    missing = [c for k in range(1, 5) for c in itertools.combinations(sorted(DEVICES), k) if c not in trained]
    print("\nNever trained: " + "; ".join(" + ".join(DEVICES[d] for d in c) for c in missing))

    y = np.array([r["eer_2017_eval"] for r in runs])
    ind = {d: np.array([float(d in r["subset"]) for r in runs]) for d in DEVICES}
    models = {
        "count": fit([np.array([r["k"] for r in runs], dtype=float)], y, ["k"]),
        "identity": fit([ind[d] for d in DEVICES], y, [DEVICES[d] for d in DEVICES]),
        "sony": fit([np.array([float(bool(SONY & set(r["subset"]))) for r in runs])], y, ["any Sony kept"]),
    }
    no_sony = [r for r in runs if not SONY & set(r["subset"])]
    print("\nRuns without either Sony speaker: " + ", ".join(
        f"{' + '.join(DEVICES[d] for d in r['subset'])} = {r['eer_2017_eval']:.2f}" for r in no_sony))
    for name, m in models.items():
        terms = ", ".join(f"{k} {v:+.2f} (se {m['se'][k]:.2f})" for k, v in m["coef"].items())
        print(f"{name:9s} R2 {m['r2']:.3f} adj {m['adj_r2']:.3f}: {terms}")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "playback_subsets.json"), "w") as f:
        json.dump({"runs": [dict(r, subset=list(r["subset"])) for r in runs],
                   "never_trained": [list(c) for c in missing], "regressions": models}, f, indent=2)
    print(f"\nSaved {args.out}/playback_subsets.json")


if __name__ == "__main__":
    main()
