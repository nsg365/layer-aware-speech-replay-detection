"""
Summarise the ReMASC diversity ablation (run_remasc_ablation.sh): for each factor (playback devices,
recorders, environments) and number of kept values k, mean +- std EER over the subsets and seeds,
plus every individual run. Writes the per-run table as CSV next to the results file.
"""
import os
import csv
import json
import argparse
import collections
import numpy as np

FACTORS = (("playback", "remasc_playback"), ("recorder", "remasc_recorders"), ("env", "remasc_envs"))


def describe(vals):
    vals = np.array(vals)
    return f"{vals.mean():6.2f} +- {vals.std(ddof=1) if len(vals) > 1 else 0:5.2f}"


def main():
    parser = argparse.ArgumentParser(description="Summarise the ReMASC diversity ablation")
    parser.add_argument("--results", default="outputs/ecapa_remasc_ablation.json")
    args = parser.parse_args()
    with open(args.results) as f:
        results = json.load(f)

    rows = []
    for name, r in results.items():
        restricted = [(axis, r[key]) for axis, key in FACTORS if r.get(key, "all") != "all"]
        axis, kept = restricted[0] if restricted else ("size", [])
        rows.append({"run": name, "axis": axis, "k": len(kept), "subset": ",".join(kept),
                     "per_class": r.get("remasc_per_class"), "seed": r.get("seed"), "best_epoch": r.get("best_epoch"),
                     "eer_core_dev": r.get("eer_remasc_core_dev"), "eer_2017_eval": r.get("eer_2017_eval"),
                     "eer_remasc_eval": r.get("eer_remasc_eval")})

    print("Reference (all ReMASC core, 18,708 clips, 3 seeds): 2017 eval 15.20 +- 0.30 | ReMASC eval 14.47 +- 0.49")
    print("Reference (2017 V2 train, 1507 per class, 3 seeds): 2017 eval 23.18 +- 1.46")
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["axis"], r["per_class"], r["k"])].append(r)
    for axis in ("size", "playback", "recorder", "env"):
        keys = sorted(k for k in groups if k[0] == axis)
        if not keys:
            continue
        print(f"\n=== {axis} ===")
        print(f"{'per class':>9} {'k':>3} {'runs':>5}   {'2017 V2 eval':>15}   {'ReMASC eval':>15}")
        for key in keys:
            g = groups[key]
            print(f"{key[1]:>9} {key[2]:>3} {len(g):>5}   {describe([r['eer_2017_eval'] for r in g]):>15}   "
                  f"{describe([r['eer_remasc_eval'] for r in g]):>15}")
        for key in keys:
            for r in sorted(groups[key], key=lambda r: (r["subset"], r["seed"])):
                print(f"    {axis} {r['subset'] or 'all':<10} seed {r['seed']}: 2017 {r['eer_2017_eval']:6.2f} | "
                      f"ReMASC eval {r['eer_remasc_eval']:6.2f} | core dev {r['eer_core_dev']:6.2f} "
                      f"(epoch {r['best_epoch']})")

    out_csv = os.path.splitext(args.results)[0] + ".csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["axis"], r["k"], r["subset"], r["seed"])))
    print(f"\nPer-run table saved to {out_csv}")


if __name__ == "__main__":
    main()
