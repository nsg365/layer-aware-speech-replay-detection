"""
Revision P8b analysis: the ReMASC device ablation with 3 seeds per subset. Merges the original runs
(outputs/ecapa_remasc_ablation.csv, left untouched) with the new seeds and the two added recorder/environment
pairs (revision/p8/ablation_results.csv) into revision/p8/ablation_merged.csv, then
  - the means per axis and number of values kept (the text's "one playback device" / "one recorder" numbers),
  - the three playback models of Step 1f (count, per-device identity, any Sony kept), per run and per subset,
  - the diversity figure redrawn from the merged runs (paper/figures/diversity_ablation.png; the previous version
    stays in git history).
  btp7thSem/bin/python revision/p8/p8b_analysis.py   (writes revision/p8/p8b.{md,json}, ablation_merged.csv)
"""
import os
import sys
import csv
import json
import subprocess
import collections
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "revision", "step1"))
from device_r2 import models, DEVICES

OUT = os.path.join(ROOT, "revision", "p8")


def main():
    old = list(csv.DictReader(open(os.path.join(ROOT, "outputs", "ecapa_remasc_ablation.csv"))))
    new = list(csv.DictReader(open(os.path.join(OUT, "ablation_results.csv"))))
    dup = {r["run"] for r in old} & {r["run"] for r in new}
    if dup:
        raise ValueError(f"runs in both files: {sorted(dup)[:3]}")
    rows = old + new
    merged = os.path.join(OUT, "ablation_merged.csv")
    with open(merged, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(old[0].keys()))
        w.writeheader()
        w.writerows(rows)

    by_k = collections.defaultdict(list)
    by_subset = collections.defaultdict(list)
    for r in rows:
        by_k[(r["axis"], int(r["k"]))].append(float(r["eer_2017_eval"]))
        by_subset[(r["axis"], r["subset"])].append(float(r["eer_2017_eval"]))
    seeds = collections.Counter(len(v) for (a, _), v in by_subset.items() if a != "size")

    runs = [{"subset": tuple(sorted(r["subset"].split(","))), "eer": float(r["eer_2017_eval"])}
            for r in rows if r["axis"] == "playback"]
    per = collections.defaultdict(list)
    for r in runs:
        per[r["subset"]].append(r["eer"])
    subsets = [{"subset": s, "eer": float(np.mean(v)), "seeds": len(v)} for s, v in sorted(per.items(), key=lambda kv: (len(kv[0]), kv[0]))]
    fits = {"per_run": models(runs), "per_subset": models(subsets)}

    out = {"n_runs": len(rows), "n_old": len(old), "n_new": len(new), "seeds_per_subset": dict(seeds),
           "mean_by_axis_k": {f"{a} k={k}": {"eer": round(float(np.mean(v)), 2), "runs": len(v)} for (a, k), v in sorted(by_k.items())},
           "playback_models": {m: {g: round(fits[g][m]["r2"], 3) for g in fits} for m in ("count", "identity", "sony")},
           "playback_subsets": [{"subset": list(s["subset"]), "eer": round(s["eer"], 2), "seeds": s["seeds"]} for s in subsets]}
    json.dump(out, open(os.path.join(OUT, "p8b.json"), "w"), indent=1)
    with open(os.path.join(OUT, "p8b.md"), "w") as f:
        f.write(f"# P8b: device ablation with 3 seeds ({len(old)} original + {len(new)} new runs)\n\n"
                f"Seeds per subset (excluding the size run): {dict(seeds)}\n\n## Mean 2017 V2 Eval EER by axis and values kept\n\n"
                "| Axis | k | EER | runs |\n|---|---|---|---|\n")
        for (a, k), v in sorted(by_k.items()):
            f.write(f"| {a} | {k} | {np.mean(v):.2f} | {len(v)} |\n")
        f.write("\n## Playback models, R² (Step 1f models)\n\n| Model | per run | per subset |\n|---|---|---|\n")
        for m in ("count", "identity", "sony"):
            f.write(f"| {m} | {fits['per_run'][m]['r2']:.3f} | {fits['per_subset'][m]['r2']:.3f} |\n")
        f.write("\n| Playback subset | Seeds | EER |\n|---|---|---|\n")
        for s in subsets:
            f.write(f"| {' + '.join(DEVICES[d] for d in s['subset'])} | {s['seeds']} | {s['eer']:.2f} |\n")
    print(open(os.path.join(OUT, "p8b.md")).read())
    subprocess.run([sys.executable, os.path.join(ROOT, "codebase_wavelm", "plot_diversity_ablation.py"), "--csv", merged,
                    "--out", os.path.join(ROOT, "paper", "figures", "diversity_ablation.png")], check=True)


if __name__ == "__main__":
    main()
