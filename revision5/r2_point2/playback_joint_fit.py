"""
Camera-ready, Reviewer 2 point 2: playback-device ablation fits for Section 5.2.

Data: revision/p8/ablation_merged.csv (45 playback runs = 15 subsets x 3 seeds, 1,300 clips per class).
Response: 2017 V2 Eval EER. Fits (ordinary least squares):
  sony   EER ~ 1 + [Sony SRS-X11 or SRS-X5 kept]        R^2 per run and over the 15 subset means
  count  EER ~ 1 + number of devices kept               R^2 per run and over the 15 subset means
  joint  EER ~ 1 + number of devices + [Sony kept]       coefficients, 95% CI from a bootstrap over
                                                         subsets (2,000 resamples, seed 0) that keeps
                                                         the 3 seeds of a subset together
  python3 revision5/r2_point2/playback_joint_fit.py   (writes playback_joint_fit.md next to it)
"""
import os
import csv
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
runs = [r for r in csv.DictReader(open(os.path.join(ROOT, "revision", "p8", "ablation_merged.csv")))
        if r["axis"] == "playback"]
y = np.array([float(r["eer_2017_eval"]) for r in runs])
subset = [r["subset"] for r in runs]
k = np.array([len(s.split(",")) for s in subset], float)
sony = np.array([float(bool({"3", "4"} & set(s.split(",")))) for s in subset])


def ols(cols, yy):
    X = np.column_stack([np.ones(len(yy))] + cols)
    c, *_ = np.linalg.lstsq(X, yy, rcond=None)
    res = yy - X @ c
    return c, 1 - res @ res / ((yy - yy.mean()) @ (yy - yy.mean()))


subs = sorted(set(subset))
means = {s: y[[i for i, t in enumerate(subset) if t == s]].mean() for s in subs}
ym = np.array([means[s] for s in subs])
km = np.array([len(s.split(",")) for s in subs], float)
sm = np.array([float(bool({"3", "4"} & set(s.split(",")))) for s in subs])

joint, _ = ols([k, sony], y)
idx = {s: [i for i, t in enumerate(subset) if t == s] for s in subs}
rng = np.random.default_rng(0)
boot = []
for _ in range(2000):
    ii = np.array(sum((idx[s] for s in rng.choice(subs, len(subs))), []))
    if len(set(sony[ii])) < 2 or len(set(k[ii])) < 2:
        continue
    boot.append(ols([k[ii], sony[ii]], y[ii])[0])
boot = np.array(boot)

lines = ["# Playback ablation fits (Section 5.2, camera-ready)", "",
         f"Runs: {len(y)}, subsets: {len(subs)}, bootstrap resamples used: {len(boot)}", "",
         "| Fit | R² per run | R² over subset means |", "|---|---|---|",
         f"| Sony kept | {ols([sony], y)[1]:.3f} | {ols([sm], ym)[1]:.3f} |",
         f"| Number of devices | {ols([k], y)[1]:.3f} | {ols([km], ym)[1]:.3f} |", "",
         "Joint fit EER ~ 1 + devices + Sony (pp; 95% CI, bootstrap over subsets):", "",
         f"- intercept {joint[0]:.2f}",
         f"- per device {joint[1]:+.2f} [{np.percentile(boot[:, 1], 2.5):+.2f}, {np.percentile(boot[:, 1], 97.5):+.2f}]",
         f"- Sony kept {joint[2]:+.2f} [{np.percentile(boot[:, 2], 2.5):+.2f}, {np.percentile(boot[:, 2], 97.5):+.2f}]"]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "playback_joint_fit.md")
open(out, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
