"""
Camera-ready, Reviewer 2 point 4: the primary contrasts of the paper, with Holm adjustment.

Same paired cluster bootstrap as every other test in the paper (revision3/rcommon.py: 1,000 resamples,
seed 20261114, seeds averaged within each resample; 2017 V2 Eval: speakers x replay configurations;
2021 PA: speakers). SpeechBrain ECAPA runs (outputs/cm_scores_logit and revision4/scores).
  python3 revision5/r2_point4/primary_contrasts.py   (writes primary_contrasts.md next to it)
"""
import os
import sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "revision3"))
import rcommon
from rcommon import seeds, paired
rcommon.DIRS.insert(0, os.path.join(ROOT, "revision4", "scores"))

E = "ecapa_sb_wavlm_L0-4_c512_trim40"
RLS, LIN, SPL = f"{E}_rlsonly", f"{E}_rlsonly_lin", f"{E}_rlsonly_spl"
REM, PA19, T17 = f"trainremasc_{E}", E, f"train2017_{E}"
PRIMARY = [
    ("P1 RLS - ReMASC Core", RLS, REM, "2017_eval"),
    ("P2 RLS - 2019 PA", RLS, PA19, "2017_eval"),
    ("P3 spline control - linear response", SPL, LIN, "2017_eval"),
    ("P4 ReMASC Core - 2017 V2 train (90k)", REM, T17, "2017_eval"),
    ("P5 RLS - ReMASC Core", RLS, REM, "2021pa_hidden_trim"),
]
rows = []
for name, a, b, test in PRIMARY:
    r = paired(seeds(a), seeds(b), test)
    p = 0.002 if r["p"] == "< 0.002" else float(r["p"])   # 1,000 resamples cannot resolve below 0.002
    rows.append([name, test, r, p])
# Holm: sort by p, multiply the i-th smallest by (m - i), enforce monotonicity
m = len(rows); order = sorted(range(m), key=lambda i: rows[i][3]); adj = [None] * m; run = 0.0
for rank, i in enumerate(order):
    run = max(run, min(1.0, (m - rank) * rows[i][3])); adj[i] = run
lines = ["# Primary contrasts (pp; 95% CI; p; Holm-adjusted p over the 5)", "",
         "| Contrast | Test | Difference | 95% CI | p | Holm p |", "|---|---|---|---|---|---|"]
for (name, test, r, p), h in zip(rows, adj):
    lines.append(f"| {name} | {test} | {r['diff']:+.2f} | [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}] | {r['p']} | "
                 f"{'<= ' if r['p'] == '< 0.002' else ''}{h:.3f} |")
lines += ["", "p-values of '< 0.002' enter Holm as 0.002, so their adjusted values are upper bounds."]
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "primary_contrasts.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
