"""
Revision P3 (local, no GPU): the per-attack cascade analysis of Tables 8-9 with CM thresholds fixed
WITHOUT test data, for the four detectors of Table 8 (3 seeds each). Two thresholds per run:
  calib    the EER point on the RLS calibration set (2019 PA Dev genuine clips + one RLS pseudo-replay
           each, generator seed 999; revision/p3/scores/<run>__rls_calibration.txt)
  dev2017  the EER point on 2017 V2 Dev (revision/p3/scores/<run>__2017_dev.txt)
plus, for reference, the paper's test-set operating point (10% of genuine target trials rejected).
Everything else is sasv_per_attack.py unchanged (ASV threshold from held-out ReMASC Core speakers).

Outputs in revision/p3: thresholds_{calib,dev2017}.json, per_attack_{paper,calib,dev2017}.json, P3_REPORT.md.

  btp7thSem/bin/python revision/p3/fixed_thresholds.py
"""
import os
import sys
import json
import collections
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "codebase_wavelm"))
from sasv_eval import eer_threshold
import sasv_per_attack as spa

OUT = os.path.join(ROOT, "revision", "p3")
SCORES = os.path.join(OUT, "scores")
RUNS = [r for runs in spa.DETECTORS.values() for r in runs]
SCHEMES = collections.OrderedDict([("paper", "10% FRR on the test set"), ("calib", "EER point, RLS calibration set"),
                                   ("dev2017", "EER point, 2017 V2 Dev")])
TESTS = collections.OrderedDict([("2017_eval", "2017 V2 Eval"), ("remasc_eval", "ReMASC Eval"),
                                 ("2021pa_hidden_trim", "2021 PA real"), ("2021pa_hidden_notrim", "2021 PA simulated"),
                                 ("2019_dev", "2019 PA Dev")])


def thresholds(suffix):
    out = {}
    for run in RUNS:
        rows = [l.split() for l in open(os.path.join(SCORES, f"{run}__{suffix}.txt"))]
        lab, s = np.array([int(r[1]) for r in rows]), np.array([float(r[2]) for r in rows])
        eer, thr = eer_threshold(s[lab == 1], s[lab == 0])
        out[run] = {"threshold": float(thr), "eer_on_set": round(float(eer), 2), "n": len(rows)}
    return out


def run_analysis(name, extra):
    out_json = os.path.join(OUT, f"per_attack_{name}.json")
    sys.argv = ["sasv_per_attack.py", "--out", out_json] + extra
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        spa.main()
    return json.load(open(out_json))


def row(res, group):
    return next((r for r in res["rows"] if r["group"] == group), None)


def main():
    thr = {s: thresholds(f) for s, f in (("calib", "rls_calibration"), ("dev2017", "2017_dev"))}
    for s in thr:
        json.dump(thr[s], open(os.path.join(OUT, f"thresholds_{s}.json"), "w"), indent=1)
    res = {"paper": run_analysis("paper", ["--cm_frr", "10"])}
    for s in ("calib", "dev2017"):
        res[s] = run_analysis(s, ["--thresholds_from", os.path.join(OUT, f"thresholds_{s}.json")])
    dets = list(spa.DETECTORS)
    md = ["# P3: cascade acceptance with CM thresholds fixed without test data\n",
          "ASV threshold 0.356652 (held-out ReMASC Core speakers) in every case. CM thresholds: **paper** = the "
          "score below which 10% of the test set's genuine target trials fall (set with test labels; Tables 8-9); "
          "**calib** = EER point on 2019 PA Dev genuine + RLS pseudo-replays (seed 999); **dev2017** = EER point on "
          "2017 V2 Dev. Shares in %, mean over 3 seeds per detector.\n",
          "## Thresholds per run (log-odds) and the EER of the run on the calibration set\n",
          "| Run | calib threshold | calib-set EER | dev2017 threshold | 2017 Dev EER |", "|---|---|---|---|---|"]
    for r in RUNS:
        md.append(f"| {r} | {thr['calib'][r]['threshold']:.3f} | {thr['calib'][r]['eer_on_set']:.2f} | "
                  f"{thr['dev2017'][r]['threshold']:.3f} | {thr['dev2017'][r]['eer_on_set']:.2f} |")
    md.append("\n## Overall acceptance per test set: real users (targets), impostors (non-targets), replays\n")
    for test, tname in TESTS.items():
        key = test if test in res["paper"] else (f"{test}_device" if f"{test}_device" in res["paper"] else None)
        if key is None:
            continue
        md.append(f"### {tname}\n")
        md.append("| Detector | Scheme | Targets accepted | Non-targets accepted | Replays accepted |")
        md.append("|---|---|---|---|---|")
        asv = row(res["paper"][key], "All targets (genuine)")
        non = row(res["paper"][key], "All non-targets (impostors)")
        rep = row(res["paper"][key], "All replays")
        md.append(f"| ASV alone | - | {asv['asv_alone']:.1f} | {non['asv_alone']:.1f} | {rep['asv_alone']:.1f} |")
        for d in dets:
            for s in SCHEMES:
                t, n, p = (row(res[s][key], g) for g in ("All targets (genuine)", "All non-targets (impostors)", "All replays"))
                if d in t:
                    md.append(f"| {d} | {s} | {t[d]:.1f} | {n[d]:.1f} | {p[d]:.1f} |")
        md.append("")
    md.append("## Per-condition replay acceptance (calib / dev2017; paper in brackets)\n")
    for key, title in [("2017_eval", "2017 V2 Eval by playback device type"), ("2017_eval_env", "2017 V2 Eval by environment"),
                       ("2017_eval_rec", "2017 V2 Eval by recording device"), ("remasc_eval_playback", "ReMASC Eval by playback device"),
                       ("remasc_eval_env", "ReMASC Eval by environment"), ("2021pa_hidden_trim_device", "2021 PA real by replay device"),
                       ("2021pa_hidden_trim_distance", "2021 PA real by attacker-to-talker distance"),
                       ("2019_dev", "2019 PA Dev by attack")]:
        if key not in res["paper"]:
            continue
        md.append(f"### {title}\n")
        md.append("| Condition | Trials | ASV | " + " | ".join(dets) + " |")
        md.append("|---|---|---|" + "---|" * len(dets))
        groups = [r["group"] for r in res["paper"][key]["rows"] if r["group"] not in ("All targets (genuine)", "All non-targets (impostors)")]
        if key == "2017_eval":
            groups = [g for g in groups if g in spa.TYPES_2017 or g == "All replays"]
        for g in groups:
            cells = []
            for d in dets:
                v = [row(res[s][key], g).get(d) for s in ("calib", "dev2017", "paper")]
                cells.append("n/a" if v[0] is None else f"{v[0]:.1f} / {v[1]:.1f} ({v[2]:.1f})")
            r0 = row(res["paper"][key], g)
            md.append(f"| {g} | {r0['trials']} | {r0['asv_alone']:.1f} | " + " | ".join(cells) + " |")
        md.append("")
    open(os.path.join(OUT, "P3_REPORT.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
