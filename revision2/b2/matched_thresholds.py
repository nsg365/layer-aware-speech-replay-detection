"""
Round 2, B2: matched operating points. For each of the four Table 6 detectors (3 seeds), the CM threshold is the
score below which 10 % (resp. 5 %) of the genuine clips of 2017 V2 Dev fall, so that 90 % (95 %) of Dev genuine
clips pass (2017 V2 Dev has no ASV trials; its genuine clips stand in for target trials). The cascade
(sasv_per_attack.py, ASV threshold from held-out ReMASC speakers) is then run on every test set.
Also: for 2017 V2 Eval, replays accepted against real users accepted as the CM threshold sweeps, one curve per
detector (seeds averaged on a common real-users grid), with the Dev-90 %, Dev-95 % and Dev-EER (P3) points marked.
  btp7thSem/bin/python revision2/b2/matched_thresholds.py   (writes revision2/b2/{thresholds_*.json,per_attack_*.json,B2.md,sweep_2017.{pdf,png}})
"""
import os
import sys
import io
import json
import contextlib
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "codebase_wavelm"))
import sasv_per_attack as spa

OUT = os.path.dirname(os.path.abspath(__file__))
P3 = os.path.join(ROOT, "revision", "p3")
RUNS = [r for runs in spa.DETECTORS.values() for r in runs]
TESTS = [("2017_eval", "2017 V2 Eval"), ("remasc_eval", "ReMASC Eval"), ("2021pa_hidden_trim_device", "2021 PA real"),
         ("2021pa_hidden_notrim_device", "2021 PA simulated"), ("2019_dev", "2019 PA Dev")]
COLORS = {"2019 PA": "#6b6b66", "2017 V2 train": "#d1495b", "ReMASC Core": "#2e8b57", "RLS (simulation only)": "#1b6ca8"}


def dev_genuine(run):
    rows = [l.split() for l in open(os.path.join(P3, "scores", f"{run}__2017_dev.txt"))]
    return np.array([float(r[2]) for r in rows if r[1] == "1"])


def run_spa(name, thr_file):
    out_json = os.path.join(OUT, f"per_attack_{name}.json")
    sys.argv = ["sasv_per_attack.py", "--out", out_json, "--thresholds_from", thr_file]
    with contextlib.redirect_stdout(io.StringIO()):
        spa.main()
    return json.load(open(out_json))


def row(res, group):
    return next(r for r in res["rows"] if r["group"] == group)


def sweep_2017():
    trials, asv = spa.read_asv(os.path.join(ROOT, "outputs", "asv_trial_scores", "2017_eval.txt"))
    clips = [f for _, f, _ in trials]; kinds = np.array([k for _, _, k in trials])
    asv_thr = json.load(open(os.path.join(ROOT, "outputs", "sasv_asv_only.json")))["calibration"]["asv_threshold"]
    asv_ok = asv >= asv_thr
    grid = np.linspace(0, 100, 401)
    curves, points = {}, {}
    for det, runs in spa.DETECTORS.items():
        per = []
        for run in runs:
            sc = spa.read_cm(os.path.join(ROOT, "outputs", "cm_scores_logit", f"{run}__2017_eval.txt"))
            cm = np.array([sc[f] for f in clips])
            # sweep by sorting once: accepted = ASV passes and CM score >= threshold, threshold descending
            order = np.argsort(-cm, kind="mergesort")
            t_ok = (asv_ok & (kinds == "target"))[order]; s_ok = (asv_ok & (kinds == "spoof"))[order]
            tar = np.r_[0, 100 * np.cumsum(t_ok) / (kinds == "target").sum()]
            spf = np.r_[0, 100 * np.cumsum(s_ok) / (kinds == "spoof").sum()]
            per.append(np.interp(grid, tar, spf))  # tar is non-decreasing
            dev = dev_genuine(run)
            pts = {}
            for lab, t in (("Dev 90%", np.percentile(dev, 10)), ("Dev 95%", np.percentile(dev, 5))):
                acc = asv_ok & (cm >= t)
                pts[lab] = (100 * acc[kinds == "target"].mean(), 100 * acc[kinds == "spoof"].mean())
            points.setdefault(det, []).append(pts)
        curves[det] = np.mean(per, axis=0)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7})  # drawn at print size
    fig, ax = plt.subplots(figsize=(2.7, 2.4))
    for det, c in curves.items():
        ax.plot(grid, c, color=COLORS[det], lw=1.5, label=det)
        for lab, mk in (("Dev 90%", "o"), ("Dev 95%", "s")):
            x = np.mean([p[lab][0] for p in points[det]]); y = np.mean([p[lab][1] for p in points[det]])
            ax.plot(x, y, mk, color=COLORS[det], ms=5, mec="white", mew=0.8)
    ax.plot([], [], "o", color="#2b2b29", ms=5, label="90% of Dev genuine pass")
    ax.plot([], [], "s", color="#2b2b29", ms=5, label="95% of Dev genuine pass")
    ax.axhline(90.5, color="#9a9a9a", lw=1, ls="--"); ax.text(99, 92, "ASV alone: 90.5% of replays", fontsize=6, color="#6b6b66", ha="right")
    ax.set_xlabel("real users accepted (%)"); ax.set_ylabel("replays accepted (%)")
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.grid(color="#e4e3df", lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.legend(fontsize=6.5, frameon=False, loc="upper left", handlelength=1.4, borderaxespad=0.2)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"sweep_2017.{ext}"), dpi=200)
    return {det: {"grid_real_users": grid.tolist(), "replays": c.round(2).tolist()} for det, c in curves.items()}


def main():
    thr = {}
    for name, pct in (("dev90", 10), ("dev95", 5)):
        thr[name] = {r: {"threshold": float(np.percentile(dev_genuine(r), pct)), "dev_genuine_pass_pct": 100 - pct} for r in RUNS}
        json.dump(thr[name], open(os.path.join(OUT, f"thresholds_{name}.json"), "w"), indent=1)
    res = {}
    for name in thr:
        f = os.path.join(OUT, f"per_attack_{name}.json")
        res[name] = json.load(open(f)) if os.path.exists(f) else run_spa(name, os.path.join(OUT, f"thresholds_{name}.json"))
    res["devEER"] = json.load(open(os.path.join(P3, "per_attack_dev2017.json")))
    dets = list(spa.DETECTORS)
    md = ["# B2: matched operating points (CM threshold set on 2017 V2 Dev genuine clips; ASV threshold from held-out ReMASC speakers)\n",
          "Shares in %, mean over 3 seeds. Columns: real users (target trials) / impostors (non-targets) / replays accepted.\n"]
    for key, tname in TESTS:
        if key not in res["dev90"]:
            continue
        md += [f"## {tname}\n", "| Detector | Dev 90% pass | Dev 95% pass | Dev EER point (P3) |", "|---|---|---|---|"]
        for d in dets:
            cells = []
            for scheme in ("dev90", "dev95", "devEER"):
                g = res[scheme][key]
                t, n, p = (row(g, x) for x in ("All targets (genuine)", "All non-targets (impostors)", "All replays"))
                cells.append(f"{t.get(d, float('nan')):.1f} / {n.get(d, float('nan')):.1f} / {p.get(d, float('nan')):.1f}" if d in t else "n/a")
            md.append(f"| {d} | " + " | ".join(cells) + " |")
        md.append("")
    sweep = sweep_2017()
    json.dump(sweep, open(os.path.join(OUT, "sweep_2017.json"), "w"))
    md.append("Figure: `revision2/b2/sweep_2017.png` (replays vs real users accepted on 2017 V2 Eval as the CM threshold sweeps; seeds averaged).")
    open(os.path.join(OUT, "B2.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
