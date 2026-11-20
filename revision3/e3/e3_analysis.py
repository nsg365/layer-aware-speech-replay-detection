"""
Round 3, E3 analysis.
 b. Strength-matched control: the loudspeaker's linear response replaced by a random smooth spline filter whose
    300-7000 Hz deviation is drawn from the linear-response distribution (deviation.json), in exactly the setting of
    "linear response only" (Table 6). EER on 2017 V2 Eval, ReMASC Eval, ReplayDF; paired cluster bootstrap
    control - linear response only (2017 V2, ReMASC; ReplayDF has no linear-only scores: ablation runs were not scored
    on it).
 c. Plot: 2017 V2 Eval EER (mean +- sd over 3 seeds) against the median deviation (IQR bars) for every simulation-only
    variant with a linear filter (Tables 6, 7), the control and RawBoost.
Rule (fixed before the run): control at least 5 points worse than linear response only on 2017 V2 and significant ->
the "loudspeaker-like shape" claim stands; within 5 points and not significant -> rewritten as "strong random spectral
colouring" (abstract included). The review's rule has no third branch; a result in neither case (>= 5 points but not
significant, or < 5 points but significant) is reported as it is, and the "loudspeaker-like shape" claim, which needs
the first case, does not stand as written.
  btp7thSem/bin/python revision3/e3/e3_analysis.py   (writes revision3/e3/e3.{md,json}, e3_deviation_eer.{pdf,png})
"""
import os
import sys
import json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from rcommon import seeds, OURS, eer_stats, paired

P = f"{OURS}_rlsonly"
CONTROL = seeds(f"{P}_spl")
LINEAR = seeds(f"{P}_lin")
# deviation.json variant -> run base (3 seeds each); variants without a linear filter are left out of the plot
RUNS = {"linear response only": f"{P}_lin", "linear + non-linearity": f"{P}_linnon", "full RLS": P,
        "bass roll-off only": f"{P}_bas", "treble roll-off only": f"{P}_tre", "resonances only": f"{P}_pea",
        "bass + treble roll-off": f"{P}_bastre", "control: first-order high-pass": f"{P}_hig",
        "bass cut-off halved": f"{P}_p1bass_half", "bass cut-off doubled": f"{P}_p1bass_double",
        "treble cut-off halved": f"{P}_p1treble_half", "treble cut-off doubled": f"{P}_p1treble_double",
        "resonance gain halved": f"{P}_p1peaks_half", "resonance gain doubled": f"{P}_p1peaks_double",
        "small-loudspeaker ranges": f"{P}_p4small", "large-loudspeaker ranges": f"{P}_p4large",
        "wider: bass to 40 Hz, treble rise": f"{P}_p9wide", "wider + far-field room (loudspeaker as wider)": f"{P}_p9wide_far",
        "RawBoost instead of the loudspeaker (h_1)": f"{P}_rawboost",
        "measured headphones (all replays)": f"{P}_meas1", "measured headphones (half)": f"{P}_meas0.5",
        "spline control (E3b)": f"{P}_spl"}


def plot(points):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ink, mute = "#3a3a3a", "#9a9a9a"
    for p in points:
        hl = p["name"] in ("spline control (E3b)", "linear response only")
        col = {"spline control (E3b)": "#c0392b", "linear response only": "#1f5fa8"}.get(p["name"], mute)
        ax.errorbar(p["median"], p["eer"], xerr=[[p["median"] - p["q1"]], [p["q3"] - p["median"]]], yerr=p["sd"],
                    fmt="o", ms=6 if hl else 4.5, color=col, ecolor=col, elinewidth=0.8, capsize=0,
                    mec="white", mew=1, zorder=3 if hl else 2)
    lab = {"treble roll-off only": ("treble only", (7, -3)), "control: first-order high-pass": ("high-pass", (7, -3)),
           "bass roll-off only": ("bass only", (7, -3)), "RawBoost instead of the loudspeaker (h_1)": ("RawBoost", (0, 8)),
           "resonance gain doubled": ("resonance gain x2", (0, 8)), "measured headphones (all replays)": ("headphones (all)", (7, -3)),
           "large-loudspeaker ranges": ("large ranges", (-7, -3))}
    for p in points:
        if p["name"] in lab:
            t, off = lab[p["name"]]
            ax.annotate(t, (p["median"], p["eer"]), xytext=off, textcoords="offset points", fontsize=7, color=ink,
                        ha="right" if off[0] < 0 else ("center" if off[0] == 0 else "left"), va="center" if off[1] < 0 else "bottom")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color="#1f5fa8", label="linear response only"),
                       Line2D([], [], marker="o", ls="", color="#c0392b", label="spline control, matched deviation"),
                       Line2D([], [], marker="o", ls="", color=mute, label="other simulation-only variants")],
              fontsize=7, frameon=False, loc="upper right")
    ax.set_xlabel("median spectral deviation of the replay filter, 300-7000 Hz (dB)", fontsize=8, color=ink)
    ax.set_ylabel("2017 V2 Eval EER (%)", fontsize=8, color=ink)
    ax.tick_params(labelsize=7, colors=ink)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, color="#e5e5e5", lw=0.5)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"e3_deviation_eer.{ext}"), dpi=200)


def main():
    dev = json.load(open(os.path.join(HERE, "deviation.json")))["variants"]
    res = {"eer": {}, "paired": {}}
    for name, runs in {"Spline control (E3b)": CONTROL, "Linear response only (Table 6)": LINEAR}.items():
        res["eer"][name] = {}
        for t in ("2017_eval", "remasc_eval", "replaydf_bonafide"):
            try:
                res["eer"][name][t] = eer_stats(runs, t)
            except FileNotFoundError:
                res["eer"][name][t] = None
    for t in ("2017_eval", "remasc_eval"):
        res["paired"][t] = paired(CONTROL, LINEAR, t)
    d = res["paired"]["2017_eval"]
    if d["diff"] >= 5 and d["significant"]:
        res["rule"] = "control >= 5 points worse and significant: the 'loudspeaker-like shape' claim stands"
    elif abs(d["diff"]) < 5 and not d["significant"]:
        res["rule"] = "control within 5 points, not significant: rewrite as 'strong random spectral colouring'"
    else:
        res["rule"] = ("neither case (gap >= 5 points but not significant, or < 5 but significant): reported as it is; the "
                       "'loudspeaker-like shape' claim needs the first case and does not stand as written")
    pts = []
    for name, base in RUNS.items():
        e = eer_stats(seeds(base), "2017_eval")
        pts.append({"name": name, "run": base, "median": dev[name]["median"], "q1": dev[name]["q1"], "q3": dev[name]["q3"],
                    "eer": e["mean"], "sd": e["sd"]})
    res["points"] = pts
    plot(pts)
    json.dump(res, open(os.path.join(HERE, "e3.json"), "w"), indent=1)
    fmt = lambda e: "n/a" if e is None else f"{e['mean']:.2f} ± {e['sd']:.2f}"
    with open(os.path.join(HERE, "e3.md"), "w") as f:
        f.write("# E3: strength-matched spline control\n\n| Training (simulation only) | 2017 V2 Eval | ReMASC Eval | ReplayDF |\n|---|---|---|---|\n")
        for n, row in res["eer"].items():
            f.write(f"| {n} | " + " | ".join(fmt(row[t]) for t in ("2017_eval", "remasc_eval", "replaydf_bonafide")) + " |\n")
        f.write("\n## Control - linear response only (paired cluster bootstrap)\n\n| Test | A - B | 95% CI | p |\n|---|---|---|---|\n")
        for t, r in res["paired"].items():
            f.write(f"| {t} | {r['diff']:+.2f} | [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}] | {r['p']} |\n")
        f.write("\n## E3c points (2017 V2 Eval EER vs median deviation)\n\n| Variant | median dev (IQR) | 2017 V2 EER |\n|---|---|---|\n")
        for p in sorted(pts, key=lambda p: p["median"]):
            f.write(f"| {p['name']} | {p['median']:.2f} ({p['q1']:.2f}-{p['q3']:.2f}) | {p['eer']:.2f} ± {p['sd']:.2f} |\n")
        f.write(f"\n**Rule:** {res['rule']}\n")
    print(open(os.path.join(HERE, "e3.md")).read())


if __name__ == "__main__":
    main()
