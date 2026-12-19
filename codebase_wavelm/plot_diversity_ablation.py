"""
ReMASC diversity ablation as a figure: 2017 V2 Eval EER against the number of kept playback devices,
recorders or environments (summarize_remasc_ablation.py writes the per-run CSV). Each dot is one
training run, the line joins the means; dashed lines are the 2019 PA and 2017 V2 train references.
Playback runs without either Sony loudspeaker (devices 3, 4) are drawn as open circles.

  python codebase_wavelm/plot_diversity_ablation.py --csv outputs/ecapa_remasc_ablation.csv \
      --out outputs/figures/diversity_ablation.png
"""
import os
import csv
import argparse
import collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FACTORS = (("playback", "Playback devices", "#2a78d6"), ("recorder", "Recorders", "#eb6834"),
           ("env", "Environments", "#1baf7a"))  # categorical slots 1-3 of the reference palette
REFERENCES = ((34.32, "trained on 2019 PA"), (21.54, "2017 V2 train, 90k examples"), (21.89, "2017 V2 train, 360k examples"))  # Tables 3 and 5
SONY = {"3", "4"}
INK, MUTED, GRID = "#2b2b29", "#6b6b66", "#e4e3df"


def main():
    parser = argparse.ArgumentParser(description="Plot the ReMASC diversity ablation")
    parser.add_argument("--csv", default="outputs/ecapa_remasc_ablation.csv")
    parser.add_argument("--out", default="outputs/figures/diversity_ablation.png")
    args = parser.parse_args()

    runs = collections.defaultdict(list)
    with open(args.csv) as f:
        for r in csv.DictReader(f):
            if r["axis"] in dict((a, a) for a, _, _ in FACTORS):
                no_sony = r["axis"] == "playback" and not SONY & set(r["subset"].split(","))
                runs[(r["axis"], int(r["k"]))].append((float(r["eer_2017_eval"]), no_sony))

    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
    fig, ax = plt.subplots(figsize=(3.35, 1.85))  # the printed column width, so 8 pt prints at 8 pt
    for i, (axis, label, color) in enumerate(FACTORS):
        ks = sorted(k for a, k in runs if a == axis)
        offset = (i - 1) * 0.08
        for k in ks:
            for eer, open_marker in runs[(axis, k)]:
                ax.scatter(k + offset, eer, s=12 if open_marker else 10, alpha=0.9 if open_marker else 0.45,
                           facecolors="white" if open_marker else color, edgecolors=color,
                           linewidths=1 if open_marker else 0)
        ax.plot([k + offset for k in ks], [np.mean([e for e, _ in runs[(axis, k)]]) for k in ks], color=color,
                linewidth=2, marker="o", markersize=4, label=label)
    ax.scatter([], [], s=12, facecolors="white", edgecolors=FACTORS[0][2], linewidths=1,
               label="playback, no Sony speaker")
    # reference lines, labelled inside the axes at the right (the two 2017 V2 lines are 0.35 pp apart: one label)
    for y, _ in REFERENCES:
        ax.axhline(y, color=MUTED, linewidth=1, linestyle="--", zorder=0)
    ax.text(4.28, REFERENCES[0][0] + 1.2, "trained on 2019 PA", ha="right", va="bottom", fontsize=7, color=MUTED,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85))
    ax.text(4.28, max(REFERENCES[1][0], REFERENCES[2][0]) + 1.2, "trained on 2017 V2", ha="right",
            va="bottom", fontsize=7, color=MUTED,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85))
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlim(0.75, 4.3)
    ax.set_ylim(10, 65)
    ax.set_xlabel("$k$: playback devices, recorders or environments kept")
    ax.set_ylabel("EER on 2017 V2 Eval (%)")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, fontsize=7, handlelength=1.3,
              columnspacing=1.0, borderaxespad=0.2)
    fig.tight_layout(pad=0.2)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=300, facecolor="white")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
