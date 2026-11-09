"""
ReMASC diversity ablation as a figure: 2017 V2 Eval EER against the number of kept playback devices,
recorders or environments (summarize_remasc_ablation.py writes the per-run CSV). Each dot is one
training run, the line joins the means; dashed lines are the 2019 PA and 2017 V2 train references.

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
REFERENCES = ((34.32, "trained on 2019 PA"), (23.18, "trained on 2017 V2 train"))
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
                runs[(r["axis"], int(r["k"]))].append(float(r["eer_2017_eval"]))

    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for i, (axis, label, color) in enumerate(FACTORS):
        ks = sorted(k for a, k in runs if a == axis)
        offset = (i - 1) * 0.08
        for k in ks:
            ax.scatter(np.full(len(runs[(axis, k)]), k + offset), runs[(axis, k)], s=10, color=color,
                       alpha=0.45, linewidths=0)
        ax.plot([k + offset for k in ks], [np.mean(runs[(axis, k)]) for k in ks], color=color, linewidth=2,
                marker="o", markersize=4, label=label)
    for y, label in REFERENCES:
        ax.axhline(y, color=MUTED, linewidth=1, linestyle="--")
        ax.text(4.25, y + 0.6, label, ha="right", va="bottom", fontsize=7, color=MUTED)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlim(0.75, 4.3)
    ax.set_ylim(10, 50)
    ax.set_xlabel("number of values kept in training")
    ax.set_ylabel("EER on 2017 V2 Eval (%)")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.62, 1.0), fontsize=7)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=300, facecolor="white")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
