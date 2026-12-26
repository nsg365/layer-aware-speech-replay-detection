"""
ReMASC diversity ablation as a figure (paper Fig. 2): 2017 V2 Eval EER for every subset of ReMASC Core's
playback devices, recorders and environments. One panel per factor, one bar per subset (mean over seeds,
error bar +- std); the panel title says what the numbers 1-4 stand for. Playback subsets without either
Sony loudspeaker (devices 3, 4) are drawn as white bars. Dashed lines are the 2019 PA and 2017 V2 train
references.

  python src/plot_diversity_ablation.py --csv revision/p8/ablation_merged.csv \
      --out paper/figures/diversity_ablation.png
"""
import os
import csv
import argparse
import collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# categorical slots 1-3 of the reference palette; keys use ReMASC's own numbering (as in src/train_ecapa.py)
FACTORS = (
    ("playback", "Playback: 1 = headphones, 2 = iPod, 3 = SRS-X11, 4 = SRS-X5", "#2a78d6"),
    ("recorder", "Recorders: 1 = AIY, 2 = ReSp. 4-mic, 3 = ReSp. Core, 4 = Amlogic", "#eb6834"),
    ("env", "Environments: 1 = outdoor, 2 = room 1, 3 = room 2, 4 = vehicle", "#1baf7a"),
)
REFERENCES = ((34.32, "2019 PA"), (21.89, "2017 V2"))  # ECAPA trained on 2019 PA / 2017 V2 train (Tables 2 and 5)
SONY = {"3", "4"}
INK, MUTED, GRID = "#2b2b29", "#6b6b66", "#e4e3df"


def main():
    parser = argparse.ArgumentParser(description="Plot the ReMASC diversity ablation")
    parser.add_argument("--csv", default="revision/p8/ablation_merged.csv")
    parser.add_argument("--out", default="paper/figures/diversity_ablation.png")
    args = parser.parse_args()

    runs = collections.defaultdict(list)
    with open(args.csv) as f:
        for r in csv.DictReader(f):
            if r["axis"] in {a for a, _, _ in FACTORS}:
                runs[(r["axis"], r["subset"])].append(float(r["eer_2017_eval"]))

    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
    fig, axs = plt.subplots(3, 1, figsize=(3.35, 2.75), sharey=True)  # printed column width: 8 pt prints at 8 pt
    for ax, (axis, title, color) in zip(axs, FACTORS):
        subsets = sorted({s for a, s in runs if a == axis}, key=lambda s: (len(s.split(",")), s))
        for i, s in enumerate(subsets):
            eers = runs[(axis, s)]
            no_sony = axis == "playback" and not SONY & set(s.split(","))
            ax.bar(i, np.mean(eers), width=0.72, color="white" if no_sony else color, edgecolor=color,
                   linewidth=1, alpha=1 if no_sony else 0.55, zorder=2)
            ax.errorbar(i, np.mean(eers), yerr=np.std(eers, ddof=1), color=INK, linewidth=0.8, capsize=1.5,
                        capthick=0.8, zorder=3)
        ax.set_xticks(range(len(subsets)))
        ax.set_xticklabels(["".join(s.split(",")) if len(s.split(",")) < 4 else "all" for s in subsets],
                           fontsize=6.2)
        ax.set_xlim(-0.6, len(subsets) - 0.4)
        ax.set_ylim(0, 62)
        ax.set_title(title, fontsize=5.9, color=color, loc="left", pad=2)
        for boundary in (3.5, 9.5, 13.5):  # between subsets of 1, 2, 3 and 4 values
            ax.axvline(boundary, color=GRID, linewidth=0.8, zorder=0)
        for y, _ in REFERENCES:
            ax.axhline(y, color=MUTED, linewidth=0.9, linestyle="--", zorder=0)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for y, label in REFERENCES:
        axs[0].text(len(subsets) - 0.6, y + 1, label, ha="right", va="bottom", fontsize=6, color=MUTED)
    axs[1].set_ylabel("EER on 2017 V2 Eval (%)")
    axs[2].set_xlabel("kept in training (e.g. 13 = values 1 and 3)", fontsize=7)
    fig.tight_layout(pad=0.2, h_pad=0.3)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=300, facecolor="white")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
