"""
Score distributions of genuine vs replayed clips for each trained detector on each test set
(per-clip scores from eval_ecapa.py --scores_dir). Rows are models (training data), columns are
test sets; each panel shows the share of each class's clips per score bin and the EER. Scores are
softmax genuine probabilities, plotted as log-odds; scores saturated at 0 or 1 land in the end bins.
The share axis is logarithmic, so both those end bins and the overlap in between stay visible.
Well separated classes mean a low EER; the overlap is the error.

  python codebase_wavelm/plot_score_distributions.py --scores_dir outputs/cm_scores \
      --out outputs/figures/score_distributions.png
"""
import os
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

MODELS = (("ecapa_sb_wavlm_L0-4_c512_trim40", "Trained on 2019 PA"),
          ("train2017_ecapa_sb_wavlm_L0-4_c512_trim40", "Trained on 2017 V2 train"),
          ("trainremasc_ecapa_sb_wavlm_L0-4_c512_trim40", "Trained on ReMASC Core"))
TESTS = (("2019_dev", "2019 PA Dev (simulated)"), ("2017_eval", "2017 V2 Eval (real)"),
         ("remasc_eval", "ReMASC Eval (real)"))
IN_DOMAIN = {(0, 0), (1, 1), (2, 2)}  # same corpus as training (2017: different split; ReMASC: unseen speakers)

GENUINE, REPLAY = "#2a78d6", "#eb6834"  # categorical slots 1 and 2 of the reference palette
INK, MUTED, GRID = "#2b2b29", "#6b6b66", "#e4e3df"


def read_scores(path):
    labels, scores = [], []
    with open(path) as f:
        for line in f:
            _, lab, sc = line.split()
            labels.append(int(lab))
            scores.append(float(sc))
    return np.array(labels), np.array(scores)


def eer(labels, scores):
    fpr, tpr, _ = roc_curve(labels, scores)
    i = np.argmin(np.abs((1 - tpr) - fpr))
    return 50.0 * (fpr[i] + 1 - tpr[i])


def main():
    parser = argparse.ArgumentParser(description="Genuine vs replayed score distributions")
    parser.add_argument("--scores_dir", default="outputs/cm_scores")
    parser.add_argument("--out", default="outputs/figures/score_distributions.png")
    args = parser.parse_args()

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
    fig, axes = plt.subplots(len(MODELS), len(TESTS), figsize=(11, 8.2), sharex=True)
    bins = np.linspace(-12, 12, 61)
    for r, (model, model_label) in enumerate(MODELS):
        for c, (test, test_label) in enumerate(TESTS):
            ax = axes[r, c]
            labels, scores = read_scores(os.path.join(args.scores_dir, f"{model}__{test}.txt"))
            p = np.clip(scores, 1e-6, 1 - 1e-6)
            logit = np.clip(np.log(p / (1 - p)), bins[0], bins[-1])
            for cls, kw in ((1, dict(color=GENUINE, alpha=0.55, edgecolor="white", linewidth=0.5,
                                     label="Genuine")),
                            (0, dict(histtype="step", color=REPLAY, linewidth=2, label="Replay"))):
                x = logit[labels == cls]
                ax.hist(x, bins=bins, weights=np.full(len(x), 100.0 / len(x)), **kw)
            ax.set_yscale("log")
            ax.set_ylim(0.01, 100)
            tag = "  (same corpus)" if (r, c) in IN_DOMAIN else ""
            ax.set_title(f"EER {eer(labels, scores):.2f}%{tag}", fontsize=9, color=INK, loc="left")
            ax.grid(axis="x", color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            ax.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"] if c == 0 else [])
            ax.tick_params(axis="y", which="minor", left=False)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if r == 0:
                ax.annotate(test_label, xy=(0.5, 1.22), xycoords="axes fraction", ha="center",
                            fontsize=10, fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"{model_label}\n% of clips (log scale)", fontsize=9)
            if r == len(MODELS) - 1:
                ax.set_xlabel("score (log-odds of genuine)")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=200, facecolor="white")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
