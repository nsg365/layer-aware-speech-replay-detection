"""
Unified Evaluation CLI for ASVspoof 2017 V2 Replay Attack Detectors.

Supports the CQCC + GMM baseline. WavLM lives in ../codebase_wavelm/.
"""

import argparse
import os
import sys
import numpy as np
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.gmm_backend import GMMReplayDetector
from evaluation.metrics import compute_eer, plot_det_curve, plot_score_distribution


def evaluate_gmm(paths_cfg: dict, split: str):
    output_root = paths_cfg["outputs"]["root"]
    gmm_dir = paths_cfg["outputs"]["gmm_models"]
    cqcc_cache_dir = os.path.join(paths_cfg["outputs"]["cqcc_cache"], split)
    protocol_path = paths_cfg["dataset"][f"{split}_protocol"]

    from data.dataset import parse_protocol
    entries = parse_protocol(protocol_path)

    detector = GMMReplayDetector.load(gmm_dir)

    target_scores = []
    nontarget_scores = []
    records = []

    for entry in entries:
        cache_path = os.path.join(cqcc_cache_dir, os.path.splitext(entry.file_id)[0] + ".npy")
        if not os.path.exists(cache_path):
            raise FileNotFoundError(f"Cached CQCC feature not found: {cache_path}. Run train_gmm.py first.")
        feat = np.load(cache_path)
        score = detector.score_utterance(feat)
        records.append(f"{entry.file_id} {entry.key} {score:.6f}")

        if entry.label == 1:
            target_scores.append(score)
        else:
            nontarget_scores.append(score)

    target_scores = np.array(target_scores)
    nontarget_scores = np.array(nontarget_scores)

    eer, threshold = compute_eer(target_scores, nontarget_scores)
    print(f"\n[GMM Evaluation - {split.upper()}]")
    print(f"Total Trials: {len(entries)} (Genuine: {len(target_scores)}, Spoof: {len(nontarget_scores)})")
    print(f"Equal Error Rate (EER): {eer:.2f}% | Threshold: {threshold:.4f}")

    plots_dir = os.path.join(output_root, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    plot_score_distribution(
        target_scores,
        nontarget_scores,
        eer,
        threshold,
        os.path.join(plots_dir, f"gmm_{split}_score_dist.png"),
        title=f"GMM {split.capitalize()} Score Distribution (EER: {eer:.2f}%)",
    )
    plot_det_curve(
        target_scores,
        nontarget_scores,
        eer,
        os.path.join(plots_dir, f"gmm_{split}_det_curve.png"),
        title=f"GMM {split.capitalize()} DET Curve",
    )


def main():
    parser = argparse.ArgumentParser(description="Evaluate ASVspoof 2017 V2 Model")
    parser.add_argument("--model", type=str, required=True, choices=["gmm"], help="Model type")
    parser.add_argument("--split", type=str, default="dev", choices=["dev", "eval"], help="Split to evaluate")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint (for NN models)")
    parser.add_argument("--paths", type=str, default="config/paths.yaml", help="Path to paths.yaml")
    args = parser.parse_args()

    with open(args.paths, "r") as f:
        paths = yaml.safe_load(f)

    evaluate_gmm(paths, args.split)


if __name__ == "__main__":
    main()
