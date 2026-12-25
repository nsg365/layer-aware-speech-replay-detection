"""
Training and evaluation pipeline for CQCC + GMM baseline on ASVspoof 2017 V2.

Steps:
1. Extract and cache CQCC features for Train split (using multiprocessing)
2. Fit genuine GMM (lambda_bona) and spoof GMM (lambda_spoof)
3. Extract features and evaluate on Dev split -> compute & report Dev EER
4. Extract features and evaluate on Eval split -> compute & report Eval EER
5. Save scores, DET curves, and score distribution plots
"""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import yaml
from tqdm import tqdm

# Ensure the baseline_cqcc_gmm root is on the python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.dataset import parse_protocol, ProtocolEntry
from utils.audio import load_wav
from features.cqcc import extract_cqcc
from models.gmm_backend import GMMReplayDetector
from evaluation.metrics import compute_eer, plot_det_curve, plot_score_distribution


def process_single_audio(args_tuple):
    """Worker function for multiprocessing CQCC extraction."""
    wav_path, cache_path, cqcc_params = args_tuple
    if os.path.exists(cache_path):
        return cache_path, True

    try:
        y = load_wav(wav_path)
        feat = extract_cqcc(
            y,
            sr=16000,
            fmin=cqcc_params.get("fmin", 15.625),
            fmax=cqcc_params.get("fmax", 8000.0),
            bins_per_octave=cqcc_params.get("bins_per_octave", 96),
            num_octaves=cqcc_params.get("num_octaves", 9),
            hop_length=cqcc_params.get("hop_length", 256),
            resample_density=cqcc_params.get("resample_density", 16),
            n_ceps=cqcc_params.get("n_ceps", 19),
            include_energy=cqcc_params.get("include_energy", True),
            delta_width=cqcc_params.get("delta_width", 5),
            apply_cmvn=cqcc_params.get("apply_cmvn", True),
        )
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        np.save(cache_path, feat.astype(np.float32))
        return cache_path, True
    except Exception as e:
        print(f"Error processing {wav_path}: {e}")
        return cache_path, False


def extract_cqcc_for_split(
    audio_dir: str,
    protocol_path: str,
    cache_dir: str,
    cqcc_params: dict,
    num_workers: int = 4,
) -> list[tuple[str, int, ProtocolEntry]]:
    """
    Extract (or load from cache) CQCC features for an entire split.
    Returns list of (cache_path, label, entry).
    """
    entries = parse_protocol(protocol_path)
    os.makedirs(cache_dir, exist_ok=True)

    tasks = []
    metadata = []
    for entry in entries:
        wav_path = os.path.join(audio_dir, entry.file_id)
        cache_file = os.path.splitext(entry.file_id)[0] + ".npy"
        cache_path = os.path.join(cache_dir, cache_file)
        tasks.append((wav_path, cache_path, cqcc_params))
        metadata.append((cache_path, entry.label, entry))

    print(f"Extracting CQCC features ({len(tasks)} files) using {num_workers} workers...")
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        for _ in tqdm(
            executor.map(process_single_audio, tasks, chunksize=32),
            total=len(tasks),
            desc=f"CQCC extraction ({os.path.basename(cache_dir)})",
        ):
            pass

    return metadata


def evaluate_split(
    detector: GMMReplayDetector,
    metadata: list[tuple[str, int, ProtocolEntry]],
    split_name: str,
    output_dir: str,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Score all trials in a split and compute EER."""
    print(f"Scoring {split_name} split ({len(metadata)} trials)...")

    target_scores = []
    nontarget_scores = []
    score_records = []

    for cache_path, label, entry in tqdm(metadata, desc=f"Scoring {split_name}"):
        feat = np.load(cache_path)
        score = detector.score_utterance(feat)
        score_records.append(f"{entry.file_id} {entry.key} {score:.6f}")

        if label == 1:
            target_scores.append(score)
        else:
            nontarget_scores.append(score)

    target_scores = np.array(target_scores)
    nontarget_scores = np.array(nontarget_scores)

    eer, threshold = compute_eer(target_scores, nontarget_scores)
    print(f"\n[{split_name.upper()}] Equal Error Rate (EER): {eer:.2f}% | Threshold: {threshold:.4f}")

    # Save scores to text file
    scores_dir = os.path.join(output_dir, "scores")
    plots_dir = os.path.join(output_dir, "plots")
    os.makedirs(scores_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    score_file = os.path.join(scores_dir, f"cqcc_gmm_{split_name}_scores.txt")
    with open(score_file, "w") as f:
        for rec in score_records:
            f.write(rec + "\n")
    print(f"Saved scores to {score_file}")

    # Plot score distribution and DET curve
    plot_score_distribution(
        target_scores,
        nontarget_scores,
        eer,
        threshold,
        os.path.join(plots_dir, f"cqcc_gmm_{split_name}_score_dist.png"),
        title=f"CQCC-GMM {split_name.capitalize()} Score Distribution (EER: {eer:.2f}%)",
    )
    plot_det_curve(
        target_scores,
        nontarget_scores,
        eer,
        os.path.join(plots_dir, f"cqcc_gmm_{split_name}_det_curve.png"),
        title=f"CQCC-GMM {split_name.capitalize()} DET Curve",
    )

    return eer, threshold, target_scores, nontarget_scores


def main():
    parser = argparse.ArgumentParser(description="Train and Evaluate CQCC-GMM Baseline")
    parser.add_argument("--config", type=str, default="config/cqcc_gmm.yaml", help="Path to CQCC-GMM config")
    parser.add_argument("--paths", type=str, default="config/paths.yaml", help="Path to paths config")
    parser.add_argument("--num_workers", type=int, default=8, help="Number of CPU workers for feature extraction")
    parser.add_argument("--subsample_frames", type=int, default=None, help="Max frames per class for GMM training (optional speedup)")
    args = parser.parse_args()

    # Load configs
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    with open(args.paths, "r") as f:
        paths = yaml.safe_load(f)

    cqcc_params = cfg.get("cqcc", {})
    gmm_params = cfg.get("gmm", {})

    output_root = paths["outputs"]["root"]
    cqcc_cache_root = paths["outputs"]["cqcc_cache"]
    gmm_model_dir = paths["outputs"]["gmm_models"]

    # 1. Feature Extraction: Train Split
    print("=== Step 1: Feature Extraction (Train Split) ===")
    train_metadata = extract_cqcc_for_split(
        audio_dir=paths["dataset"]["train_audio"],
        protocol_path=paths["dataset"]["train_protocol"],
        cache_dir=os.path.join(cqcc_cache_root, "train"),
        cqcc_params=cqcc_params,
        num_workers=args.num_workers,
    )

    # 2. Pool frames for Genuine and Spoof classes
    print("\n=== Step 2: Pooling Training Frames ===")
    bona_frames = []
    spoof_frames = []

    for cache_path, label, _ in tqdm(train_metadata, desc="Loading train features"):
        feat = np.load(cache_path)
        if label == 1:
            bona_frames.append(feat)
        else:
            spoof_frames.append(feat)

    X_bona = np.vstack(bona_frames)
    X_spoof = np.vstack(spoof_frames)
    print(f"Total Genuine frames: {X_bona.shape[0]} | Total Spoof frames: {X_spoof.shape[0]}")

    if args.subsample_frames is not None:
        if X_bona.shape[0] > args.subsample_frames:
            idx = np.random.choice(X_bona.shape[0], args.subsample_frames, replace=False)
            X_bona = X_bona[idx]
        if X_spoof.shape[0] > args.subsample_frames:
            idx = np.random.choice(X_spoof.shape[0], args.subsample_frames, replace=False)
            X_spoof = X_spoof[idx]
        print(f"Subsampled to Genuine: {X_bona.shape[0]} | Spoof: {X_spoof.shape[0]}")

    # 3. Fit GMMs
    print("\n=== Step 3: Training GMMs ===")
    detector = GMMReplayDetector(
        n_components=gmm_params.get("n_components", 512),
        covariance_type=gmm_params.get("covariance_type", "diag"),
        max_iter=gmm_params.get("max_iter", 100),
        random_state=gmm_params.get("random_state", 42),
        n_init=gmm_params.get("n_init", 1),
    )
    detector.fit(X_bona, X_spoof)
    detector.save(gmm_model_dir)

    # 4. Evaluate Dev Split
    print("\n=== Step 4: Evaluate Dev Split ===")
    dev_metadata = extract_cqcc_for_split(
        audio_dir=paths["dataset"]["dev_audio"],
        protocol_path=paths["dataset"]["dev_protocol"],
        cache_dir=os.path.join(cqcc_cache_root, "dev"),
        cqcc_params=cqcc_params,
        num_workers=args.num_workers,
    )
    dev_eer, dev_thresh, _, _ = evaluate_split(
        detector, dev_metadata, "dev", output_root
    )

    # 5. Evaluate Eval Split
    print("\n=== Step 5: Evaluate Eval Split ===")
    eval_metadata = extract_cqcc_for_split(
        audio_dir=paths["dataset"]["eval_audio"],
        protocol_path=paths["dataset"]["eval_protocol"],
        cache_dir=os.path.join(cqcc_cache_root, "eval"),
        cqcc_params=cqcc_params,
        num_workers=args.num_workers,
    )
    eval_eer, eval_thresh, _, _ = evaluate_split(
        detector, eval_metadata, "eval", output_root
    )

    print("\n" + "=" * 50)
    print(f"FINAL BENCHMARK RESULTS (CQCC + GMM):")
    print(f"Dev EER:  {dev_eer:.2f}% (Threshold: {dev_thresh:.4f})")
    print(f"Eval EER: {eval_eer:.2f}% (Threshold: {eval_thresh:.4f})")
    print("=" * 50)


if __name__ == "__main__":
    main()
