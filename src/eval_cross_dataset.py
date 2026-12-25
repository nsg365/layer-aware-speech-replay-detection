"""
Cross-Dataset Evaluation Script (Week 5).
Evaluates models trained on ASVspoof 2019 PA against ASVspoof 2017 V2 Eval
(zero-shot, no retraining).
"""
import os
import argparse
import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from models.classifiers import LCNN
from models.fusion import (
    CachedEarlyFusionConcat,
    CachedGatedFusion,
    CachedCrossAttentionFusion,
    CachedWavLMOnly
)
from eval import evaluate_eer
from data.dataset import fit_frames


def parse_2017_protocol(protocol_path: str):
    """
    Parses ASVspoof 2017 V2 protocol file.
    Format: <filename.wav> <genuine|spoof> <speaker> <session> <env> <playback> <recorder>
    Returns list of (file_id_without_extension, label_int).
    """
    entries = []
    with open(protocol_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            file_id = os.path.splitext(parts[0])[0]  # strip .wav
            label = 1 if parts[1].lower() == "genuine" else 0
            entries.append((file_id, label))
    return entries


class CrossDatasetCachedDataset(Dataset):
    """
    Loads pre-cached CQT and WavLM features for ASVspoof 2017 V2 evaluation.
    """
    def __init__(self, cqt_dir, wavlm_dir, protocol_path, max_frames=250, pad_mode="constant",
                 load_cqt=True):
        self.cqt_dir = cqt_dir
        self.wavlm_dir = wavlm_dir
        self.load_cqt = load_cqt
        self.entries = parse_2017_protocol(protocol_path)
        self.max_frames = max_frames
        self.pad_mode = pad_mode

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        file_id, label = self.entries[idx]

        # CQT (skipped for the WavLM-only baseline)
        if self.load_cqt:
            cqt_path = os.path.join(self.cqt_dir, f"{file_id}.npy")
            try:
                cqt = fit_frames(np.load(cqt_path), self.max_frames, self.pad_mode)
            except Exception:
                cqt = np.zeros((432, self.max_frames), dtype=np.float32)

            cqt_tensor = torch.from_numpy(cqt).unsqueeze(0).float()
        else:
            cqt_tensor = torch.zeros(1)

        # WavLM pooled (13, 1536)
        wavlm_path = os.path.join(self.wavlm_dir, f"{file_id}.npy")
        try:
            wavlm = np.load(wavlm_path)
        except Exception:
            wavlm = np.zeros((13, 1536), dtype=np.float32)

        wavlm_tensor = torch.from_numpy(wavlm).float()
        return cqt_tensor, wavlm_tensor, label, file_id


class CQTOnlyDataset(Dataset):
    """Wrapper that returns only CQT for standalone LCNN evaluation."""
    def __init__(self, cqt_dir, protocol_path, max_frames=250, pad_mode="constant"):
        self.cqt_dir = cqt_dir
        self.entries = parse_2017_protocol(protocol_path)
        self.max_frames = max_frames
        self.pad_mode = pad_mode

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        file_id, label = self.entries[idx]
        cqt_path = os.path.join(self.cqt_dir, f"{file_id}.npy")
        try:
            cqt = fit_frames(np.load(cqt_path), self.max_frames, self.pad_mode)
        except Exception:
            cqt = np.zeros((432, self.max_frames), dtype=np.float32)

        cqt_tensor = torch.from_numpy(cqt).unsqueeze(0).float()
        return cqt_tensor, label, file_id


def evaluate_lcnn(model, loader, device):
    model.eval()
    scores, labels = [], []
    with torch.no_grad():
        for cqt_x, y, _ in tqdm(loader, desc="  LCNN Eval", leave=False):
            cqt_x = cqt_x.to(device)
            out = model(cqt_x)
            probs = torch.softmax(out, dim=1)
            scores.extend(probs[:, 1].cpu().numpy())
            labels.extend(y if isinstance(y, list) else y.numpy())
    eer, th = evaluate_eer(scores, labels)
    return eer * 100.0, th


def evaluate_fusion(model, loader, device):
    model.eval()
    scores, labels = [], []
    with torch.no_grad():
        for cqt_x, wavlm_x, y, _ in tqdm(loader, desc="  Fusion Eval", leave=False):
            cqt_x = cqt_x.to(device)
            wavlm_x = wavlm_x.to(device)
            out = model(cqt_x, wavlm_x)
            probs = torch.softmax(out, dim=1)
            scores.extend(probs[:, 1].cpu().numpy())
            labels.extend(y if isinstance(y, list) else y.numpy())
    eer, th = evaluate_eer(scores, labels)
    return eer * 100.0, th


def main():
    parser = argparse.ArgumentParser(description="Cross-Dataset Evaluation on ASVspoof 2017 V2")
    parser.add_argument("--protocol", required=True, help="2017 V2 eval protocol file")
    parser.add_argument("--cqt_dir", required=True, help="2017 eval CQT cache dir")
    parser.add_argument("--wavlm_dir", required=True, help="2017 eval WavLM cache dir")
    parser.add_argument("--checkpoint_dir", default="outputs/checkpoints")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--out_json", default="outputs/cross_dataset_results.json")
    parser.add_argument("--pad_mode", default="constant", choices=["constant", "wrap"],
                        help="CQT padding for short utterances (constant = legacy 0 dB padding)")
    parser.add_argument("--models", default="lcnn,concat,gated,cross_attention,wavlm_only",
                        help="Comma-separated subset of: lcnn, concat, gated, cross_attention, wavlm_only")
    parser.add_argument("--append_json", action="store_true",
                        help="Merge results into an existing --out_json instead of overwriting it")
    parser.add_argument("--tag", default="",
                        help="Checkpoint suffix: loads lcnn{tag}_best.pt, fusion_concat{tag}_best.pt, ...")
    args = parser.parse_args()
    models = set(args.models.split(","))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nw = 0 if device.type == "mps" else min(os.cpu_count() or 1, 8)
    print(f"Cross-Dataset Evaluation | Device: {device} | Workers: {nw} | "
          f"pad_mode: {args.pad_mode} | tag: '{args.tag}'")

    results = {}

    # ── 1. LCNN Baseline ──────────────────────────────────────
    lcnn_ckpt = os.path.join(args.checkpoint_dir, f"lcnn{args.tag}_best.pt")
    if "lcnn" not in models:
        print("Skipping LCNN (not in --models).")
    elif os.path.exists(lcnn_ckpt):
        print("\n[1] Evaluating LCNN-CQT Baseline on 2017-V2 Eval...")
        cqt_set = CQTOnlyDataset(args.cqt_dir, args.protocol, pad_mode=args.pad_mode)
        cqt_loader = DataLoader(cqt_set, batch_size=args.batch_size, shuffle=False, num_workers=nw)

        lcnn = LCNN(num_classes=2).to(device)
        ckpt = torch.load(lcnn_ckpt, map_location=device, weights_only=False)
        lcnn.load_state_dict(ckpt["model_state_dict"])

        eer_2019 = round(ckpt["eer"] * 100.0, 2) if "eer" in ckpt else 5.45
        eer, th = evaluate_lcnn(lcnn, cqt_loader, device)
        print(f"    LCNN-CQT  →  2017-Eval EER: {eer:.2f}%  (Threshold: {th:.4f})")
        results[f"lcnn_baseline{args.tag}"] = {"eer_2017_eval": round(eer, 2), "eer_2019_dev": eer_2019,
                                               "generalization_drop": round(eer - eer_2019, 2),
                                               "pad_mode": args.pad_mode}
    else:
        print(f"WARNING: {lcnn_ckpt} not found, skipping LCNN eval.")

    # ── 2. Fusion Models ──────────────────────────────────────
    fusion_set = CrossDatasetCachedDataset(args.cqt_dir, args.wavlm_dir, args.protocol,
                                           pad_mode=args.pad_mode)
    fusion_loader = DataLoader(fusion_set, batch_size=args.batch_size, shuffle=False, num_workers=nw)
    wavlm_set = CrossDatasetCachedDataset(args.cqt_dir, args.wavlm_dir, args.protocol, load_cqt=False)
    wavlm_loader = DataLoader(wavlm_set, batch_size=args.batch_size, shuffle=False, num_workers=nw)

    fusion_configs = [
        ("fusion_concat", "Early Concat Fusion", CachedEarlyFusionConcat, 4.59),
        ("fusion_gated",  "Gated Fusion",        CachedGatedFusion,        4.72),
        ("fusion_cross_attention", "Cross-Attention Fusion", CachedCrossAttentionFusion, 4.89),
        ("wavlm_only", "WavLM-only Baseline", CachedWavLMOnly, None),
    ]
    fusion_configs = [c for c in fusion_configs if c[0].replace("fusion_", "", 1) in models]

    for ckpt_name, label, ModelClass, eer_2019 in fusion_configs:
        ckpt_path = os.path.join(args.checkpoint_dir, f"{ckpt_name}{args.tag}_best.pt")
        if not os.path.exists(ckpt_path):
            print(f"WARNING: {ckpt_path} not found, skipping {label}.")
            continue

        print(f"\n[{fusion_configs.index((ckpt_name, label, ModelClass, eer_2019)) + 2}] Evaluating {label} on 2017-V2 Eval...")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = ModelClass(num_classes=2, **ckpt.get("model_kwargs", {})).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        eer_2019 = round(ckpt.get("best_eer", eer_2019), 2)

        loader = wavlm_loader if ckpt_name == "wavlm_only" else fusion_loader
        eer, th = evaluate_fusion(model, loader, device)
        print(f"    {label}  →  2017-Eval EER: {eer:.2f}%  (Threshold: {th:.4f})")
        results[f"{ckpt_name}{args.tag}"] = {"eer_2017_eval": round(eer, 2), "eer_2019_dev": eer_2019,
                                             "generalization_drop": round(eer - eer_2019, 2),
                                             "pad_mode": args.pad_mode}

    # ── Summary ───────────────────────────────────────────────
    print("\n" + "=" * 72)
    print(f"{'Model':<32} {'2019-PA Dev':>12} {'2017-V2 Eval':>14} {'Drop':>8}")
    print("-" * 72)
    for name, r in results.items():
        print(f"{name:<32} {r['eer_2019_dev']:>11.2f}% {r['eer_2017_eval']:>13.2f}% {r['generalization_drop']:>+7.2f}%")
    print("=" * 72)

    if args.append_json and os.path.exists(args.out_json):
        with open(args.out_json) as f:
            results = {**json.load(f), **results}
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {args.out_json}")


if __name__ == "__main__":
    main()
