"""
Training script for Layer-Aware Fusion Architectures (Week 4 Milestone).
Trains EarlyFusionConcat, GatedFusion, or CrossAttentionFusion using pre-cached
CQT features and pre-cached 13-layer WavLM pooled features.
"""
import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from data.dataset import parse_protocol, fit_frames
from models.fusion import (
    CachedEarlyFusionConcat,
    CachedGatedFusion,
    CachedCrossAttentionFusion,
    CachedWavLMOnly
)
from eval import evaluate_eer


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class DualModalCachedDataset(Dataset):
    """
    Dataset returning both CQT spectrogram and 13-layer pooled WavLM features for each trial.
    """
    def __init__(self, cqt_dir: str, wavlm_dir: str, protocol_path: str, max_frames: int = 250,
                 pad_mode: str = "constant", random_crop: bool = False, load_cqt: bool = True):
        self.cqt_dir = cqt_dir
        self.load_cqt = load_cqt
        self.wavlm_dir = wavlm_dir
        self.entries = parse_protocol(protocol_path)
        self.max_frames = max_frames
        self.pad_mode = pad_mode
        self.random_crop = random_crop

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int):
        entry = self.entries[idx]
        file_id = entry.file_id

        # 1. Load CQT Spectrogram (skipped for the WavLM-only baseline)
        if self.load_cqt:
            cqt_path = os.path.join(self.cqt_dir, f"{file_id}.npy")
            try:
                cqt = np.load(cqt_path)
            except Exception:
                cqt = np.zeros((432, self.max_frames), dtype=np.float32)

            # Pad or truncate time frames to max_frames
            cqt = fit_frames(cqt, self.max_frames, self.pad_mode, self.random_crop)

            cqt_tensor = torch.from_numpy(cqt).unsqueeze(0).float() # (1, 432, 250)
        else:
            cqt_tensor = torch.zeros(1)

        # 2. Load 13-layer pooled WavLM features
        wavlm_path = os.path.join(self.wavlm_dir, f"{file_id}.npy")
        try:
            wavlm_feats = np.load(wavlm_path) # (13, 1536)
        except Exception:
            wavlm_feats = np.zeros((13, 1536), dtype=np.float32)

        wavlm_tensor = torch.from_numpy(wavlm_feats).float() # (13, 1536)
        label_tensor = torch.tensor(entry.label, dtype=torch.long)

        return cqt_tensor, wavlm_tensor, label_tensor, file_id


def compute_wavlm_stats(wavlm_dir, entries):
    """Per-layer mean/std of cached (13, 1536) WavLM vectors over the training set."""
    total, sq, n = None, None, 0
    for entry in tqdm(entries, desc="WavLM train stats", leave=False):
        path = os.path.join(wavlm_dir, f"{entry.file_id}.npy")
        if not os.path.exists(path):
            continue
        x = np.load(path).astype(np.float64)
        total = x if total is None else total + x
        sq = x * x if sq is None else sq + x * x
        n += 1
    mean = total / n
    std = np.sqrt(np.maximum(sq / n - mean * mean, 0.0)) + 1e-5
    return torch.from_numpy(mean).float(), torch.from_numpy(std).float()


def train_epoch(model, loader, criterion, optimizer, device, aux_weight=0.0):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    pbar = tqdm(loader, desc="Training", leave=False)
    for cqt_x, wavlm_x, labels, _ in pbar:
        cqt_x = cqt_x.to(device)
        wavlm_x = wavlm_x.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        if aux_weight > 0:
            # Per-branch auxiliary losses keep both branches discriminative on their own
            outputs, cqt_logits, wavlm_logits = model(cqt_x, wavlm_x, return_aux=True)
            loss = criterion(outputs, labels) + aux_weight * (
                criterion(cqt_logits, labels) + criterion(wavlm_logits, labels))
        else:
            outputs = model(cqt_x, wavlm_x)
            loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        pbar.set_postfix({"loss": f"{loss.item():.4f}", "acc": f"{correct/total:.4f}"})

    return running_loss / total, correct / total


def eval_epoch(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    all_scores, all_labels = [], []

    with torch.no_grad():
        pbar = tqdm(loader, desc="Evaluating", leave=False)
        for cqt_x, wavlm_x, labels, _ in pbar:
            cqt_x = cqt_x.to(device)
            wavlm_x = wavlm_x.to(device)
            labels = labels.to(device)

            outputs = model(cqt_x, wavlm_x)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * labels.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            probs = torch.softmax(outputs, dim=1)
            all_scores.extend(probs[:, 1].cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return running_loss / total, correct / total, all_scores, all_labels


def main():
    parser = argparse.ArgumentParser(description="Train Feature Fusion Models")
    parser.add_argument("--fusion_type", type=str, default="gated",
                        choices=["concat", "gated", "cross_attention", "wavlm_only"],
                        help="Fusion strategy to train")
    parser.add_argument("--cqt_train", type=str, default="outputs/cqt_cache/train")
    parser.add_argument("--cqt_dev", type=str, default="outputs/cqt_cache/dev")
    parser.add_argument("--wavlm_train", type=str, default="outputs/wavlm_cache/train")
    parser.add_argument("--wavlm_dev", type=str, default="outputs/wavlm_cache/dev")
    parser.add_argument("--train_proto", type=str, required=True)
    parser.add_argument("--dev_proto", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--save_dir", type=str, default="outputs/checkpoints")
    parser.add_argument("--out_json", type=str, default="outputs/fusion_results.json")
    parser.add_argument("--pad_mode", type=str, default="constant", choices=["constant", "wrap"],
                        help="CQT padding for short utterances (constant = legacy 0 dB padding)")
    parser.add_argument("--random_crop", action="store_true",
                        help="Random 250-frame crop of long training utterances")
    parser.add_argument("--tag", type=str, default="",
                        help="Suffix for checkpoint name and results key, e.g. '_wrap'")
    # Branch balancing (concat / gated only); all off by default
    parser.add_argument("--aux_weight", type=float, default=0.0,
                        help="Weight of per-branch auxiliary losses (0 = off, e.g. 0.5)")
    parser.add_argument("--modality_dropout", type=float, default=0.0,
                        help="Fraction of training samples with one branch zeroed (0 = off, e.g. 0.3)")
    parser.add_argument("--standardize_wavlm", action="store_true",
                        help="Z-score WavLM input with 2019 train per-layer statistics")
    args = parser.parse_args()
    run_name = f"{args.fusion_type}{args.tag}"

    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)

    device = get_device()
    nw = 0 if device.type == "mps" else min(os.cpu_count() or 1, 8)
    print(f"Device: {device} | num_workers: {nw} | Model: {args.fusion_type.upper()} | "
          f"pad_mode: {args.pad_mode} | random_crop: {args.random_crop}")

    # 1. Datasets and Loaders
    load_cqt = args.fusion_type != "wavlm_only"
    train_set = DualModalCachedDataset(args.cqt_train, args.wavlm_train, args.train_proto,
                                       pad_mode=args.pad_mode, random_crop=args.random_crop,
                                       load_cqt=load_cqt)
    dev_set = DualModalCachedDataset(args.cqt_dev, args.wavlm_dev, args.dev_proto,
                                     pad_mode=args.pad_mode, load_cqt=load_cqt)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=nw, pin_memory=(device.type == "cuda"))
    dev_loader = DataLoader(dev_set, batch_size=args.batch_size, shuffle=False,
                            num_workers=nw, pin_memory=(device.type == "cuda"))

    # 2. Select Fusion Model
    model_kwargs = {}
    if args.fusion_type == "wavlm_only":
        if args.aux_weight > 0 or args.modality_dropout > 0:
            parser.error("--aux_weight/--modality_dropout need two branches; not valid for wavlm_only")
        model_kwargs = {"standardize_wavlm": args.standardize_wavlm}
    elif args.aux_weight > 0 or args.modality_dropout > 0 or args.standardize_wavlm:
        if args.fusion_type == "cross_attention":
            parser.error("--aux_weight/--modality_dropout/--standardize_wavlm support concat and gated only")
        model_kwargs = {"standardize_wavlm": args.standardize_wavlm,
                        "aux_heads": args.aux_weight > 0,
                        "modality_dropout": args.modality_dropout}
    print(f"Branch balancing: aux_weight={args.aux_weight} | modality_dropout={args.modality_dropout} | "
          f"standardize_wavlm={args.standardize_wavlm}")

    if args.fusion_type == "concat":
        model = CachedEarlyFusionConcat(num_classes=2, **model_kwargs).to(device)
    elif args.fusion_type == "gated":
        model = CachedGatedFusion(num_classes=2, **model_kwargs).to(device)
    elif args.fusion_type == "cross_attention":
        model = CachedCrossAttentionFusion(num_classes=2).to(device)
    elif args.fusion_type == "wavlm_only":
        model = CachedWavLMOnly(num_classes=2, **model_kwargs).to(device)

    if args.standardize_wavlm:
        mean, std = compute_wavlm_stats(args.wavlm_train, train_set.entries)
        model.set_wavlm_stats(mean.to(device), std.to(device))

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)

    best_eer = float("inf")
    best_th = 0.0

    print(f"\nTraining {args.fusion_type} Fusion for {args.epochs} epochs...\n")

    for epoch in range(args.epochs):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device,
                                            aux_weight=args.aux_weight)
        val_loss, val_acc, scores, labels = eval_epoch(model, dev_loader, criterion, device)
        scheduler.step(val_loss)

        eer, th = evaluate_eer(scores, labels)
        eer_pct = eer * 100.0

        print(f"Epoch {epoch+1:2d}/{args.epochs:2d} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | Val EER: {eer_pct:.2f}% (Th: {th:.4f})")

        if eer_pct < best_eer:
            best_eer = eer_pct
            best_th = th
            ckpt_prefix = "" if args.fusion_type == "wavlm_only" else "fusion_"
            ckpt_path = os.path.join(args.save_dir, f"{ckpt_prefix}{run_name}_best.pt")
            torch.save({
                "epoch": epoch + 1,
                "fusion_type": args.fusion_type,
                "pad_mode": args.pad_mode,
                "model_kwargs": model_kwargs,
                "model_state_dict": model.state_dict(),
                "best_eer": best_eer,
                "threshold": best_th,
                "learned_layer_weights": model.layer_weights.detach().cpu().numpy().tolist()
                if hasattr(model, "layer_weights") else None
            }, ckpt_path)
            print(f"  >>> New Best EER: {best_eer:.2f}% (Saved to {ckpt_path})")

    print(f"\n============================================================")
    print(f" {args.fusion_type.upper()} FUSION FINISHED! Best Dev EER: {best_eer:.2f}%")
    print(f" Baseline LCNN EER : 5.45%")
    if best_eer < 5.45:
        print(f" DECISION GATE PASSED! Improvement: -{5.45 - best_eer:.2f}% EER")
    else:
        print(f" Decision Gate: Fusion ({best_eer:.2f}%) did not beat standalone LCNN (5.45%).")
    print(f"============================================================\n")

    # Update results json file
    results = {}
    if os.path.exists(args.out_json):
        try:
            with open(args.out_json, "r") as f:
                results = json.load(f)
        except Exception:
            pass

    results[run_name] = {
        "best_eer": round(best_eer, 2),
        "threshold": round(best_th, 4),
        "pad_mode": args.pad_mode,
        "random_crop": args.random_crop,
        "aux_weight": args.aux_weight,
        "modality_dropout": args.modality_dropout,
        "standardize_wavlm": args.standardize_wavlm,
        "baseline_lcnn_eer": 5.45,
        "improved_over_baseline": bool(best_eer < 5.45)
    }

    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
