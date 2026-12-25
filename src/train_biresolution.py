"""
Bi-resolution LCNN on CQT with optional within-sample similarity loss (WSSL).
Trains on ASVspoof 2019 PA, selects the best epoch on 2019 dev, then evaluates that
checkpoint zero-shot on ASVspoof 2017 V2 eval.

  --wss_mode none      cross-entropy only (bi-resolution architecture alone)
  --wss_mode minimize  thesis WSSL: alpha * cos(e1, e2)        (expected to remove replay cues)
  --wss_mode maximize  reversed WSSL: alpha * (1 - cos(e1, e2)) (keeps utterance-constant cues)

Per epoch it also logs the mean dev cosine similarity between e1 and e2 and the mean
attention weight given to branch 1, to check what the loss does and whether one branch dominates.
"""
import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import CachedCQTDataset
from eval_cross_dataset import CQTOnlyDataset
from models.biresolution import BiResolutionLCNN, wss_loss
from eval import evaluate_eer


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_epoch(model, loader, criterion, optimizer, device, wss_mode, wss_weight):
    model.train()
    running_loss, running_wss, correct, total = 0.0, 0.0, 0, 0
    pbar = tqdm(loader, desc="Training", leave=False)
    for cqt_x, labels, _ in pbar:
        cqt_x, labels = cqt_x.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs, e1, e2, _ = model(cqt_x, return_embeddings=True)
        wss = wss_loss(e1, e2, wss_mode)
        loss = criterion(outputs, labels) + wss_weight * wss
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)
        running_wss += wss.item() * labels.size(0)
        correct += outputs.argmax(1).eq(labels).sum().item()
        total += labels.size(0)
        pbar.set_postfix({"loss": f"{loss.item():.4f}", "wss": f"{wss.item():.4f}"})
    return running_loss / total, running_wss / total, correct / total


def score(model, loader, device):
    """Bonafide scores, labels, mean cos(e1, e2) and mean attention weight on branch 1."""
    model.eval()
    scores, labels, cos_sum, alpha_sum, n = [], [], 0.0, 0.0, 0
    with torch.no_grad():
        for batch in tqdm(loader, desc="Scoring", leave=False):
            cqt_x, y = batch[0].to(device), batch[1]
            outputs, e1, e2, alpha = model(cqt_x, return_embeddings=True)
            scores.extend(torch.softmax(outputs, dim=1)[:, 1].cpu().numpy())
            labels.extend(np.asarray(y))
            cos_sum += nn.functional.cosine_similarity(e1, e2, dim=1).sum().item()
            alpha_sum += alpha[:, 0].sum().item()
            n += cqt_x.size(0)
    return np.array(scores), np.array(labels), cos_sum / n, alpha_sum / n


def main():
    parser = argparse.ArgumentParser(description="Bi-resolution LCNN with WSSL")
    parser.add_argument("--train_dir", default="outputs/cqt_cache/train")
    parser.add_argument("--train_proto", required=True)
    parser.add_argument("--dev_dir", default="outputs/cqt_cache/dev")
    parser.add_argument("--dev_proto", required=True)
    parser.add_argument("--cqt_2017", default="outputs/cqt_cache/2017_eval")
    parser.add_argument("--protocol_2017", required=True)
    parser.add_argument("--wss_mode", default="none", choices=["none", "minimize", "maximize"])
    parser.add_argument("--wss_weight", type=float, default=0.3, help="Thesis best: 0.3")
    parser.add_argument("--skip", type=int, default=1, help="Frames skipped between selected frames in branch 2")
    parser.add_argument("--pad_mode", default="wrap", choices=["constant", "wrap"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="")
    parser.add_argument("--save_dir", default="outputs/checkpoints")
    parser.add_argument("--out_json", default="outputs/biresolution_results.json")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    device = get_device()
    nw = 0 if device.type == "mps" else min(os.cpu_count() or 1, 8)
    run_name = f"biresolution_{args.wss_mode}{args.tag}"
    print(f"Device: {device} | Run: {run_name} | wss_mode: {args.wss_mode} | wss_weight: {args.wss_weight} | "
          f"skip: {args.skip} | pad_mode: {args.pad_mode} | seed: {args.seed}")

    def loader(ds, shuffle=False):
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle, num_workers=nw,
                          pin_memory=(device.type == "cuda"))

    train_loader = loader(CachedCQTDataset(args.train_dir, args.train_proto, pad_mode=args.pad_mode,
                                           random_crop=True), shuffle=True)
    dev_loader = loader(CachedCQTDataset(args.dev_dir, args.dev_proto, pad_mode=args.pad_mode))

    model = BiResolutionLCNN(skip=args.skip).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    ckpt_path = os.path.join(args.save_dir, f"{run_name}_best.pt")

    best = {"eer": float("inf")}
    for epoch in range(args.epochs):
        tr_loss, tr_wss, tr_acc = train_epoch(model, train_loader, criterion, optimizer, device,
                                              args.wss_mode, args.wss_weight)
        scores, labels, cos_dev, alpha1_dev = score(model, dev_loader, device)
        eer, th = evaluate_eer(scores, labels)
        eer_pct = eer * 100.0
        print(f"Epoch {epoch+1:2d}/{args.epochs:2d} | Train Loss: {tr_loss:.4f} WSS: {tr_wss:.4f} "
              f"Acc: {tr_acc:.4f} | Val EER: {eer_pct:.2f}% | cos(e1,e2): {cos_dev:.3f} | "
              f"attn branch1: {alpha1_dev:.3f}")
        if eer_pct < best["eer"]:
            best = {"eer": eer_pct, "epoch": epoch + 1, "threshold": th,
                    "cos_dev": cos_dev, "attn_branch1_dev": alpha1_dev}
            torch.save({"epoch": epoch + 1, "model_state_dict": model.state_dict(),
                        "eer": eer, "threshold": th, "args": vars(args)}, ckpt_path)
            print(f"  >>> New Best EER: {eer_pct:.2f}% (Saved to {ckpt_path})")

    # Zero-shot 2017 evaluation of the dev-selected checkpoint
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model_state_dict"])
    scores, labels, cos_17, alpha1_17 = score(model, loader(
        CQTOnlyDataset(args.cqt_2017, args.protocol_2017, pad_mode=args.pad_mode)), device)
    eer_17 = evaluate_eer(scores, labels)[0] * 100.0

    print("\n" + "=" * 70)
    print(f" {run_name}: best epoch {best['epoch']} | 2019 dev EER {best['eer']:.2f}% | "
          f"2017 eval EER {eer_17:.2f}%")
    print(f" cos(e1,e2): dev {best['cos_dev']:.3f}, 2017 {cos_17:.3f} | "
          f"attn branch1: dev {best['attn_branch1_dev']:.3f}, 2017 {alpha1_17:.3f}")
    print(" Reference, single-branch LCNN (repeat-padding): 2019 dev 6.61% | 2017 eval 49.08%")
    print("=" * 70)

    results = {}
    if os.path.exists(args.out_json):
        with open(args.out_json) as f:
            results = json.load(f)
    results[run_name] = {
        "wss_mode": args.wss_mode, "wss_weight": args.wss_weight, "skip": args.skip,
        "pad_mode": args.pad_mode, "seed": args.seed, "best_epoch": best["epoch"],
        "eer_2019_dev": round(best["eer"], 2), "eer_2017_eval": round(eer_17, 2),
        "cos_e1_e2": {"2019_dev": round(best["cos_dev"], 4), "2017_eval": round(cos_17, 4)},
        "attn_branch1": {"2019_dev": round(best["attn_branch1_dev"], 4), "2017_eval": round(alpha1_17, 4)},
    }
    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {args.out_json}")


if __name__ == "__main__":
    main()
