"""
LCNN-CQT baseline trainer for ASVspoof 2019 PA.
Supports CUDA, MPS, and CPU. Saves best model checkpoint.
"""
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from data.dataset import CachedCQTDataset
from models.classifiers import LCNN
from eval import evaluate_eer
import argparse
from tqdm import tqdm


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_num_workers(device):
    """Use multiprocessing on CUDA/CPU, single process on MPS (shared memory bug)."""
    if device.type == "mps":
        return 0
    return min(os.cpu_count() or 1, 8)


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(loader, desc="Training")
    for features, labels, _ in pbar:
        features, labels = features.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(features)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * features.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        pbar.set_postfix({"loss": f"{loss.item():.4f}", "acc": f"{correct/total:.4f}"})
        
    return running_loss / total, correct / total


def eval_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_scores = []
    all_labels = []
    
    with torch.no_grad():
        pbar = tqdm(loader, desc="Evaluating")
        for features, labels, _ in pbar:
            features, labels = features.to(device), labels.to(device)
            outputs = model(features)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * features.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Scores for EER (softmax probability of class 1 - bonafide)
            probs = torch.softmax(outputs, dim=1)
            all_scores.extend(probs[:, 1].cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    return running_loss / total, correct / total, all_scores, all_labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_dir", type=str, required=True)
    parser.add_argument("--train_proto", type=str, required=True)
    parser.add_argument("--dev_dir", type=str, required=True)
    parser.add_argument("--dev_proto", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--save_dir", type=str, default="outputs/checkpoints")
    parser.add_argument("--pad_mode", type=str, default="constant", choices=["constant", "wrap"],
                        help="CQT padding for short utterances (constant = legacy 0 dB padding)")
    parser.add_argument("--random_crop", action="store_true",
                        help="Random 250-frame crop of long training utterances")
    parser.add_argument("--ckpt_name", type=str, default="lcnn_best.pt")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    device = get_device()
    nw = get_num_workers(device)
    print(f"Using device: {device} | num_workers: {nw}")

    print(f"pad_mode: {args.pad_mode} | random_crop: {args.random_crop}")

    train_set = CachedCQTDataset(args.train_dir, args.train_proto,
                                 pad_mode=args.pad_mode, random_crop=args.random_crop)
    dev_set = CachedCQTDataset(args.dev_dir, args.dev_proto, pad_mode=args.pad_mode)
    
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=nw, pin_memory=(device.type == "cuda"))
    dev_loader = DataLoader(dev_set, batch_size=args.batch_size, shuffle=False,
                            num_workers=nw, pin_memory=(device.type == "cuda"))
    
    model = LCNN(num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    
    best_eer = float("inf")
    
    for epoch in range(args.epochs):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch+1}/{args.epochs}")
        print(f"{'='*60}")
        
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, scores, labels = eval_epoch(model, dev_loader, criterion, device)
        
        eer, th = evaluate_eer(scores, labels)
        
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc:.4f}")
        print(f"Val   EER:  {eer*100:.2f}% (Threshold: {th:.4f})")
        
        # Save best model
        if eer < best_eer:
            best_eer = eer
            ckpt_path = os.path.join(args.save_dir, args.ckpt_name)
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "eer": eer,
                "threshold": th,
                "pad_mode": args.pad_mode,
            }, ckpt_path)
            print(f"*** New best EER: {eer*100:.2f}% — saved to {ckpt_path}")
    
    print(f"\n{'='*60}")
    print(f"Training complete. Best EER: {best_eer*100:.2f}%")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
