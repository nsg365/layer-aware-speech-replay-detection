"""
Cross-domain layer-wise linear probing for WavLM: train on ASVspoof 2019 PA, test on 2017 V2 Eval.
Uses the cached (13, 1536) mean+std pooled vectors, so it needs no audio and runs in minutes.

For each layer (and a few layer subsets) a linear probe is trained on z-scored 2019 train features
and scored on 2019 dev (in-domain, if --dev_dir is given) and on 2017 eval twice:
  - source_norm: 2017 features standardized with 2019 train statistics (strict zero-shot)
  - target_norm: 2017 features standardized with their own statistics (unsupervised test-time
                 adaptation; uses no labels, but must be reported as adaptation, not zero-shot)
"""
import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from data.dataset import parse_protocol
from eval_cross_dataset import parse_2017_protocol
from eval import evaluate_eer


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_cache(cache_dir, items, desc):
    """Stack cached (13, 1536) vectors into a float16 (N, 13, 1536) array; skips missing files."""
    feats, labels, missing = [], [], 0
    for file_id, label in tqdm(items, desc=desc):
        path = os.path.join(cache_dir, f"{file_id}.npy")
        if not os.path.exists(path):
            missing += 1
            continue
        feats.append(np.load(path).astype(np.float16))
        labels.append(label)
    if missing:
        print(f"  WARNING: {missing} files missing from {cache_dir}")
    return np.stack(feats), np.array(labels, dtype=np.int64)


def parse_subset(spec):
    """'0-4' -> [0, 1, 2, 3, 4]; '3' -> [3]."""
    if "-" in spec:
        lo, hi = map(int, spec.split("-"))
        return list(range(lo, hi + 1))
    return [int(spec)]


def standardize(x, mean, std):
    return (x - mean) / std


def layer_view(feats, layers, stats):
    """Mean of per-layer z-scored vectors over the given layers -> (N, 1536) float32."""
    out = np.zeros((feats.shape[0], feats.shape[2]), dtype=np.float32)
    for l in layers:
        mean, std = stats[l]
        out += standardize(feats[:, l].astype(np.float32), mean, std)
    return out / len(layers)


def layer_stats(feats):
    stats = []
    for l in range(feats.shape[1]):
        x = feats[:, l].astype(np.float32)
        stats.append((x.mean(0), x.std(0) + 1e-5))
    return stats


def train_probe(x, y, device, epochs, batch_size, lr):
    x = torch.from_numpy(x).to(device)
    y = torch.from_numpy(y).to(device)
    model = nn.Linear(x.shape[1], 2).to(device)
    # Class-balanced loss: 2019 PA train is ~1:9 bonafide:spoof
    counts = torch.bincount(y, minlength=2).float()
    criterion = nn.CrossEntropyLoss(weight=counts.sum() / (2 * counts))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(epochs):
        perm = torch.randperm(len(y), device=device)
        for i in range(0, len(y), batch_size):
            idx = perm[i:i + batch_size]
            optimizer.zero_grad()
            criterion(model(x[idx]), y[idx]).backward()
            optimizer.step()
    return model


def score(model, x, y, device):
    with torch.no_grad():
        logits = model(torch.from_numpy(x).to(device))
        scores = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
    eer, _ = evaluate_eer(scores, y)
    return round(eer * 100.0, 2)


def main():
    parser = argparse.ArgumentParser(description="Cross-domain WavLM layer probing (2019 PA -> 2017 V2)")
    parser.add_argument("--train_dir", default="outputs/wavlm_cache/train")
    parser.add_argument("--train_proto", required=True)
    parser.add_argument("--dev_dir", default=None, help="2019 dev WavLM cache (optional, in-domain EER)")
    parser.add_argument("--dev_proto", default=None)
    parser.add_argument("--target_dir", default="outputs/wavlm_cache/2017_eval")
    parser.add_argument("--target_proto", required=True)
    parser.add_argument("--subsets", default="0-4,5-12,0-12",
                        help="Comma-separated layer ranges probed in addition to single layers")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out_file", default="outputs/layer_probe_cross_results.json")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(os.path.dirname(args.out_file), exist_ok=True)
    device = get_device()
    print(f"Using device: {device}")

    train_items = [(e.file_id, e.label) for e in parse_protocol(args.train_proto)]
    target_items = parse_2017_protocol(args.target_proto)
    x_src, y_src = load_cache(args.train_dir, train_items, "Loading 2019 train")
    x_tgt, y_tgt = load_cache(args.target_dir, target_items, "Loading 2017 eval")
    print(f"2019 train: {x_src.shape} | 2017 eval: {x_tgt.shape}")
    x_dev = None
    if args.dev_dir and args.dev_proto:
        dev_items = [(e.file_id, e.label) for e in parse_protocol(args.dev_proto)]
        x_dev, y_dev = load_cache(args.dev_dir, dev_items, "Loading 2019 dev")
        print(f"2019 dev: {x_dev.shape}")

    src_stats = layer_stats(x_src)
    tgt_stats = layer_stats(x_tgt)

    probes = [(f"layer_{l}", [l]) for l in range(x_src.shape[1])]
    probes += [(f"layers_{s}", parse_subset(s)) for s in args.subsets.split(",") if s]

    print(f"\n{'Probe':<14} {'2019 train fit':>15} {'2019 dev':>9} {'2017 src-norm':>14} {'2017 tgt-norm':>14}")
    print("-" * 70)
    results = {}
    for name, layers in probes:
        model = train_probe(layer_view(x_src, layers, src_stats), y_src,
                            device, args.epochs, args.batch_size, args.lr)
        r = {
            "layers": layers,
            "eer_2019_train": score(model, layer_view(x_src, layers, src_stats), y_src, device),
            "eer_2019_dev": (score(model, layer_view(x_dev, layers, src_stats), y_dev, device)
                             if x_dev is not None else None),
            "eer_2017_source_norm": score(model, layer_view(x_tgt, layers, src_stats), y_tgt, device),
            "eer_2017_target_norm": score(model, layer_view(x_tgt, layers, tgt_stats), y_tgt, device),
        }
        results[name] = r
        dev = f"{r['eer_2019_dev']:>8.2f}%" if r["eer_2019_dev"] is not None else f"{'-':>9}"
        print(f"{name:<14} {r['eer_2019_train']:>14.2f}% {dev} {r['eer_2017_source_norm']:>13.2f}% "
              f"{r['eer_2017_target_norm']:>13.2f}%")

    for key in ["eer_2017_source_norm", "eer_2017_target_norm"]:
        best = min(results, key=lambda k: results[k][key])
        print(f"Best by {key}: {best} ({results[best][key]:.2f}%)")

    with open(args.out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {args.out_file}")


if __name__ == "__main__":
    main()
