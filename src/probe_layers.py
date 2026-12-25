"""
Layer-wise linear probing for WavLM on ASVspoof 2019 PA.
Trains an independent linear classifier on each of the 13 WavLM layers.
Outputs EER per layer and saves results to a JSON file.
"""
import os
import json
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from data.dataset import parse_protocol
from eval import evaluate_eer


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class PooledWavLMDataset(Dataset):
    def __init__(self, cache_dir, protocol_path, layer_idx=None):
        self.cache_dir = cache_dir
        self.entries = parse_protocol(protocol_path)
        self.layer_idx = layer_idx

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        entry = self.entries[idx]
        path = os.path.join(self.cache_dir, f"{entry.file_id}.npy")
        try:
            feats = np.load(path)  # (13, 1536)
        except Exception:
            feats = np.zeros((13, 1536), dtype=np.float32)

        if self.layer_idx is not None:
            feats = feats[self.layer_idx]  # (1536,)

        return torch.from_numpy(feats).float(), torch.tensor(entry.label, dtype=torch.long)


class LinearProbe(nn.Module):
    def __init__(self, in_dim=1536):
        super().__init__()
        self.linear = nn.Linear(in_dim, 2)

    def forward(self, x):
        return self.linear(x)


def train_and_eval_probe(layer_idx, train_dir, train_proto, dev_dir, dev_proto, device,
                         num_epochs=5, batch_size=256, lr=1e-3):
    train_set = PooledWavLMDataset(train_dir, train_proto, layer_idx)
    dev_set = PooledWavLMDataset(dev_dir, dev_proto, layer_idx)

    nw = 0 if device.type == "mps" else min(os.cpu_count() or 1, 4)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=nw)
    dev_loader = DataLoader(dev_set, batch_size=batch_size, shuffle=False, num_workers=nw)

    model = LinearProbe().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(num_epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

    # Eval
    model.eval()
    scores, labels = [], []
    with torch.no_grad():
        for x, y in dev_loader:
            x = x.to(device)
            out = model(x)
            probs = torch.softmax(out, dim=1)
            scores.extend(probs[:, 1].cpu().numpy())
            labels.extend(y.numpy())

    eer, threshold = evaluate_eer(scores, labels)
    return eer, threshold


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_dir", required=True)
    parser.add_argument("--train_proto", required=True)
    parser.add_argument("--dev_dir", required=True)
    parser.add_argument("--dev_proto", required=True)
    parser.add_argument("--out_file", default="outputs/layer_probe_results.json")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out_file), exist_ok=True)
    device = get_device()
    print(f"Using device: {device}")
    print("Starting Layer-wise Probing (layer 0 to 12)...\n")

    results = {}
    for layer_idx in range(13):
        eer, threshold = train_and_eval_probe(
            layer_idx, args.train_dir, args.train_proto,
            args.dev_dir, args.dev_proto, device
        )
        print(f"  Layer {layer_idx:2d}  |  Dev EER: {eer*100:.2f}%  |  Threshold: {threshold:.4f}")
        results[f"layer_{layer_idx}"] = {"eer": round(eer * 100, 2), "threshold": round(threshold, 4)}

    best_layer = min(results, key=lambda k: results[k]["eer"])
    print(f"\nBest layer: {best_layer} with EER: {results[best_layer]['eer']:.2f}%")

    # Save results
    with open(args.out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {args.out_file}")


if __name__ == "__main__":
    main()
