"""
ECAPA-TDNN on frame-level features from early WavLM layers (frozen WavLM, run on the fly).
Trains on ASVspoof 2019 PA, selects the best epoch on 2019 dev, then evaluates that
checkpoint zero-shot on ASVspoof 2017 V2 eval.

Waveforms are cut or repeat-padded to --max_len samples (default 4 s); training crops
long utterances at a random offset.

--timing_batches N trains N batches only, reports the measured time per batch and the
projected epoch time, and exits without saving anything.
"""
import os
import json
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from data.dataset import parse_protocol
from eval_cross_dataset import parse_2017_protocol
from utils.audio import load_wav
from models.ecapa import WavLMEarlyLayers, WavLMECAPA
from eval import evaluate_eer


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_layers(spec):
    """'0-4' -> [0, 1, 2, 3, 4]; '0,2,4' -> [0, 2, 4]."""
    if "-" in spec:
        lo, hi = map(int, spec.split("-"))
        return list(range(lo, hi + 1))
    return [int(s) for s in spec.split(",")]


class WaveformDataset(Dataset):
    """Fixed-length waveforms: repeat-padded if short, cropped if long (random offset when training)."""
    def __init__(self, audio_dir, items, ext, max_len=64000, random_crop=False):
        self.audio_dir, self.items, self.ext = audio_dir, items, ext
        self.max_len, self.random_crop = max_len, random_crop

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        file_id, label = self.items[idx]
        try:
            y = load_wav(os.path.join(self.audio_dir, f"{file_id}.{self.ext}"))
        except Exception:
            y = np.zeros(self.max_len, dtype=np.float32)
        if len(y) == 0:
            y = np.zeros(self.max_len, dtype=np.float32)
        if len(y) < self.max_len:
            y = np.tile(y, int(np.ceil(self.max_len / len(y))))[:self.max_len]
        elif len(y) > self.max_len:
            start = np.random.randint(0, len(y) - self.max_len + 1) if self.random_crop else 0
            y = y[start:start + self.max_len]
        return torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32)), label


def extract(extractor, wav, device):
    """Frozen WavLM features; fp16 autocast on CUDA for speed."""
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
        return extractor(wav)


def score(extractor, model, loader, device, desc):
    model.eval()
    scores, labels = [], []
    with torch.no_grad():
        for wav, y in tqdm(loader, desc=desc, leave=False):
            out = model(extract(extractor, wav.to(device, non_blocking=True), device))
            scores.extend(torch.softmax(out, dim=1)[:, 1].cpu().numpy())
            labels.extend(np.asarray(y))
    return np.array(scores), np.array(labels)


def main():
    parser = argparse.ArgumentParser(description="ECAPA-TDNN on early WavLM layers")
    parser.add_argument("--train_audio", required=True, help="2019 PA train flac directory")
    parser.add_argument("--train_proto", required=True)
    parser.add_argument("--dev_audio", required=True, help="2019 PA dev flac directory")
    parser.add_argument("--dev_proto", required=True)
    parser.add_argument("--audio_2017", required=True, help="2017 V2 eval wav directory")
    parser.add_argument("--protocol_2017", required=True)
    parser.add_argument("--layers", default="0-4", help="WavLM layers, e.g. '0-4' or '0,2,4'")
    parser.add_argument("--channels", type=int, default=512, help="ECAPA-TDNN channels (512 compact, 1024 full)")
    parser.add_argument("--backend", default="ours", choices=["ours", "speechbrain"],
                        help="ECAPA-TDNN implementation: ours (models/ecapa.py) or SpeechBrain's reference")
    parser.add_argument("--max_len", type=int, default=64000, help="Samples per utterance (64000 = 4 s)")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--timing_batches", type=int, default=0, help="Measure speed on N batches and exit")
    parser.add_argument("--tag", default="")
    parser.add_argument("--save_dir", default="outputs/checkpoints")
    parser.add_argument("--out_json", default="outputs/ecapa_results.json")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device()
    nw = 0 if device.type == "mps" else args.num_workers
    layers = parse_layers(args.layers)
    backend_tag = "_sb" if args.backend == "speechbrain" else ""
    run_name = f"ecapa{backend_tag}_wavlm_L{layers[0]}-{layers[-1]}_c{args.channels}{args.tag}"
    print(f"Device: {device} | Run: {run_name} | backend: {args.backend} | layers: {layers} | channels: {args.channels} | "
          f"max_len: {args.max_len} | batch: {args.batch_size} | lr: {args.lr} | seed: {args.seed}")

    def loader(audio_dir, items, ext, train=False):
        return DataLoader(WaveformDataset(audio_dir, items, ext, args.max_len, random_crop=train),
                          batch_size=args.batch_size, shuffle=train, num_workers=nw,
                          pin_memory=(device.type == "cuda"), drop_last=train,
                          persistent_workers=(nw > 0))

    train_items = [(e.file_id, e.label) for e in parse_protocol(args.train_proto)]
    dev_items = [(e.file_id, e.label) for e in parse_protocol(args.dev_proto)]
    train_loader = loader(args.train_audio, train_items, "flac", train=True)

    extractor = WavLMEarlyLayers(layers).to(device)
    model = WavLMECAPA(num_layers=len(layers), channels=args.channels, backend=args.backend).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {n_params / 1e6:.2f}M "
          f"(WavLM frozen, transformer blocks kept: {len(extractor.wavlm.encoder.layers)})")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * len(train_loader))

    # ── Timing mode: measure throughput and exit ─────────────
    if args.timing_batches > 0:
        model.train()
        times, warmup = [], 3
        t_prev = time.time()
        for i, (wav, y) in enumerate(train_loader):
            if i >= args.timing_batches + warmup:
                break
            wav, y = wav.to(device, non_blocking=True), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(extract(extractor, wav, device)), y)
            loss.backward()
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_now = time.time()
            if i >= warmup:
                times.append(t_now - t_prev)
            t_prev = t_now
        per_batch = float(np.mean(times))
        train_min = per_batch * len(train_loader) / 60
        # Scoring is forward-only: roughly a third of a training step per batch
        dev_min = per_batch / 3 * np.ceil(len(dev_items) / args.batch_size) / 60
        print("\n" + "=" * 66)
        print(f" Timing over {len(times)} batches (batch size {args.batch_size}): {per_batch:.3f} s/batch")
        print(f" Projected: train {train_min:.1f} min + 2019 dev scoring ~{dev_min:.1f} min per epoch")
        print(f" Projected total for {args.epochs} epochs: ~{(train_min + dev_min) * args.epochs / 60:.1f} h")
        if device.type == "cuda":
            print(f" Peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
        print("=" * 66)
        return

    os.makedirs(args.save_dir, exist_ok=True)
    dev_loader = loader(args.dev_audio, dev_items, "flac")
    ckpt_path = os.path.join(args.save_dir, f"{run_name}_best.pt")

    best = {"eer": float("inf")}
    for epoch in range(args.epochs):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}", leave=False)
        for wav, y in pbar:
            wav, y = wav.to(device, non_blocking=True), y.to(device)
            optimizer.zero_grad()
            out = model(extract(extractor, wav, device))
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            scheduler.step()
            running_loss += loss.item() * y.size(0)
            correct += out.argmax(1).eq(y).sum().item()
            total += y.size(0)
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        scores, labels = score(extractor, model, dev_loader, device, "2019 dev")
        eer, th = evaluate_eer(scores, labels)
        eer_pct = eer * 100.0
        weights = torch.softmax(model.layer_weights.detach(), dim=0).cpu().numpy()
        weights_str = " ".join(f"L{l}:{w:.2f}" for l, w in zip(layers, weights))
        print(f"Epoch {epoch+1:2d}/{args.epochs:2d} | Train Loss: {running_loss/total:.4f} "
              f"Acc: {correct/total:.4f} | Val EER: {eer_pct:.2f}% | layer weights: {weights_str}")
        if eer_pct < best["eer"]:
            best = {"eer": eer_pct, "epoch": epoch + 1, "threshold": th,
                    "layer_weights": {f"layer_{l}": round(float(w), 4) for l, w in zip(layers, weights)}}
            torch.save({"epoch": epoch + 1, "model_state_dict": model.state_dict(), "eer": eer,
                        "threshold": th, "args": vars(args)}, ckpt_path)
            print(f"  >>> New Best EER: {eer_pct:.2f}% (Saved to {ckpt_path})")

    # Zero-shot 2017 evaluation of the dev-selected checkpoint
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model_state_dict"])
    items_2017 = parse_2017_protocol(args.protocol_2017)
    scores, labels = score(extractor, model, loader(args.audio_2017, items_2017, "wav"), device, "2017 eval")
    eer_17 = evaluate_eer(scores, labels)[0] * 100.0

    print("\n" + "=" * 70)
    print(f" {run_name}: best epoch {best['epoch']} | 2019 dev EER {best['eer']:.2f}% | "
          f"2017 eval EER {eer_17:.2f}%")
    print(f" Layer weights (best epoch): {best['layer_weights']}")
    print(" Reference, WavLM-only (pooled, all 13 layers): 2019 dev 9.33% | 2017 eval 32.88%")
    print("=" * 70)

    results = {}
    if os.path.exists(args.out_json):
        with open(args.out_json) as f:
            results = json.load(f)
    results[run_name] = {
        "backend": args.backend, "layers": layers, "channels": args.channels, "max_len": args.max_len, "seed": args.seed,
        "best_epoch": best["epoch"], "eer_2019_dev": round(best["eer"], 2),
        "eer_2017_eval": round(eer_17, 2), "layer_weights": best["layer_weights"],
    }
    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {args.out_json}")


if __name__ == "__main__":
    main()
