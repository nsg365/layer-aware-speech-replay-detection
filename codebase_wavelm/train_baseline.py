"""
Other detector architectures on exactly the same training, selection and test data as train_ecapa.py
(build_splits), to check whether the effect of the training corpus depends on the model:

  --model lcnn    LCNN-9 (Max-Feature-Map) on the log-power CQT (432 bins, 48 per octave, hop 256),
                  computed per clip in the data loader workers
  --model aasist  AASIST on the raw waveform (official implementation and configuration)

Training, selection and testing follow train_ecapa.py: --trim_db silence trimming, 4 s random crops
for training and the first 4 s (repeat-padded) for testing, the epoch selected on held-out data of the
training corpus. Every score is the bonafide log-odds (no saturation ties) and every test set's
per-clip scores are written to --scores_dir as <run>__<test>.txt, the format of eval_ecapa.py, so
phase0_2017_breakdown.py and the bootstrap scripts read them unchanged. --pa2021_dir adds the two
ASVspoof 2021 PA hidden subsets as test sets.

--timing_batches N trains N batches, reports the projected time per epoch and exits.
"""
import os
import json
import time
import argparse
import warnings
import numpy as np
import librosa
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from train_ecapa import get_device, WaveformDataset, add_data_args, build_splits, remasc_filter_tag
from models.classifiers import LCNN
from models.aasist import Model as AASIST, AASIST_CONFIG
from eval import evaluate_eer

# Per-model defaults: LCNN as in the ASVspoof LCNN baselines, AASIST as in its official configuration
DEFAULTS = {"lcnn": {"lr": 3e-4, "weight_decay": 1e-4, "batch_size": 64},
            "aasist": {"lr": 1e-4, "weight_decay": 1e-4, "batch_size": 24}}


class CQTDataset(WaveformDataset):
    """WaveformDataset followed by the log-power CQT of features/cqt.py: (1, 432, frames)."""
    def __getitem__(self, idx):
        y, label, env = super().__getitem__(idx)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            c = np.abs(librosa.cqt(y.numpy(), sr=16000, fmin=15.625, n_bins=432, bins_per_octave=48,
                                   hop_length=256, window="hann"))
        log_c = librosa.amplitude_to_db(c, ref=np.max).astype(np.float32)
        return torch.from_numpy(log_c).unsqueeze(0), label, env


def build_model(name):
    return LCNN() if name == "lcnn" else AASIST(AASIST_CONFIG)


def forward(model, x):
    out = model(x)
    return out[1] if isinstance(out, tuple) else out  # AASIST returns (embedding, logits)


def score(model, loader, device, desc):
    """Bonafide log-odds and labels."""
    model.eval()
    scores, labels = [], []
    with torch.no_grad():
        for x, y, _ in tqdm(loader, desc=desc, leave=False):
            out = forward(model, x.to(device, non_blocking=True))
            scores.extend((out[:, 1] - out[:, 0]).float().cpu().numpy())
            labels.extend(np.asarray(y))
    return np.array(scores), np.array(labels)


def main():
    parser = argparse.ArgumentParser(description="LCNN / AASIST on the train_ecapa.py data")
    add_data_args(parser)
    parser.add_argument("--model", required=True, choices=["lcnn", "aasist"])
    parser.add_argument("--pa2021_dir", default=None, help="ASVspoof 2021 PA root: adds the two hidden subsets")
    parser.add_argument("--select_last", action="store_true")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--min_samples", type=int, default=0,
                        help="Train for at least this many training examples (more epochs on small corpora; "
                             "models trained from scratch need far more updates than 10 epochs of 3,014 clips)")
    parser.add_argument("--evals", type=int, default=10,
                        help="Score the selection set about this many times (every epochs/evals epochs and the last)")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--timing_batches", type=int, default=0)
    parser.add_argument("--tag", default="")
    parser.add_argument("--save_dir", default="outputs/checkpoints")
    parser.add_argument("--scores_dir", default="outputs/cm_scores_logit")
    parser.add_argument("--out_json", default="outputs/baselines.json")
    args = parser.parse_args()
    for key, val in DEFAULTS[args.model].items():
        if getattr(args, key) is None:
            setattr(args, key, val)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device()
    nw = 0 if device.type == "mps" else args.num_workers
    remasc_filter, abl_tag = remasc_filter_tag(args, parser.error)
    data_tag = {"2019pa": "", "2017v2": "train2017_", "remasc": "trainremasc_"}[args.train_on]
    trim_tag = f"_trim{args.trim_db:g}" if args.trim_db > 0 else ""
    budget_tag = f"_min{args.min_samples // 1000}k" if args.min_samples else ""
    run_name = f"{data_tag}{args.model}{trim_tag}{budget_tag}{abl_tag}{args.tag}"
    print(f"Device: {device} | Run: {run_name} | model: {args.model} | train_on: {args.train_on} | "
          f"trim_db: {args.trim_db:g} | epochs: {args.epochs} | batch: {args.batch_size} | lr: {args.lr} | "
          f"weight decay: {args.weight_decay} | seed: {args.seed}")

    s = build_splits(args, parser.error, remasc_filter)
    train_items = s["train_items"]
    final_tests = list(s["final_tests"])
    if args.pa2021_dir:
        from eval_ecapa import pa2021_audio_dir, pa2021_items
        audio_2021 = pa2021_audio_dir(args.pa2021_dir)
        for spec in ("hidden:trim", "hidden:notrim"):
            final_tests.append((f"2021pa_{spec.replace(':', '_')}", f"2021 PA {spec}", audio_2021,
                                pa2021_items(args.pa2021_dir, spec), "flac"))
    print(f"Training clips: {len(train_items)} | selection set: {s['sel_name']} ({len(s['sel_items'])} clips) | "
          f"tests: {', '.join(t[1] for t in final_tests)}")

    dataset_cls = CQTDataset if args.model == "lcnn" else WaveformDataset

    def loader(audio_dir, items, ext, train=False):
        return DataLoader(dataset_cls(audio_dir, items, ext, args.max_len, random_crop=train, trim_db=args.trim_db),
                          batch_size=args.batch_size, shuffle=train, num_workers=nw,
                          pin_memory=(device.type == "cuda"), drop_last=train, persistent_workers=(nw > 0))

    train_loader = loader(s["train_audio"], train_items, s["train_ext"], train=True)
    model = build_model(args.model).to(device)
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.3f}M")
    per_epoch = len(train_loader) * args.batch_size
    if args.min_samples > per_epoch * args.epochs:
        args.epochs = int(np.ceil(args.min_samples / per_epoch))
    eval_every = max(1, round(args.epochs / args.evals))
    print(f"Epochs: {args.epochs} ({len(train_loader)} steps each, {args.epochs * len(train_loader)} in total) | "
          f"selection set scored every {eval_every} epoch(s) and after the last")
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * len(train_loader))

    if args.timing_batches > 0:
        model.train()
        times, warmup, t_prev = [], 3, time.time()
        for i, (x, y, _) in enumerate(train_loader):
            if i >= args.timing_batches + warmup:
                break
            optimizer.zero_grad()
            loss = criterion(forward(model, x.to(device)), y.to(device))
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
        sel_min = per_batch / 3 * np.ceil(len(s["sel_items"]) / args.batch_size) / 60
        test_clips = sum(len(t[3]) for t in final_tests)
        test_min = per_batch / 3 * np.ceil(test_clips / args.batch_size) / 60
        print("\n" + "=" * 66)
        print(f" {run_name}: {per_batch:.3f} s/batch (batch {args.batch_size}; includes data loading)")
        print(f" Projected: train {train_min:.1f} min + selection ~{sel_min:.1f} min per epoch; "
              f"final tests ({test_clips} clips) ~{test_min:.0f} min")
        print(f" Projected total: ~{((train_min + sel_min) * args.epochs + test_min) / 60:.1f} h")
        print("=" * 66)
        return

    os.makedirs(args.save_dir, exist_ok=True)
    dev_loader = loader(s["sel_audio"], s["sel_items"], s["sel_ext"])
    ckpt_path = os.path.join(args.save_dir, f"{run_name}_best.pt")
    best = {"eer": float("inf")}
    for epoch in range(args.epochs):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}", leave=False)
        for x, y, _ in pbar:
            x, y = x.to(device, non_blocking=True), y.to(device)
            optimizer.zero_grad()
            out = forward(model, x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            scheduler.step()
            running_loss += loss.item() * y.size(0)
            correct += out.argmax(1).eq(y).sum().item()
            total += y.size(0)
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
        last = epoch + 1 == args.epochs
        if (epoch + 1) % eval_every and not last:
            print(f"Epoch {epoch+1:2d}/{args.epochs:2d} | Train Loss: {running_loss/total:.4f} Acc: {correct/total:.4f}",
                  flush=True)
            continue
        if len({it[1] for it in s["sel_items"]}) == 2:
            eer, th = evaluate_eer(*score(model, dev_loader, device, s["sel_name"]))
        else:
            eer, th = float("nan"), float("nan")
        eer_pct = eer * 100.0
        print(f"Epoch {epoch+1:2d}/{args.epochs:2d} | Train Loss: {running_loss/total:.4f} Acc: {correct/total:.4f} "
              f"| Val EER: {eer_pct:.2f}%", flush=True)
        if last if args.select_last else (eer_pct < best["eer"]):
            best = {"eer": eer_pct, "epoch": epoch + 1}
            torch.save({"epoch": epoch + 1, "model_state_dict": model.state_dict(), "eer": eer, "threshold": th,
                        "args": vars(args)}, ckpt_path)
            print(f"  >>> {'Final epoch' if args.select_last else 'New Best EER'}: {eer_pct:.2f}% (Saved to {ckpt_path})")

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model_state_dict"])
    final_eers = {}
    os.makedirs(args.scores_dir, exist_ok=True)
    for key, name, audio, items, ext in final_tests:
        scores, labels = score(model, loader(audio, items, ext), device, name)
        final_eers[key] = evaluate_eer(scores, labels)[0] * 100.0
        with open(os.path.join(args.scores_dir, f"{run_name}__{key}.txt"), "w") as f:
            for (file_id, *_), lab, sc in zip(items, labels, scores):
                f.write(f"{file_id} {int(lab)} {sc:.6f}\n")
        print(f"  {name}: EER {final_eers[key]:.2f}%", flush=True)

    print("\n" + "=" * 70)
    print(f" {run_name}: best epoch {best['epoch']} | {s['sel_name']} EER {best['eer']:.2f}% | "
          + " | ".join(f"{name} EER {final_eers[key]:.2f}%" for key, name, *_ in final_tests))
    print("=" * 70)

    results = {}
    if os.path.exists(args.out_json):
        with open(args.out_json) as f:
            results = json.load(f)
    results[run_name] = {"model": args.model, "train_on": args.train_on, "trim_db": args.trim_db, "seed": args.seed,
                         "epochs": args.epochs, "min_samples": args.min_samples, "batch_size": args.batch_size, "lr": args.lr,
                         "weight_decay": args.weight_decay, "max_len": args.max_len, "n_train": len(train_items),
                         "remasc_per_class": args.remasc_per_class, "scores": "log-odds",
                         "best_epoch": best["epoch"], f"eer_{s['sel_key']}": round(best["eer"], 2)}
    results[run_name].update({f"eer_{key}": round(v, 2) for key, v in final_eers.items()})
    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {args.out_json}")


if __name__ == "__main__":
    main()
