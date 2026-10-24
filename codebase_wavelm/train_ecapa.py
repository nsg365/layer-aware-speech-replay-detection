"""
ECAPA-TDNN on frame-level features from early WavLM layers (frozen WavLM, run on the fly).
Trains on ASVspoof 2019 PA, selects the best epoch on 2019 dev, then evaluates that
checkpoint zero-shot on ASVspoof 2017 V2 eval.

Waveforms are cut or repeat-padded to --max_len samples (default 4 s); training crops
long utterances at a random offset. --trim_db N first removes leading and trailing audio more
than N dB below the clip's peak, in every split (2019 PA clips are ~40% silence with longer
trailing silence for spoofs; 2017 V2 clips have almost none).

--adv_env_weight W adds domain-adversarial training (gradient reversal, Ganin et al. 2016)
against the 27 simulated 2019 PA environments: an environment classifier on the embedding,
whose reversed gradient (ramped from 0 to W) pushes the embedding to drop room information.

--timing_batches N trains N batches only, reports the measured time per batch and the
projected epoch time, and exits without saving anything.
"""
import os
import json
import time
import argparse
import numpy as np
import librosa
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from data.dataset import parse_protocol
from eval_cross_dataset import parse_2017_protocol
from utils.audio import load_wav
from models.ecapa import WavLMEarlyLayers, WavLMECAPA, WavLMBiResECAPA
from models.adversarial import DomainAdversary, grl_coefficient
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


MIN_TRIMMED = 8000  # keep a clip untrimmed if trimming would leave under 0.5 s


class WaveformDataset(Dataset):
    """
    Fixed-length waveforms: optionally silence-trimmed at both ends, then repeat-padded if short
    or cropped if long (random offset when training).
    """
    def __init__(self, audio_dir, items, ext, max_len=64000, random_crop=False, trim_db=0):
        self.audio_dir, self.items, self.ext = audio_dir, items, ext
        self.max_len, self.random_crop, self.trim_db = max_len, random_crop, trim_db

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        file_id, label = self.items[idx][:2]
        env = self.items[idx][2] if len(self.items[idx]) > 2 else -1
        try:
            y = load_wav(os.path.join(self.audio_dir, f"{file_id}.{self.ext}"))
        except Exception:
            y = np.zeros(self.max_len, dtype=np.float32)
        if len(y) == 0:
            y = np.zeros(self.max_len, dtype=np.float32)
        if self.trim_db > 0:
            trimmed, _ = librosa.effects.trim(y, top_db=self.trim_db, frame_length=400, hop_length=160)
            if len(trimmed) >= MIN_TRIMMED:
                y = trimmed
        if len(y) < self.max_len:
            y = np.tile(y, int(np.ceil(self.max_len / len(y))))[:self.max_len]
        elif len(y) > self.max_len:
            start = np.random.randint(0, len(y) - self.max_len + 1) if self.random_crop else 0
            y = y[start:start + self.max_len]
        return torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32)), label, env


def extract(extractor, wav, device):
    """Frozen WavLM features; fp16 autocast on CUDA for speed."""
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
        return extractor(wav)


def score(extractor, model, loader, device, desc):
    """Bonafide scores and labels; for bi-resolution models also mean cos(e1, e2) and branch-1 attention."""
    model.eval()
    bires = isinstance(model, WavLMBiResECAPA)
    scores, labels, cos_sum, alpha_sum, n = [], [], 0.0, 0.0, 0
    with torch.no_grad():
        for wav, y, _ in tqdm(loader, desc=desc, leave=False):
            feats = extract(extractor, wav.to(device, non_blocking=True), device)
            if bires:
                out, e1, e2, alpha = model(feats, return_embeddings=True)
                cos_sum += nn.functional.cosine_similarity(e1, e2, dim=1).sum().item()
                alpha_sum += alpha[:, 0].sum().item()
            else:
                out = model(feats)
            scores.extend(torch.softmax(out, dim=1)[:, 1].cpu().numpy())
            labels.extend(np.asarray(y))
            n += wav.size(0)
    diag = {"cos_e1_e2": cos_sum / n, "attn_branch1": alpha_sum / n} if bires else {}
    return np.array(scores), np.array(labels), diag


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
    parser.add_argument("--arch", default="single", choices=["single", "bires"],
                        help="single ECAPA, or bi-resolution: two ECAPA branches at full and reduced frame rate")
    parser.add_argument("--skip", type=int, default=1,
                        help="bires only: frames skipped between selected frames in branch 2 (0 = capacity control)")
    parser.add_argument("--adv_env_weight", type=float, default=0,
                        help="Domain-adversarial weight against the 2019 PA environment label (0 = off, e.g. 0.3)")
    parser.add_argument("--trim_db", type=float, default=0,
                        help="Trim leading/trailing audio more than this many dB below the peak (0 = off, e.g. 40)")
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
    arch_tag = "" if args.arch == "single" else ("_bires" if args.skip == 1 else f"_bires_skip{args.skip}")
    trim_tag = f"_trim{args.trim_db:g}" if args.trim_db > 0 else ""
    adv_tag = f"_advenv{args.adv_env_weight:g}" if args.adv_env_weight > 0 else ""
    run_name = (f"ecapa{backend_tag}{arch_tag}_wavlm_L{layers[0]}-{layers[-1]}_c{args.channels}"
                f"{trim_tag}{adv_tag}{args.tag}")
    print(f"Device: {device} | Run: {run_name} | backend: {args.backend} | arch: {args.arch} | skip: {args.skip} | layers: {layers} | channels: {args.channels} | "
          f"trim_db: {args.trim_db:g} | adv_env_weight: {args.adv_env_weight:g} | max_len: {args.max_len} | batch: {args.batch_size} | lr: {args.lr} | seed: {args.seed}")

    def loader(audio_dir, items, ext, train=False):
        return DataLoader(WaveformDataset(audio_dir, items, ext, args.max_len, random_crop=train,
                                          trim_db=args.trim_db),
                          batch_size=args.batch_size, shuffle=train, num_workers=nw,
                          pin_memory=(device.type == "cuda"), drop_last=train,
                          persistent_workers=(nw > 0))

    train_entries = parse_protocol(args.train_proto)
    envs = sorted({e.env_id for e in train_entries})
    env_index = {env: i for i, env in enumerate(envs)}
    train_items = [(e.file_id, e.label, env_index[e.env_id]) for e in train_entries]
    dev_items = [(e.file_id, e.label) for e in parse_protocol(args.dev_proto)]
    train_loader = loader(args.train_audio, train_items, "flac", train=True)

    extractor = WavLMEarlyLayers(layers).to(device)
    if args.arch == "bires":
        model = WavLMBiResECAPA(num_layers=len(layers), channels=args.channels, backend=args.backend,
                                skip=args.skip).to(device)
    else:
        model = WavLMECAPA(num_layers=len(layers), channels=args.channels, backend=args.backend).to(device)
    adversary = None
    if args.adv_env_weight > 0:
        if args.arch != "single":
            parser.error("--adv_env_weight is implemented for --arch single")
        adversary = DomainAdversary(emb_dim=192, num_domains=len(envs)).to(device)
        print(f"Domain-adversarial training against {len(envs)} environments "
              f"(chance accuracy {100 / len(envs):.1f}%), max weight {args.adv_env_weight:g}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {n_params / 1e6:.2f}M "
          f"(WavLM frozen, transformer blocks kept: {len(extractor.wavlm.encoder.layers)})")

    criterion = nn.CrossEntropyLoss()
    params = list(model.parameters()) + (list(adversary.parameters()) if adversary is not None else [])
    optimizer = torch.optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * len(train_loader))

    # ── Timing mode: measure throughput and exit ─────────────
    if args.timing_batches > 0:
        model.train()
        times, warmup = [], 3
        t_prev = time.time()
        for i, (wav, y, _) in enumerate(train_loader):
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
    total_steps, step = args.epochs * len(train_loader), 0
    for epoch in range(args.epochs):
        model.train()
        if adversary is not None:
            adversary.train()
        running_loss, correct, total, env_correct = 0.0, 0, 0, 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}", leave=False)
        for wav, y, env in pbar:
            wav, y = wav.to(device, non_blocking=True), y.to(device)
            optimizer.zero_grad()
            feats = extract(extractor, wav, device)
            if adversary is not None:
                out, emb = model(feats, return_embedding=True)
                coeff = args.adv_env_weight * grl_coefficient(step / total_steps)
                env_out = adversary(emb, coeff)
                env = env.to(device)
                loss = criterion(out, y) + criterion(env_out, env)
                env_correct += env_out.argmax(1).eq(env).sum().item()
            else:
                out = model(feats)
                loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            scheduler.step()
            step += 1
            running_loss += loss.item() * y.size(0)
            correct += out.argmax(1).eq(y).sum().item()
            total += y.size(0)
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
        env_acc = 100.0 * env_correct / total if adversary is not None else None

        scores, labels, diag = score(extractor, model, dev_loader, device, "2019 dev")
        eer, th = evaluate_eer(scores, labels)
        eer_pct = eer * 100.0
        weights = torch.softmax(model.layer_weights.detach(), dim=0).cpu().numpy()
        weights_str = " ".join(f"L{l}:{w:.2f}" for l, w in zip(layers, weights))
        print(f"Epoch {epoch+1:2d}/{args.epochs:2d} | Train Loss: {running_loss/total:.4f} "
              f"Acc: {correct/total:.4f} | Val EER: {eer_pct:.2f}% | layer weights: {weights_str}"
              + (f" | cos(e1,e2): {diag['cos_e1_e2']:.3f} | attn branch1: {diag['attn_branch1']:.3f}" if diag else "")
              + (f" | env acc (train): {env_acc:.1f}%" if env_acc is not None else ""))
        if eer_pct < best["eer"]:
            best = {"eer": eer_pct, "epoch": epoch + 1, "threshold": th, "diag_dev": diag, "env_acc": env_acc,
                    "layer_weights": {f"layer_{l}": round(float(w), 4) for l, w in zip(layers, weights)}}
            torch.save({"epoch": epoch + 1, "model_state_dict": model.state_dict(), "eer": eer,
                        "threshold": th, "args": vars(args)}, ckpt_path)
            print(f"  >>> New Best EER: {eer_pct:.2f}% (Saved to {ckpt_path})")

    # Zero-shot 2017 evaluation of the dev-selected checkpoint
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model_state_dict"])
    items_2017 = parse_2017_protocol(args.protocol_2017)
    scores, labels, diag_17 = score(extractor, model, loader(args.audio_2017, items_2017, "wav"), device, "2017 eval")
    eer_17 = evaluate_eer(scores, labels)[0] * 100.0

    print("\n" + "=" * 70)
    print(f" {run_name}: best epoch {best['epoch']} | 2019 dev EER {best['eer']:.2f}% | "
          f"2017 eval EER {eer_17:.2f}%")
    print(f" Layer weights (best epoch): {best['layer_weights']}")
    if diag_17:
        print(f" cos(e1,e2): dev {best['diag_dev']['cos_e1_e2']:.3f}, 2017 {diag_17['cos_e1_e2']:.3f} | "
              f"attn branch1: dev {best['diag_dev']['attn_branch1']:.3f}, 2017 {diag_17['attn_branch1']:.3f}")
    print(" Reference, WavLM-only (pooled, all 13 layers): 2019 dev 9.33% | 2017 eval 32.88%")
    print("=" * 70)

    results = {}
    if os.path.exists(args.out_json):
        with open(args.out_json) as f:
            results = json.load(f)
    results[run_name] = {
        "backend": args.backend, "arch": args.arch, "skip": args.skip if args.arch == "bires" else None,
        "layers": layers, "channels": args.channels, "trim_db": args.trim_db,
        "adv_env_weight": args.adv_env_weight, "env_acc_train_best_epoch": best["env_acc"],
        "max_len": args.max_len,
        "seed": args.seed,
        "best_epoch": best["epoch"], "eer_2019_dev": round(best["eer"], 2),
        "eer_2017_eval": round(eer_17, 2), "layer_weights": best["layer_weights"],
    }
    if diag_17:
        results[run_name]["cos_e1_e2"] = {"2019_dev": round(best["diag_dev"]["cos_e1_e2"], 4),
                                          "2017_eval": round(diag_17["cos_e1_e2"], 4)}
        results[run_name]["attn_branch1"] = {"2019_dev": round(best["diag_dev"]["attn_branch1"], 4),
                                             "2017_eval": round(diag_17["attn_branch1"], 4)}
    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {args.out_json}")


if __name__ == "__main__":
    main()
