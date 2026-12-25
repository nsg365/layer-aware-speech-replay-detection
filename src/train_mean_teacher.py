"""
Teacher-student unsupervised domain adaptation (mean teacher: Tarvainen & Valpola, NeurIPS 2017;
self-ensembling for domain adaptation: French et al., ICLR 2018) for the ECAPA-TDNN on early
WavLM layers.

Student: same model and recipe as train_ecapa.py (2019 PA labels, cross-entropy).
Teacher: exponential moving average of the student's weights.
Unlabeled target data: ASVspoof 2017 V2 train + dev audio. Labels are never read. Each
unlabeled clip is perturbed twice (gain, additive noise, circular time shift); the student sees
one view, the teacher the other, and a consistency loss (MSE between class probabilities,
ramped up over training) makes the student agree with the teacher on target-domain audio.

The epoch is selected on the teacher's 2019 PA dev EER (no 2017 labels anywhere); the selected
teacher is then evaluated on 2017 V2 eval, which is never used during training. Because unlabeled
2017 audio is used, results are unsupervised domain adaptation, not zero-shot.
"""
import os
import json
import copy
import math
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset
from tqdm import tqdm

from data.dataset import parse_protocol
from eval_cross_dataset import parse_2017_protocol
from models.ecapa import WavLMEarlyLayers, WavLMECAPA
from train_ecapa import get_device, parse_layers, WaveformDataset, extract, score
from eval import evaluate_eer


def augment(wav, gen):
    """Random gain (+-3 dB), additive white noise at 20-40 dB SNR, circular shift up to 0.5 s."""
    b, n = wav.shape
    gain = 10 ** (torch.empty(b, 1, device=wav.device).uniform_(-3, 3, generator=gen) / 20)
    x = wav * gain
    snr_db = torch.empty(b, 1, device=wav.device).uniform_(20, 40, generator=gen)
    power = x.pow(2).mean(dim=1, keepdim=True).clamp(min=1e-10)
    noise = torch.randn(x.shape, device=wav.device, generator=gen) * torch.sqrt(power / 10 ** (snr_db / 10))
    x = x + noise
    shifts = torch.randint(0, 8000, (b,), device=wav.device, generator=gen)
    idx = (torch.arange(n, device=wav.device).unsqueeze(0) - shifts.unsqueeze(1)) % n
    return torch.gather(x, 1, idx)


def consistency_rampup(progress, length=0.3):
    """Sigmoid ramp-up from 0 to 1 over the first `length` fraction of training (Laine & Aila)."""
    if progress >= length:
        return 1.0
    p = 1.0 - progress / length
    return math.exp(-5.0 * p * p)


@torch.no_grad()
def update_teacher(teacher, student, decay):
    """EMA of parameters; buffers (BatchNorm statistics) copied from the student."""
    for t, s in zip(teacher.parameters(), student.parameters()):
        t.mul_(decay).add_(s, alpha=1.0 - decay)
    for t, s in zip(teacher.buffers(), student.buffers()):
        t.copy_(s)


def cycle(loader):
    while True:
        for batch in loader:
            yield batch


def main():
    parser = argparse.ArgumentParser(description="Mean-teacher domain adaptation, ECAPA on early WavLM layers")
    parser.add_argument("--train_audio", required=True, help="2019 PA train flac directory")
    parser.add_argument("--train_proto", required=True)
    parser.add_argument("--dev_audio", required=True, help="2019 PA dev flac directory")
    parser.add_argument("--dev_proto", required=True)
    parser.add_argument("--audio_2017", required=True, help="2017 V2 eval wav directory")
    parser.add_argument("--protocol_2017", required=True)
    parser.add_argument("--unlabeled_audio_2017", nargs="+", required=True,
                        help="2017 V2 train and dev wav directories (labels are not used)")
    parser.add_argument("--unlabeled_proto_2017", nargs="+", required=True,
                        help="Matching 2017 V2 protocol files (only file names are read)")
    parser.add_argument("--layers", default="0-4")
    parser.add_argument("--channels", type=int, default=512)
    parser.add_argument("--backend", default="speechbrain", choices=["ours", "speechbrain"])
    parser.add_argument("--trim_db", type=float, default=40)
    parser.add_argument("--max_len", type=int, default=64000)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=2e-5)
    parser.add_argument("--ema_decay", type=float, default=0.999)
    parser.add_argument("--cons_weight", type=float, default=10.0, help="Max weight of the consistency loss")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--tag", default="")
    parser.add_argument("--save_dir", default="outputs/checkpoints")
    parser.add_argument("--out_json", default="outputs/mean_teacher_results.json")
    args = parser.parse_args()
    if len(args.unlabeled_audio_2017) != len(args.unlabeled_proto_2017):
        parser.error("--unlabeled_audio_2017 and --unlabeled_proto_2017 need the same number of entries")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device()
    gen = torch.Generator(device=device).manual_seed(args.seed)
    nw = 0 if device.type == "mps" else args.num_workers
    layers = parse_layers(args.layers)
    backend_tag = "_sb" if args.backend == "speechbrain" else ""
    trim_tag = f"_trim{args.trim_db:g}" if args.trim_db > 0 else ""
    run_name = (f"meanteacher{backend_tag}_wavlm_L{layers[0]}-{layers[-1]}_c{args.channels}{trim_tag}"
                f"_cons{args.cons_weight:g}{args.tag}")
    print(f"Device: {device} | Run: {run_name} | layers: {layers} | trim_db: {args.trim_db:g} | "
          f"cons_weight: {args.cons_weight:g} | ema_decay: {args.ema_decay} | lr: {args.lr} | seed: {args.seed}")

    def loader(dataset, train=False):
        return DataLoader(dataset, batch_size=args.batch_size, shuffle=train, num_workers=nw,
                          pin_memory=(device.type == "cuda"), drop_last=train, persistent_workers=(nw > 0))

    def dataset(audio_dir, items, ext, train=False):
        return WaveformDataset(audio_dir, items, ext, args.max_len, random_crop=train, trim_db=args.trim_db)

    train_items = [(e.file_id, e.label) for e in parse_protocol(args.train_proto)]
    dev_items = [(e.file_id, e.label) for e in parse_protocol(args.dev_proto)]
    # Unlabeled target data: file names only; the label slot is filled with -1 and never used
    unlabeled = ConcatDataset([
        dataset(audio_dir, [(fid, -1) for fid, _ in parse_2017_protocol(proto)], "wav", train=True)
        for audio_dir, proto in zip(args.unlabeled_audio_2017, args.unlabeled_proto_2017)])
    train_loader = loader(dataset(args.train_audio, train_items, "flac", train=True), train=True)
    unlabeled_iter = cycle(loader(unlabeled, train=True))
    dev_loader = loader(dataset(args.dev_audio, dev_items, "flac"))
    print(f"Labeled 2019 PA train: {len(train_items)} | unlabeled 2017 V2: {len(unlabeled)} | "
          f"2019 dev: {len(dev_items)}")

    extractor = WavLMEarlyLayers(layers).to(device)
    student = WavLMECAPA(num_layers=len(layers), channels=args.channels, backend=args.backend).to(device)
    teacher = copy.deepcopy(student)
    for p in teacher.parameters():
        p.requires_grad = False

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(student.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    os.makedirs(args.save_dir, exist_ok=True)
    ckpt_path = os.path.join(args.save_dir, f"{run_name}_best.pt")
    best, step = {"eer": float("inf")}, 0
    for epoch in range(args.epochs):
        student.train()
        teacher.eval()
        sums = {"ce": 0.0, "cons": 0.0, "agree": 0.0, "bona_t": 0.0}
        correct, total, n_u = 0, 0, 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}", leave=False)
        for wav, y, _ in pbar:
            wav, y = wav.to(device, non_blocking=True), y.to(device)
            wav_u = next(unlabeled_iter)[0].to(device, non_blocking=True)

            out = student(extract(extractor, wav, device))
            ce = criterion(out, y)
            p_student = torch.softmax(student(extract(extractor, augment(wav_u, gen), device)), dim=1)
            with torch.no_grad():
                p_teacher = torch.softmax(teacher(extract(extractor, augment(wav_u, gen), device)), dim=1)
            cons = ((p_student - p_teacher) ** 2).sum(dim=1).mean()
            w = args.cons_weight * consistency_rampup(step / total_steps)
            loss = ce + w * cons

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            update_teacher(teacher, student, args.ema_decay)
            step += 1

            correct += out.argmax(1).eq(y).sum().item()
            total += y.size(0)
            sums["ce"] += ce.item() * y.size(0)
            sums["cons"] += cons.item() * wav_u.size(0)
            sums["agree"] += p_student.argmax(1).eq(p_teacher.argmax(1)).sum().item()
            sums["bona_t"] += p_teacher.argmax(1).sum().item()
            n_u += wav_u.size(0)
            pbar.set_postfix({"ce": f"{ce.item():.4f}", "cons": f"{cons.item():.4f}"})

        scores, labels, _ = score(extractor, teacher, dev_loader, device, "2019 dev (teacher)")
        eer, th = evaluate_eer(scores, labels)
        eer_pct = eer * 100.0
        weights = torch.softmax(teacher.layer_weights.detach(), dim=0).cpu().numpy()
        weights_str = " ".join(f"L{l}:{v:.2f}" for l, v in zip(layers, weights))
        diag = {"cons_loss": sums["cons"] / n_u, "student_teacher_agreement": sums["agree"] / n_u,
                "teacher_bonafide_rate_2017": sums["bona_t"] / n_u}
        print(f"Epoch {epoch+1:2d}/{args.epochs:2d} | CE: {sums['ce']/total:.4f} Acc: {correct/total:.4f} | "
              f"cons: {diag['cons_loss']:.4f} (weight {w:.2f}) | agree on 2017: {diag['student_teacher_agreement']:.3f} | "
              f"teacher bonafide rate on 2017: {diag['teacher_bonafide_rate_2017']:.3f} | "
              f"Val EER (teacher): {eer_pct:.2f}% | layer weights: {weights_str}")
        if eer_pct < best["eer"]:
            best = {"eer": eer_pct, "epoch": epoch + 1, "threshold": th, "diag": diag,
                    "layer_weights": {f"layer_{l}": round(float(v), 4) for l, v in zip(layers, weights)}}
            torch.save({"epoch": epoch + 1, "model_state_dict": teacher.state_dict(), "eer": eer,
                        "threshold": th, "args": vars(args)}, ckpt_path)
            print(f"  >>> New Best EER: {eer_pct:.2f}% (Saved teacher to {ckpt_path})")

    # Evaluate the selected teacher on 2017 V2 eval (never used during training)
    teacher.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model_state_dict"])
    items_2017 = parse_2017_protocol(args.protocol_2017)
    scores, labels, _ = score(extractor, teacher, loader(dataset(args.audio_2017, items_2017, "wav")),
                              device, "2017 eval")
    eer_17 = evaluate_eer(scores, labels)[0] * 100.0

    print("\n" + "=" * 70)
    print(f" {run_name}: best epoch {best['epoch']} | 2019 dev EER {best['eer']:.2f}% | 2017 eval EER {eer_17:.2f}%")
    print(f" Layer weights (best epoch): {best['layer_weights']}")
    print(" Reference, same recipe without teacher (trim 40, 3 seeds): 2019 dev 12.50% | 2017 eval 35.21%")
    print("=" * 70)

    results = {}
    if os.path.exists(args.out_json):
        with open(args.out_json) as f:
            results = json.load(f)
    results[run_name] = {
        "backend": args.backend, "layers": layers, "channels": args.channels, "trim_db": args.trim_db,
        "cons_weight": args.cons_weight, "ema_decay": args.ema_decay, "lr": args.lr, "seed": args.seed,
        "n_unlabeled_2017": len(unlabeled), "best_epoch": best["epoch"],
        "eer_2019_dev": round(best["eer"], 2), "eer_2017_eval": round(eer_17, 2),
        "diag_best_epoch": {k: round(v, 4) for k, v in best["diag"].items()},
        "layer_weights": best["layer_weights"],
    }
    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {args.out_json}")


if __name__ == "__main__":
    main()
