"""
Evaluate trained ECAPA checkpoints (train_ecapa.py / train_mean_teacher.py) on extra test sets
without retraining: ReMASC eval (genuine vs replayed, 11 unseen speakers) and/or 2017 V2 eval.
Each model is rebuilt from the arguments stored in its checkpoint (layers, backend, arch, trimming).
"""
import os
import json
import argparse
import torch
from torch.utils.data import DataLoader

from eval_cross_dataset import parse_2017_protocol
from models.ecapa import WavLMEarlyLayers, WavLMECAPA, WavLMBiResECAPA
from train_ecapa import get_device, parse_layers, WaveformDataset, score, remasc_items
from eval import evaluate_eer


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained ECAPA checkpoints on extra test sets")
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--remasc_dir", default=None, help="Converted ReMASC root (core/, eval/)")
    parser.add_argument("--audio_2017", default=None, help="2017 V2 eval wav directory (optional)")
    parser.add_argument("--protocol_2017", default=None)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--out_json", default="outputs/ecapa_crosseval.json")
    args = parser.parse_args()

    tests = []
    if args.remasc_dir:
        tests.append(("remasc_eval", "ReMASC eval", os.path.join(args.remasc_dir, "eval", "wav"),
                      remasc_items(args.remasc_dir, "eval"), "wav"))
    if args.audio_2017 and args.protocol_2017:
        tests.append(("2017_eval", "2017 eval", args.audio_2017, parse_2017_protocol(args.protocol_2017), "wav"))
    if not tests:
        parser.error("Give --remasc_dir and/or --audio_2017 with --protocol_2017")

    device = get_device()
    nw = 0 if device.type == "mps" else args.num_workers
    results = {}
    if os.path.exists(args.out_json):
        with open(args.out_json) as f:
            results = json.load(f)

    for ckpt_path in args.checkpoints:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        a = ckpt["args"]
        layers = parse_layers(a["layers"])
        extractor = WavLMEarlyLayers(layers).to(device)
        if a.get("arch", "single") == "bires":
            model = WavLMBiResECAPA(num_layers=len(layers), channels=a["channels"], backend=a["backend"],
                                    skip=a.get("skip", 1)).to(device)
        else:
            model = WavLMECAPA(num_layers=len(layers), channels=a["channels"], backend=a["backend"]).to(device)
        model.load_state_dict(ckpt["model_state_dict"])

        name = os.path.basename(ckpt_path).replace("_best.pt", "")
        entry = {"trim_db": a.get("trim_db", 0), "layers": layers}
        for key, label, audio, items, ext in tests:
            ds = WaveformDataset(audio, items, ext, a.get("max_len", 64000), random_crop=False,
                                 trim_db=a.get("trim_db", 0))
            loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=nw)
            scores, labels, _ = score(extractor, model, loader, device, f"{name} | {label}")
            entry[f"eer_{key}"] = round(evaluate_eer(scores, labels)[0] * 100.0, 2)
        results[name] = entry
        print(f"{name:<56} " + " | ".join(f"{label} EER {entry[f'eer_{key}']:.2f}%" for key, label, *_ in tests),
              flush=True)

    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {args.out_json}")


if __name__ == "__main__":
    main()
