"""
Evaluate trained ECAPA checkpoints (train_ecapa.py / train_mean_teacher.py) on extra test sets
without retraining: ReMASC eval (genuine vs replayed, 11 unseen speakers), 2017 V2 eval and/or
2019 PA dev. Each model is rebuilt from the arguments stored in its checkpoint (layers, backend,
arch, trimming). --scores_dir also writes every clip's score (<file id> <label> <score>, label 1 =
genuine) to <scores_dir>/<checkpoint name>__<test>.txt, for score-distribution plots and for
sasv_eval.py.
"""
import os
import json
import argparse
import torch
from torch.utils.data import DataLoader

from eval_cross_dataset import parse_2017_protocol
from data.dataset import parse_protocol
from models.ecapa import WavLMEarlyLayers, WavLMECAPA, WavLMBiResECAPA
from train_ecapa import get_device, parse_layers, WaveformDataset, score, remasc_items, remasc_core_speakers
from eval import evaluate_eer


def pa2021_audio_dir(root):
    """The flac folder of the extracted 2021 PA eval parts."""
    for d, _, files in os.walk(root):
        if any(f.endswith(".flac") for f in files[:50]):
            return d
    raise FileNotFoundError(f"no .flac files under {root}")


def pa2021_items(root, spec):
    """
    (trial id, label 1 = bona fide) for spec 'subset' or 'subset:trim|notrim' from
    keys/PA/CM/trial_metadata.txt, whose columns are speaker, trial, ASV room, ASV mic, distance,
    attacker room, attacker mic, replay device, attacker distance, key, trim, subset.
    """
    subset, _, trim = spec.partition(":")
    path = os.path.join(root, "keys", "PA", "CM", "trial_metadata.txt")
    items = []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) >= 12 and p[11] == subset and (not trim or p[10] == trim):
                items.append((p[1], 1 if p[9] == "bonafide" else 0))
    if not items:
        raise ValueError(f"no trials for '{spec}' in {path}")
    return items


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained ECAPA checkpoints on extra test sets")
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--remasc_dir", default=None, help="Converted ReMASC root (core/, eval/)")
    parser.add_argument("--audio_2017", default=None, help="2017 V2 eval wav directory (optional)")
    parser.add_argument("--protocol_2017", default=None)
    parser.add_argument("--no_remasc_eval", action="store_true", help="Skip ReMASC eval (e.g. with --remasc_core_dev)")
    parser.add_argument("--remasc_core_dev", action="store_true",
                        help="Also test the 8 held-out ReMASC Core speakers (threshold calibration)")
    parser.add_argument("--audio_2017_dev", default=None, help="2017 V2 dev wav directory (optional)")
    parser.add_argument("--protocol_2017_dev", default=None)
    parser.add_argument("--pa2019_dir", default=None, help="ASVspoof2019_PA/PA directory (tests 2019 PA dev)")
    parser.add_argument("--pa2021_dir", default=None,
                        help="ASVspoof 2021 PA root (download_asvspoof2021_pa.sh DEST: audio + keys/)")
    parser.add_argument("--pa2021_subsets", default="hidden:trim,hidden:notrim",
                        help="Comma-separated subset[:trim|notrim] of the metadata (eval, progress, hidden). The "
                             "official README calls hidden:trim real-replayed and hidden:notrim simulated")
    parser.add_argument("--extra_test", action="append", default=[],
                        help="Extra test set NAME:AUDIO_DIR:LIST:EXT (LIST lines 'file_id label', label 1 = genuine); repeatable")
    parser.add_argument("--scores_dir", default=None, help="Also save per-clip scores here")
    parser.add_argument("--logits", action="store_true",
                        help="Score with the bonafide log-odds instead of the probability (no saturation ties)")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--out_json", default="outputs/ecapa_crosseval.json")
    args = parser.parse_args()

    tests = []
    if args.remasc_dir and not args.no_remasc_eval:
        tests.append(("remasc_eval", "ReMASC eval", os.path.join(args.remasc_dir, "eval", "wav"),
                      remasc_items(args.remasc_dir, "eval"), "wav"))
    if args.remasc_dir and args.remasc_core_dev:
        tests.append(("remasc_core_dev", "ReMASC core held-out", os.path.join(args.remasc_dir, "core", "wav"),
                      remasc_items(args.remasc_dir, "core", remasc_core_speakers(args.remasc_dir)[1]), "wav"))
    if args.audio_2017_dev and args.protocol_2017_dev:
        tests.append(("2017_dev", "2017 dev", args.audio_2017_dev, parse_2017_protocol(args.protocol_2017_dev), "wav"))
    if args.audio_2017 and args.protocol_2017:
        tests.append(("2017_eval", "2017 eval", args.audio_2017, parse_2017_protocol(args.protocol_2017), "wav"))
    if args.pa2019_dir:
        proto = os.path.join(args.pa2019_dir, "ASVspoof2019_PA_cm_protocols", "ASVspoof2019.PA.cm.dev.trl.txt")
        tests.append(("2019_dev", "2019 dev", os.path.join(args.pa2019_dir, "ASVspoof2019_PA_dev", "flac"),
                      [(e.file_id, e.label) for e in parse_protocol(proto)], "flac"))
    if args.pa2021_dir:
        for spec in args.pa2021_subsets.split(","):
            tests.append((f"2021pa_{spec.replace(':', '_')}", f"2021 PA {spec}", pa2021_audio_dir(args.pa2021_dir),
                          pa2021_items(args.pa2021_dir, spec), "flac"))
    for spec in args.extra_test:
        name, audio_dir, list_file, ext = spec.split(":")
        items = [(l.split()[0], int(l.split()[1])) for l in open(list_file) if l.strip()]
        tests.append((name, name, audio_dir, items, ext))
    if not tests:
        parser.error("Give --remasc_dir, --audio_2017 with --protocol_2017, --pa2019_dir and/or --pa2021_dir")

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
            scores, labels, _ = score(extractor, model, loader, device, f"{name} | {label}", logits=args.logits)
            entry[f"eer_{key}"] = round(evaluate_eer(scores, labels)[0] * 100.0, 2)
            if args.scores_dir:
                os.makedirs(args.scores_dir, exist_ok=True)
                with open(os.path.join(args.scores_dir, f"{name}__{key}.txt"), "w") as f:
                    for (file_id, *_), lab, sc in zip(items, labels, scores):
                        f.write(f"{file_id} {int(lab)} {sc:.6f}\n")
        results[name] = entry
        print(f"{name:<56} " + " | ".join(f"{label} EER {entry[f'eer_{key}']:.2f}%" for key, label, *_ in tests),
              flush=True)

    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {args.out_json}")


if __name__ == "__main__":
    main()
