"""
Post-hoc probe: how much 2019 PA environment information is left in trained ECAPA embeddings?

For each checkpoint, extracts the 192-d embeddings of a fixed, class- and environment-balanced
subset of 2019 PA dev (same trimming/layers as the checkpoint was trained with) and fits fresh
logistic-regression probes (5-fold CV) for: the 27 environments, each environment factor
(room size, reverberation T60, talker distance; 3 classes each) and bonafide/spoof.
High environment accuracy means the embedding still encodes the room; near chance means it
does not. Comparing the non-adversarial and adversarial checkpoints shows whether gradient
reversal actually removed environment information.
"""
import os
import json
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data.dataset import parse_protocol
from models.ecapa import WavLMEarlyLayers, WavLMECAPA
from train_ecapa import get_device, parse_layers, WaveformDataset, extract


def balanced_subset(entries, per_env, seed):
    """Up to per_env clips per environment, half bonafide where available."""
    rng = np.random.default_rng(seed)
    chosen = []
    for env in sorted({e.env_id for e in entries}):
        for key, n in (("bonafide", per_env // 2), ("spoof", per_env - per_env // 2)):
            pool = [e for e in entries if e.env_id == env and e.key == key]
            idx = rng.choice(len(pool), size=min(n, len(pool)), replace=False)
            chosen.extend(pool[i] for i in idx)
    return chosen


def probe(feats, labels, seed):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.1))
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    return round(100.0 * cross_val_score(clf, feats, labels, cv=cv).mean(), 2)


def main():
    parser = argparse.ArgumentParser(description="Probe environment information in ECAPA embeddings")
    parser.add_argument("--dev_audio", required=True, help="2019 PA dev flac directory")
    parser.add_argument("--dev_proto", required=True)
    parser.add_argument("--checkpoints", nargs="+", required=True, help="Checkpoint paths to probe")
    parser.add_argument("--per_env", type=int, default=200, help="Clips per environment (27 environments)")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out_json", default="outputs/embedding_env_probe.json")
    args = parser.parse_args()

    device = get_device()
    nw = 0 if device.type == "mps" else args.num_workers
    entries = balanced_subset(parse_protocol(args.dev_proto), args.per_env, args.seed)
    env = np.array([e.env_id for e in entries])
    cls = np.array([e.label for e in entries])
    print(f"Device: {device} | probe set: {len(entries)} clips, {len(set(env))} environments, "
          f"{int(cls.sum())} bonafide")

    results = {}
    if os.path.exists(args.out_json):
        with open(args.out_json) as f:
            results = json.load(f)
    for ckpt_path in args.checkpoints:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        a = ckpt["args"]
        layers = parse_layers(a["layers"])
        extractor = WavLMEarlyLayers(layers).to(device)
        model = WavLMECAPA(num_layers=len(layers), channels=a["channels"], backend=a["backend"]).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        ds = WaveformDataset(args.dev_audio, [(e.file_id, e.label) for e in entries], "flac",
                             a.get("max_len", 64000), random_crop=False, trim_db=a.get("trim_db", 0))
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=nw)
        embs = []
        with torch.no_grad():
            for wav, _, _ in tqdm(loader, desc=os.path.basename(ckpt_path), leave=False):
                _, emb = model(extract(extractor, wav.to(device), device), return_embedding=True)
                embs.append(emb.float().cpu().numpy())
        embs = np.concatenate(embs)

        name = os.path.basename(ckpt_path).replace("_best.pt", "")
        r = {"adv_env_weight": a.get("adv_env_weight", 0), "trim_db": a.get("trim_db", 0),
             "n_clips": len(entries),
             "env27_acc": probe(embs, env, args.seed),
             "room_size_acc": probe(embs, np.array([e[0] for e in env]), args.seed),
             "t60_acc": probe(embs, np.array([e[1] for e in env]), args.seed),
             "talker_distance_acc": probe(embs, np.array([e[2] for e in env]), args.seed),
             "bonafide_spoof_acc": probe(embs, cls, args.seed)}
        results[name] = r
        print(f"{name:<52} env27 {r['env27_acc']:5.1f}% (chance 3.7) | room {r['room_size_acc']:5.1f}% | "
              f"T60 {r['t60_acc']:5.1f}% | distance {r['talker_distance_acc']:5.1f}% (chance 33.3) | "
              f"bonafide/spoof {r['bonafide_spoof_acc']:5.1f}%")

    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {args.out_json}")


if __name__ == "__main__":
    main()
