"""
Revision P3: scores for fixing CM thresholds without test data. Calibration set = every bona fide clip of
2019 PA Dev, once as it is (label 1) and once turned into an RLS pseudo-replay (label 0): full RLS
(linear + non-linear + second hop), a new loudspeaker per clip, generator seed 999 (no training run used
it), no extra channel on the genuine copies. Same preprocessing as eval_ecapa.py (trim, first 4 s,
repeat-padding). Log-odds scores to <out>/<checkpoint name>__rls_calibration.txt.

  python revision/p3/score_calibration.py --pa2019_dir ... --checkpoints outputs/checkpoints/X_best.pt ... --out revision/p3/scores
"""
import os
import sys
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "codebase_wavelm"))
from data.dataset import parse_protocol
from train_ecapa import WaveformDataset, extract, parse_layers, get_device
from models.ecapa import WavLMEarlyLayers, WavLMECAPA
from augment.rls import RandomLoudspeakers

CAL_SEED = 999


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pa2019_dir", required=True)
    p.add_argument("--checkpoints", nargs="+", required=True)
    p.add_argument("--out", default="revision/p3/scores")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=8)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    proto = os.path.join(args.pa2019_dir, "ASVspoof2019_PA_cm_protocols", "ASVspoof2019.PA.cm.dev.trl.txt")
    genuine = [e.file_id for e in parse_protocol(proto) if e.label == 1]
    items = [(f, 1, -1, False) for f in genuine] + [(f, 0, -1, True) for f in genuine]
    audio = os.path.join(args.pa2019_dir, "ASVspoof2019_PA_dev", "flac")
    device = get_device()
    print(f"Calibration set: {len(genuine)} genuine 2019 PA Dev clips + as many RLS pseudo-replays (seed {CAL_SEED})")
    for ckpt_path in args.checkpoints:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        a = ckpt["args"]
        layers = parse_layers(a["layers"])
        extractor = WavLMEarlyLayers(layers).to(device)
        model = WavLMECAPA(num_layers=len(layers), channels=a["channels"], backend=a["backend"]).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        # the same pseudo-replays for every checkpoint: a fresh generator and an unshuffled loader each time
        rls = RandomLoudspeakers(0, ("linear", "nonlinear", "hop"), p_channel=0.0, seed=CAL_SEED, device=device)
        ds = WaveformDataset(audio, items, "flac", a.get("max_len", 64000), random_crop=False, trim_db=a.get("trim_db", 0))
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        name = os.path.basename(ckpt_path).replace("_best.pt", "")
        scores = []
        with torch.no_grad():
            for wav, y, _, pseudo in tqdm(loader, desc=name, leave=False):
                wav = rls(wav.to(device), pseudo.to(device))
                out = model(extract(extractor, wav, device))
                scores.extend((out[:, 1] - out[:, 0]).cpu().numpy())
        with open(os.path.join(args.out, f"{name}__rls_calibration.txt"), "w") as f:
            for (fid, lab, _, ps), s in zip(items, scores):
                f.write(f"{fid}{'_rls' if ps else ''} {lab} {s:.6f}\n")
        s = np.array(scores); lab = np.array([it[1] for it in items])
        print(f"{name}: median log-odds genuine {np.median(s[lab == 1]):.2f}, pseudo-replay {np.median(s[lab == 0]):.2f}",
              flush=True)


if __name__ == "__main__":
    main()
