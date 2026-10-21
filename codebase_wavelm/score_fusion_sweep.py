"""
Score-level (late) fusion sweep: WavLM-only + LCNN-CQT.

Combines per-utterance log-odds scores as  alpha * WavLM + (1 - alpha) * LCNN  for alpha in [0, 1]
and reports EER on ASVspoof 2019 PA dev and ASVspoof 2017 V2 eval. Each system's scores are
z-normalised with its 2019 dev statistics, so no 2017 information is used before fusion.

Two operating points are reported:
  - dev_selected:   alpha chosen on 2019 dev  -> a legitimate zero-shot late-fusion result
  - oracle_2017:    alpha chosen on 2017 eval -> diagnostic only (does CQT add anything on 2017?)
"""
import os
import json
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import CachedCQTDataset
from train_fusion import DualModalCachedDataset
from eval_cross_dataset import CQTOnlyDataset, CrossDatasetCachedDataset
from models.classifiers import LCNN
from models.fusion import CachedWavLMOnly
from eval import evaluate_eer


def log_odds(logits):
    """Bonafide log-odds from 2-class logits (class 1 = bonafide)."""
    return (logits[:, 1] - logits[:, 0]).cpu().numpy()


def score_lcnn(model, loader, device):
    scores, labels = [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc="  LCNN", leave=False):
            x, y = batch[0], batch[1]
            scores.append(log_odds(model(x.to(device))))
            labels.append(np.asarray(y))
    return np.concatenate(scores), np.concatenate(labels)


def score_wavlm(model, loader, device):
    scores, labels = [], []
    with torch.no_grad():
        for cqt_x, wavlm_x, y, _ in tqdm(loader, desc="  WavLM", leave=False):
            scores.append(log_odds(model(cqt_x.to(device), wavlm_x.to(device))))
            labels.append(np.asarray(y))
    return np.concatenate(scores), np.concatenate(labels)


def eer_pct(scores, labels):
    eer, _ = evaluate_eer(scores, labels)
    return round(eer * 100.0, 2)


def main():
    parser = argparse.ArgumentParser(description="Score-level fusion sweep (WavLM-only + LCNN)")
    parser.add_argument("--dev_proto", required=True, help="2019 PA dev protocol")
    parser.add_argument("--cqt_dev", default="outputs/cqt_cache/dev")
    parser.add_argument("--wavlm_dev", default="outputs/wavlm_cache/dev")
    parser.add_argument("--protocol_2017", required=True, help="2017 V2 eval protocol")
    parser.add_argument("--cqt_2017", default="outputs/cqt_cache/2017_eval")
    parser.add_argument("--wavlm_2017", default="outputs/wavlm_cache/2017_eval")
    parser.add_argument("--checkpoint_dir", default="outputs/checkpoints")
    parser.add_argument("--lcnn_ckpt", default="lcnn_wrap_best.pt")
    parser.add_argument("--wavlm_ckpt", default="wavlm_only_best.pt")
    parser.add_argument("--pad_mode", default="wrap", choices=["constant", "wrap"],
                        help="CQT padding; must match how the LCNN checkpoint was trained")
    parser.add_argument("--step", type=float, default=0.05)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--out_json", default="outputs/score_fusion_sweep.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nw = min(os.cpu_count() or 1, 8)
    print(f"Score-level fusion sweep | Device: {device} | LCNN: {args.lcnn_ckpt} | "
          f"WavLM: {args.wavlm_ckpt} | pad_mode: {args.pad_mode}")

    # ── Load both systems ────────────────────────────────────
    lcnn = LCNN(num_classes=2).to(device)
    ckpt = torch.load(os.path.join(args.checkpoint_dir, args.lcnn_ckpt), map_location=device, weights_only=False)
    lcnn.load_state_dict(ckpt["model_state_dict"])
    lcnn.eval()

    ckpt = torch.load(os.path.join(args.checkpoint_dir, args.wavlm_ckpt), map_location=device, weights_only=False)
    wavlm = CachedWavLMOnly(num_classes=2, **ckpt.get("model_kwargs", {})).to(device)
    wavlm.load_state_dict(ckpt["model_state_dict"])
    wavlm.eval()

    def loader(ds):
        return DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=nw)

    # ── Score 2019 dev and 2017 eval (same protocol order for both systems) ──
    print("Scoring 2019 PA dev...")
    c_dev, y_dev = score_lcnn(lcnn, loader(CachedCQTDataset(args.cqt_dev, args.dev_proto, pad_mode=args.pad_mode)), device)
    w_dev, y_dev_w = score_wavlm(wavlm, loader(DualModalCachedDataset(
        args.cqt_dev, args.wavlm_dev, args.dev_proto, load_cqt=False)), device)
    print("Scoring 2017 V2 eval...")
    c_17, y_17 = score_lcnn(lcnn, loader(CQTOnlyDataset(args.cqt_2017, args.protocol_2017, pad_mode=args.pad_mode)), device)
    w_17, y_17_w = score_wavlm(wavlm, loader(CrossDatasetCachedDataset(
        args.cqt_2017, args.wavlm_2017, args.protocol_2017, load_cqt=False)), device)
    assert np.array_equal(y_dev, y_dev_w) and np.array_equal(y_17, y_17_w), "Score/label order mismatch"

    # ── z-normalise each system with its 2019 dev statistics ──
    c_mu, c_sd = c_dev.mean(), c_dev.std() + 1e-8
    w_mu, w_sd = w_dev.mean(), w_dev.std() + 1e-8
    c_dev, c_17 = (c_dev - c_mu) / c_sd, (c_17 - c_mu) / c_sd
    w_dev, w_17 = (w_dev - w_mu) / w_sd, (w_17 - w_mu) / w_sd

    # ── Sweep ────────────────────────────────────────────────
    alphas = np.round(np.arange(0.0, 1.0 + 1e-9, args.step), 4)
    sweep = []
    print(f"\n{'alpha (WavLM weight)':>20} {'2019 Dev EER':>13} {'2017 Eval EER':>14}")
    print("-" * 50)
    for a in alphas:
        r = {"alpha": float(a),
             "eer_2019_dev": eer_pct(a * w_dev + (1 - a) * c_dev, y_dev),
             "eer_2017_eval": eer_pct(a * w_17 + (1 - a) * c_17, y_17)}
        sweep.append(r)
        note = "  (LCNN only)" if a == 0 else "  (WavLM only)" if a == 1 else ""
        print(f"{a:>20.2f} {r['eer_2019_dev']:>12.2f}% {r['eer_2017_eval']:>13.2f}%{note}")

    dev_sel = min(sweep, key=lambda r: (r["eer_2019_dev"], -r["alpha"]))
    oracle = min(sweep, key=lambda r: (r["eer_2017_eval"], -r["alpha"]))
    wavlm_only = sweep[-1]
    corr_17 = float(np.corrcoef(c_17, w_17)[0, 1])
    corr_dev = float(np.corrcoef(c_dev, w_dev)[0, 1])

    print("\n" + "=" * 66)
    print(f" Dev-selected alpha = {dev_sel['alpha']:.2f}: 2019 dev {dev_sel['eer_2019_dev']:.2f}% | "
          f"2017 eval {dev_sel['eer_2017_eval']:.2f}%   (reportable)")
    print(f" Oracle alpha       = {oracle['alpha']:.2f}: 2017 eval {oracle['eer_2017_eval']:.2f}% "
          f"vs WavLM only {wavlm_only['eer_2017_eval']:.2f}%   (diagnostic only)")
    print(f" Score correlation (LCNN vs WavLM): 2019 dev {corr_dev:.3f} | 2017 eval {corr_17:.3f}")
    if oracle["alpha"] < 1.0 and oracle["eer_2017_eval"] < wavlm_only["eer_2017_eval"]:
        print(" -> Some LCNN weight helps on 2017: CQT carries complementary information there.")
    else:
        print(" -> No LCNN weight helps on 2017: CQT scores add nothing beyond WavLM there.")
    print("=" * 66)

    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump({
            "lcnn_ckpt": args.lcnn_ckpt, "wavlm_ckpt": args.wavlm_ckpt, "pad_mode": args.pad_mode,
            "score_correlation": {"2019_dev": round(corr_dev, 4), "2017_eval": round(corr_17, 4)},
            "dev_selected": dev_sel, "oracle_2017": oracle, "sweep": sweep,
        }, f, indent=2)
    print(f"Results saved to {args.out_json}")


if __name__ == "__main__":
    main()
