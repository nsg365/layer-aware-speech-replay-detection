"""
Revision P10 (server GPU, ~15-25 min, inference only): what each WavLM-Base+ layer encodes about the
simulated loudspeaker.

Clips: every bona fide clip of 2019 PA Dev (held-out, never a test set), preprocessed as in training
(40 dB trim, first 4 s, repeat padding). Each clip is used three times:
  genuine   the clip as it is (control: the loudspeaker parameters of its replay must NOT be predictable)
  nohop     RLS pseudo-replay, non-linearity + linear response only, a new loudspeaker per clip
  full      the same loudspeaker, plus the second hop (synthetic room, microphone, noise) as in training
Generator seed 777 (no training run and no other revision script uses it).

Features: mean and standard deviation over time of hidden states 0-12 (1,536 per layer).
Probes (5-fold cross-validation by clip; genuine and its replays share a fold):
  regression   ridge (sklearn RidgeCV, inner GCV over alphas) from one layer's features to
               - the loudspeaker's log-magnitude response in 24 log-spaced bands 50 Hz - 8 kHz,
               - scalar parameters: log bass cut-off, bass order, treble cut-off, log non-linear gain,
                 polynomial coefficients, soft/poly flag, number of peaks, sum |peak gain|;
               reported as held-out R2, for nohop, full and genuine (control) features
  detection    logistic regression genuine vs full replay per layer, held-out accuracy and EER
Outputs in --out: probe.json, probe.md, targets.csv (per-clip parameters), r2_bands.png (layer x band).

  python revision/p10/probe_layers.py --pa2019_dir ... --out revision/p10
"""
import os
import sys
import json
import math
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "codebase_wavelm"))
from data.dataset import parse_protocol
from train_ecapa import WaveformDataset, extract, get_device
from models.ecapa import WavLMEarlyLayers
from augment.rls import (sample_loudspeakers, apply_nonlinearity, apply_response, apply_channel,
                         _match_rms, log_magnitude, SR)

PROBE_SEED = 777
N_LAYERS = 13
N_FFT = 16384  # about 1 Hz resolution, so the narrow low bands contain bins
BANDS = np.geomspace(50, 8000, 25)  # 24 bands
VERSIONS = ("genuine", "nohop", "full")
SCALARS = ("log_hp_fc", "hp_order", "lp_fc", "log_nl_g", "nl_soft", "nl_a2", "nl_a3", "n_peaks", "sum_abs_pk_gain")


def band_means(params):
    """Mean natural-log magnitude of each loudspeaker in each band: (B, 24)."""
    f = np.linspace(0, SR / 2, N_FFT // 2 + 1)
    lm = log_magnitude(params, N_FFT).cpu().numpy()
    return np.stack([lm[:, (f >= lo) & (f < hi)].mean(axis=1) for lo, hi in zip(BANDS[:-1], BANDS[1:])], axis=1)


def scalars(params):
    p = {k: v.cpu().numpy() for k, v in params.items()}
    active = p["pk_gain"] != 0
    return np.stack([np.log(p["hp_fc"]), p["hp_order"], p["lp_fc"], np.log(p["nl_g"]), p["nl_soft"].astype(float),
                     p["nl_a2"], p["nl_a3"], active.sum(axis=1).astype(float), np.abs(p["pk_gain"]).sum(axis=1)], axis=1)


def pool(h):
    """(B, L, T, D) -> (B, L, 2D) mean and std over time."""
    return torch.cat([h.mean(dim=2), h.std(dim=2)], dim=2)


def eer(scores, labels):
    order = np.argsort(scores)
    y = labels[order]
    fnr = np.cumsum(y == 1) / max((y == 1).sum(), 1)       # positives below the threshold
    fpr = 1 - np.cumsum(y == 0) / max((y == 0).sum(), 1)   # negatives at or above it
    i = np.argmin(np.abs(fnr - fpr))
    return 50.0 * (fnr[i] + fpr[i])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pa2019_dir", required=True)
    ap.add_argument("--out", default="revision/p10")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--report_only", action="store_true", help="rewrite probe.md / r2_bands.png from probe.json")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.report_only:
        write_report({k: ({int(l) if l.isdigit() else l: v for l, v in d.items()} if k == "detection" else d)
                      for k, d in json.load(open(os.path.join(args.out, "probe.json"))).items()}, args)
        return
    device = get_device()
    proto = os.path.join(args.pa2019_dir, "ASVspoof2019_PA_cm_protocols", "ASVspoof2019.PA.cm.dev.trl.txt")
    genuine = [e.file_id for e in parse_protocol(proto) if e.label == 1]
    audio = os.path.join(args.pa2019_dir, "ASVspoof2019_PA_dev", "flac")
    print(f"P10 | {len(genuine)} genuine 2019 PA Dev clips | generator seed {PROBE_SEED} | layers 0-{N_LAYERS - 1}")

    extractor = WavLMEarlyLayers(list(range(N_LAYERS))).to(device)
    gen = torch.Generator(device=device)
    gen.manual_seed(PROBE_SEED)
    ds = WaveformDataset(audio, [(f, 1, -1) for f in genuine], "flac", 64000, random_crop=False, trim_db=40)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    feats = {v: [] for v in VERSIONS}
    bands, scal = [], []
    with torch.no_grad():
        for wav, _, _ in tqdm(loader, desc="extract"):
            x = wav.to(device).float()
            params = sample_loudspeakers(x.shape[0], gen, device)
            y = apply_response(apply_nonlinearity(x, params, gen), params)   # order as in RLS.pseudo_replay
            nohop = _match_rms(y, x)
            full = _match_rms(apply_channel(y, gen), x)
            for v, w in (("genuine", x), ("nohop", nohop), ("full", full)):
                feats[v].append(pool(extract(extractor, w, device)).half().cpu())
            bands.append(band_means(params))
            scal.append(scalars(params))
    feats = {v: torch.cat(t).float().numpy() for v, t in feats.items()}   # (N, 13, 1536)
    Y_bands, Y_scal = np.concatenate(bands), np.concatenate(scal)
    n = len(genuine)
    with open(os.path.join(args.out, "targets.csv"), "w") as f:
        f.write("file_id," + ",".join(SCALARS) + "," + ",".join(f"band_{lo:.0f}" for lo in BANDS[:-1]) + "\n")
        for i in range(n):
            f.write(genuine[i] + "," + ",".join(f"{v:.5f}" for v in Y_scal[i]) + "," + ",".join(f"{v:.5f}" for v in Y_bands[i]) + "\n")

    folds = list(KFold(args.folds, shuffle=True, random_state=PROBE_SEED).split(np.arange(n)))
    alphas = np.logspace(-1, 5, 13)
    out = {"meta": {"n_clips": n, "seed": PROBE_SEED, "folds": args.folds, "features": "mean+std over time",
                    "band_edges_hz": [round(float(b), 1) for b in BANDS], "scalars": list(SCALARS)},
           "r2_bands": {}, "r2_scalars": {}, "detection": {}}
    Y_all = np.concatenate([Y_bands, Y_scal], axis=1)
    for v in VERSIONS:
        out["r2_bands"][v], out["r2_scalars"][v] = [], []
        for layer in tqdm(range(N_LAYERS), desc=f"ridge {v}"):
            X = feats[v][:, layer]
            pred = np.zeros_like(Y_all)
            for tr, te in folds:
                m = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
                m.fit(X[tr], Y_all[tr])
                pred[te] = m.predict(X[te])
            r2 = 1 - ((pred - Y_all) ** 2).sum(axis=0) / ((Y_all - Y_all.mean(axis=0)) ** 2).sum(axis=0)
            out["r2_bands"][v].append([round(float(r), 4) for r in r2[:len(BANDS) - 1]])
            out["r2_scalars"][v].append({s: round(float(r), 4) for s, r in zip(SCALARS, r2[len(BANDS) - 1:])})
    # detection probe: genuine vs full replay, the clip and its replay always in the same fold
    for layer in tqdm(range(N_LAYERS), desc="logistic"):
        X = np.concatenate([feats["genuine"][:, layer], feats["full"][:, layer]])
        y = np.r_[np.ones(n), np.zeros(n)]
        s = np.zeros(2 * n)
        for tr, te in folds:
            tr2, te2 = np.r_[tr, tr + n], np.r_[te, te + n]
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
            m.fit(X[tr2], y[tr2])
            s[te2] = m.decision_function(X[te2])
        out["detection"][layer] = {"accuracy": round(float(((s > 0) == (y == 1)).mean() * 100), 2),
                                   "eer": round(float(eer(s, y)), 2)}
    json.dump(out, open(os.path.join(args.out, "probe.json"), "w"), indent=1)
    write_report(out, args)


def write_report(out, args):
    n = out["meta"]["n_clips"]
    with open(os.path.join(args.out, "probe.md"), "w") as f:
        f.write(f"# P10: linear probes of WavLM-Base+ layers for the RLS loudspeaker ({n} clips, {args.folds}-fold)\n\n")
        f.write("## Held-out R2, scalar parameters (features of the pseudo-replay without / with second hop; genuine = control)\n\n")
        f.write("| Layer | " + " | ".join(f"{s} nohop/full/gen" for s in SCALARS) + " |\n|---|" + "---|" * len(SCALARS) + "\n")
        for layer in range(N_LAYERS):
            cells = [f"{out['r2_scalars']['nohop'][layer][s]:.2f} / {out['r2_scalars']['full'][layer][s]:.2f} / "
                     f"{out['r2_scalars']['genuine'][layer][s]:.2f}" for s in SCALARS]
            f.write(f"| {layer} | " + " | ".join(cells) + " |\n")
        f.write("\n## Held-out R2 of the band log-magnitude, mean over bands below 300 Hz / 300-3400 Hz / above 3400 Hz\n\n")
        f.write("| Layer | nohop | full | genuine |\n|---|---|---|---|\n")
        lo = BANDS[:-1]
        groups = [(lo < 300), (lo >= 300) & (lo < 3400), (lo >= 3400)]
        for layer in range(N_LAYERS):
            cells = []
            for v in ("nohop", "full", "genuine"):   # the header's order
                r = np.array(out["r2_bands"][v][layer])
                cells.append(" / ".join(f"{r[g].mean():.2f}" for g in groups))
            f.write(f"| {layer} | " + " | ".join(cells) + " |\n")
        f.write("\n## Detection probe, genuine vs full pseudo-replay\n\n| Layer | Accuracy % | EER % |\n|---|---|---|\n")
        for layer in range(N_LAYERS):
            d = out["detection"][layer]
            f.write(f"| {layer} | {d['accuracy']:.2f} | {d['eer']:.2f} |\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
        for ax, v in zip(axes, ("nohop", "full")):
            im = ax.imshow(np.array(out["r2_bands"][v]), aspect="auto", origin="lower", vmin=0, vmax=1, cmap="viridis")
            ax.set_xticks(range(0, 24, 4))
            ax.set_xticklabels([f"{b:.0f}" for b in BANDS[:-1:4]])
            ax.set_xlabel("Band (Hz)")
            ax.set_title(f"R² of loudspeaker response, {v}")
        axes[0].set_ylabel("WavLM layer")
        fig.colorbar(im, ax=axes, fraction=0.03)
        fig.savefig(os.path.join(args.out, "r2_bands.png"), dpi=200, bbox_inches="tight")
    except Exception as e:  # the figure is a convenience; the numbers are in probe.json
        print(f"figure skipped: {e}")
    print(open(os.path.join(args.out, "probe.md")).read())


if __name__ == "__main__":
    main()
