"""
CQCC-GMM on the train_ecapa.py data (build_splits), the classical replay baseline: CQCC features
(features/cqcc.py, the enhanced ASVspoof 2017 V2 baseline: 19 coefficients + log-energy, deltas and
double deltas, utterance CMVN) of the whole, silence-trimmed utterance, one 512-component
diagonal-covariance GMM per class, and the score is the mean frame log-likelihood ratio
log p(x | genuine) - log p(x | replay).

The GMMs are fitted with EM on the GPU (k-means initialisation, variance floor), which takes minutes
instead of hours. Frames are pooled per class and randomly subsampled to --max_frames per class.

Two modes:
  fit    (default) extract the training CQCCs once and fit one GMM pair per --seeds value (the seed
         sets the frame subsample and the initialisation); saves <save_dir>/<run>_gmm.pt
  score  --score --gmms a_gmm.pt b_gmm.pt ...: extract each test clip's CQCCs once and score it with
         every GMM pair; writes <scores_dir>/<run>__<test>.txt and the EERs to --out_json

  python train_gmm.py --train_on 2017v2 <data args> --seeds 0,1,2
  python train_gmm.py --score --gmms outputs/checkpoints/*_gmm.pt --audio_2017 ... --remasc_dir ... \
      --pa2019_dir ... --pa2021_dir ...
"""
import os
import json
import argparse
from multiprocessing import Pool
import numpy as np
import librosa
import torch
from tqdm import tqdm

from train_ecapa import get_device, add_data_args, build_splits, remasc_filter_tag, remasc_items, MIN_TRIMMED
from eval_cross_dataset import parse_2017_protocol
from data.dataset import parse_protocol
from utils.audio import load_wav
from features.cqcc import extract_cqcc
from eval import evaluate_eer

_TRIM_DB = 0


def _init_worker(trim_db):
    global _TRIM_DB
    _TRIM_DB = trim_db
    torch.set_num_threads(1)


def cqcc_of(path):
    """CQCC (frames, 60) of one clip, trimmed like WaveformDataset; None if unreadable."""
    try:
        y = load_wav(path)
    except Exception:
        return None
    if len(y) == 0:
        return None
    if _TRIM_DB > 0:
        trimmed, _ = librosa.effects.trim(y, top_db=_TRIM_DB, frame_length=400, hop_length=160)
        if len(trimmed) >= MIN_TRIMMED:
            y = trimmed
    return extract_cqcc(y).astype(np.float32)


def features(audio_dir, items, ext, trim_db, workers, desc):
    """Generator of (index, CQCC) in item order."""
    paths = [os.path.join(audio_dir, f"{it[0]}.{ext}") for it in items]
    with Pool(workers, initializer=_init_worker, initargs=(trim_db,)) as pool:
        for i, feat in enumerate(tqdm(pool.imap(cqcc_of, paths, chunksize=16), total=len(paths), desc=desc)):
            yield i, feat


class DiagGMM:
    """Diagonal-covariance GMM fitted by EM in torch (float32 on the GPU)."""
    def __init__(self, n_components=512, n_iter=100, kmeans_iter=10, var_floor=1e-3, seed=0, device="cpu"):
        self.k, self.n_iter, self.kmeans_iter = n_components, n_iter, kmeans_iter
        self.var_floor, self.seed, self.device = var_floor, seed, device

    def _log_prob_components(self, x):
        # log w_k + log N(x | mu_k, diag var_k), shape (N, K)
        prec = 1.0 / self.var
        const = -0.5 * (x.shape[1] * np.log(2 * np.pi) + torch.log(self.var).sum(1))
        quad = (x ** 2) @ prec.T - 2 * x @ (self.mu * prec).T + (self.mu ** 2 * prec).sum(1)
        return torch.log(self.w) + const - 0.5 * quad

    def fit(self, x, chunk=200000):
        g = torch.Generator(device="cpu").manual_seed(self.seed)
        x = x.to(self.device)
        n = x.shape[0]
        self.mu = x[torch.randperm(n, generator=g)[:self.k].to(self.device)].clone()
        for _ in range(self.kmeans_iter):
            assign = torch.cat([torch.cdist(x[i:i + chunk], self.mu).argmin(1) for i in range(0, n, chunk)])
            counts = torch.bincount(assign, minlength=self.k).float()
            sums = torch.zeros_like(self.mu).index_add_(0, assign, x)
            empty = counts == 0
            self.mu = torch.where(empty[:, None], self.mu, sums / counts.clamp(min=1)[:, None])
        global_var = x.var(0)
        self.var = global_var.expand(self.k, -1).clone()
        self.w = torch.full((self.k,), 1.0 / self.k, device=self.device)
        floor = self.var_floor * global_var
        prev = -np.inf
        for it in range(self.n_iter):
            nk = torch.zeros(self.k, device=self.device)
            s1 = torch.zeros_like(self.mu)
            s2 = torch.zeros_like(self.mu)
            ll = 0.0
            for i in range(0, n, chunk):
                xc = x[i:i + chunk]
                lp = self._log_prob_components(xc)
                norm = torch.logsumexp(lp, 1, keepdim=True)
                ll += norm.sum().item()
                r = torch.exp(lp - norm)
                nk += r.sum(0)
                s1 += r.T @ xc
                s2 += r.T @ (xc ** 2)
            nk = nk.clamp(min=1e-6)
            self.w = nk / n
            self.mu = s1 / nk[:, None]
            self.var = torch.maximum(s2 / nk[:, None] - self.mu ** 2, floor)
            ll /= n
            if ll - prev < 1e-4:
                break
            prev = ll
        self.avg_ll, self.iterations = ll, it + 1
        return self

    def frame_log_likelihood(self, x):
        return torch.logsumexp(self._log_prob_components(x.to(self.device)), 1)

    def state(self):
        return {"w": self.w.cpu(), "mu": self.mu.cpu(), "var": self.var.cpu()}

    @classmethod
    def from_state(cls, st, device):
        g = cls(n_components=len(st["w"]), device=device)
        g.w, g.mu, g.var = st["w"].to(device), st["mu"].to(device), st["var"].to(device)
        return g


def fit(args, parser):
    device = get_device()
    seeds = [int(x) for x in args.seeds.split(",")]
    if args.remasc_per_class and len(seeds) > 1:
        parser.error("--remasc_per_class draws a different sample per seed (as train_ecapa.py does): give one seed")
    args.seed = seeds[0]  # build_splits seeds the --remasc_per_class sample with it
    remasc_filter, abl_tag = remasc_filter_tag(args, parser.error)
    s = build_splits(args, parser.error, remasc_filter)
    data_tag = {"2019pa": "", "2017v2": "train2017_", "remasc": "trainremasc_"}[args.train_on]
    trim_tag = f"_trim{args.trim_db:g}" if args.trim_db > 0 else ""
    base = f"{data_tag}cqccgmm{trim_tag}{abl_tag}"
    items = s["train_items"]
    print(f"Run: {base} | train_on: {args.train_on} | {len(items)} training clips | device: {device}")

    # Pool frames per class, keeping at most a few times the per-clip share of --max_frames per clip
    n_class = {c: sum(it[1] == c for it in items) for c in (0, 1)}
    per_clip = {c: max(1, int(np.ceil(3 * args.max_frames / max(n_class[c], 1)))) for c in (0, 1)}
    rng = np.random.default_rng(1234)
    frames = {0: [], 1: []}
    for i, feat in features(s["train_audio"], items, s["train_ext"], args.trim_db, args.num_workers, "train CQCC"):
        if feat is None:
            continue
        c = items[i][1]
        if len(feat) > per_clip[c]:
            feat = feat[np.sort(rng.choice(len(feat), per_clip[c], replace=False))]
        frames[c].append(feat)
    frames = {c: np.concatenate(v) for c, v in frames.items()}
    print(f"Frames pooled: genuine {len(frames[1])}, replay {len(frames[0])}")

    os.makedirs(args.save_dir, exist_ok=True)
    for seed in seeds:
        run = base + (f"_seed{seed}" if seed else "")
        r = np.random.default_rng(seed)
        state = {}
        for c, name in ((1, "genuine"), (0, "replay")):
            x = frames[c]
            if len(x) > args.max_frames:
                x = x[r.choice(len(x), args.max_frames, replace=False)]
            gmm = DiagGMM(args.components, args.em_iter, seed=seed, device=device).fit(torch.from_numpy(x))
            print(f"  {run} {name}: {len(x)} frames, {gmm.iterations} EM iterations, avg log-lik {gmm.avg_ll:.3f}")
            state[name] = gmm.state()
        path = os.path.join(args.save_dir, f"{run}_gmm.pt")
        torch.save({"gmm": state, "run": run, "train_on": args.train_on, "trim_db": args.trim_db, "seed": seed,
                    "remasc_per_class": args.remasc_per_class, "n_train": len(items),
                    "max_frames": args.max_frames, "components": args.components}, path)
        print(f"  saved {path}", flush=True)


def score(args, parser):
    device = get_device()
    models = []
    for path in args.gmms:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        models.append((ck, DiagGMM.from_state(ck["gmm"]["genuine"], device),
                       DiagGMM.from_state(ck["gmm"]["replay"], device)))
    trims = {ck["trim_db"] for ck, *_ in models}
    if len(trims) != 1:
        parser.error(f"all GMMs must use the same trimming, got {trims}")
    trim_db = trims.pop()

    tests = []
    if args.audio_2017 and args.protocol_2017:
        tests.append(("2017_eval", args.audio_2017, parse_2017_protocol(args.protocol_2017), "wav"))
    if args.remasc_dir:
        tests.append(("remasc_eval", os.path.join(args.remasc_dir, "eval", "wav"), remasc_items(args.remasc_dir, "eval"), "wav"))
    if args.pa2019_dir:
        proto = os.path.join(args.pa2019_dir, "ASVspoof2019_PA_cm_protocols", "ASVspoof2019.PA.cm.dev.trl.txt")
        tests.append(("2019_dev", os.path.join(args.pa2019_dir, "ASVspoof2019_PA_dev", "flac"),
                      [(e.file_id, e.label) for e in parse_protocol(proto)], "flac"))
    if args.pa2021_dir:
        from eval_ecapa import pa2021_audio_dir, pa2021_items
        for spec in ("hidden:trim", "hidden:notrim"):
            tests.append((f"2021pa_{spec.replace(':', '_')}", pa2021_audio_dir(args.pa2021_dir),
                          pa2021_items(args.pa2021_dir, spec), "flac"))

    results = {}
    if os.path.exists(args.out_json):
        with open(args.out_json) as f:
            results = json.load(f)
    os.makedirs(args.scores_dir, exist_ok=True)
    for key, audio, items, ext in tests:
        scores = np.zeros((len(models), len(items)), dtype=np.float32)
        with torch.no_grad():
            for i, feat in features(audio, items, ext, trim_db, args.num_workers, key):
                if feat is None:  # unreadable clip: no evidence either way
                    continue
                x = torch.from_numpy(feat).to(device)
                for m, (_, g_gen, g_rep) in enumerate(models):
                    scores[m, i] = (g_gen.frame_log_likelihood(x) - g_rep.frame_log_likelihood(x)).mean().item()
        labels = np.array([it[1] for it in items])
        for m, (ck, *_) in enumerate(models):
            run = ck["run"]
            with open(os.path.join(args.scores_dir, f"{run}__{key}.txt"), "w") as f:
                for (file_id, *_), lab, sc in zip(items, labels, scores[m]):
                    f.write(f"{file_id} {int(lab)} {sc:.6f}\n")
            entry = results.setdefault(run, {"model": "cqccgmm", "train_on": ck["train_on"], "trim_db": ck["trim_db"],
                                             "seed": ck["seed"], "n_train": ck["n_train"],
                                             "remasc_per_class": ck["remasc_per_class"],
                                             "max_frames": ck["max_frames"], "components": ck["components"],
                                             "scores": "mean frame LLR"})
            entry[f"eer_{key}"] = round(evaluate_eer(scores[m], labels)[0] * 100.0, 2)
            print(f"  {run:<40} {key}: EER {entry[f'eer_{key}']:.2f}%", flush=True)
        with open(args.out_json, "w") as f:
            json.dump(results, f, indent=2)
    print(f"Results saved to {args.out_json}")


def main():
    parser = argparse.ArgumentParser(description="CQCC-GMM on the train_ecapa.py data")
    parser.add_argument("--score", action="store_true", help="Score test sets with --gmms instead of fitting")
    parser.add_argument("--gmms", nargs="+", default=[])
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--components", type=int, default=512)
    parser.add_argument("--em_iter", type=int, default=100)
    parser.add_argument("--max_frames", type=int, default=500000, help="Training frames per class")
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--save_dir", default="outputs/checkpoints")
    parser.add_argument("--scores_dir", default="outputs/cm_scores_logit")
    parser.add_argument("--out_json", default="outputs/baselines.json")
    # score mode test sets (fit mode takes the add_data_args set)
    parser.add_argument("--pa2019_dir", default=None)
    parser.add_argument("--pa2021_dir", default=None)
    args, rest = parser.parse_known_args()
    if args.score:
        sp = argparse.ArgumentParser()
        sp.add_argument("--audio_2017")
        sp.add_argument("--protocol_2017")
        sp.add_argument("--remasc_dir")
        sp.parse_args(rest, namespace=args)
        if not args.gmms:
            parser.error("--score needs --gmms")
        score(args, parser)
    else:
        add_data_args(parser)
        args = parser.parse_args()
        fit(args, parser)


if __name__ == "__main__":
    main()
