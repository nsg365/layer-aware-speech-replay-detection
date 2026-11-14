"""
Revision P6, step 1 (server, CPU): silence-matched subsets of 2019 PA train and dev, and same-size random
control subsets. No audio is modified.

Per clip: leading and trailing silence (s), measured exactly as the detectors' trimming would cut it
(librosa.effects.trim, top_db 40, frame 400, hop 160, 16 kHz).
Silence-matched subset: within each environment, clips are binned by (leading, trailing) silence in 0.1 s
bins (values above 1.5 s share the last bin); in every bin, equal numbers of genuine and replayed clips are
kept (all clips of the rarer class, a random sample of the other; seed 0). Both classes then have the same
joint silence distribution within each environment.
Random control subset: the same number of genuine and replayed clips per environment as the matched subset,
drawn at random without regard to silence (seed 0).

Outputs in --out: silence_<split>.tsv (file_id label env lead trail), keep_<split>_{matched,random}.txt,
summary.json (sizes and mean silences per class before and after).

  python revision/p6/silence_subsets.py --pa2019_dir ... --out revision/p6
"""
import os
import sys
import json
import argparse
import collections
from multiprocessing import Pool
import numpy as np
import librosa

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "codebase_wavelm"))
from utils.audio import load_wav
from data.dataset import parse_protocol

SR, TOP_DB, BIN, CAP = 16000, 40, 0.1, 1.5


def silence(path):
    y = load_wav(path)
    if len(y) == 0:
        return 0.0, 0.0
    _, (start, end) = librosa.effects.trim(y, top_db=TOP_DB, frame_length=400, hop_length=160)
    return start / SR, (len(y) - end) / SR


def binned(v):
    return min(int(v / BIN), int(CAP / BIN))


def summarise(rows):
    out = {}
    for lab, name in ((1, "genuine"), (0, "replayed")):
        r = [x for x in rows if x[1] == lab]
        out[name] = {"n": len(r), "mean_lead_s": round(float(np.mean([x[3] for x in r])), 3) if r else None,
                     "mean_trail_s": round(float(np.mean([x[4] for x in r])), 3) if r else None}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pa2019_dir", required=True)
    p.add_argument("--out", default="revision/p6")
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    summary = {}
    for split, proto_name in (("train", "ASVspoof2019.PA.cm.train.trn.txt"), ("dev", "ASVspoof2019.PA.cm.dev.trl.txt")):
        entries = parse_protocol(os.path.join(args.pa2019_dir, "ASVspoof2019_PA_cm_protocols", proto_name))
        audio = os.path.join(args.pa2019_dir, f"ASVspoof2019_PA_{split}", "flac")
        with Pool(args.workers) as pool:
            sil = pool.map(silence, [os.path.join(audio, f"{e.file_id}.flac") for e in entries], chunksize=64)
        rows = [(e.file_id, e.label, e.env_id, s[0], s[1]) for e, s in zip(entries, sil)]
        with open(os.path.join(args.out, f"silence_{split}.tsv"), "w") as f:
            for r in rows:
                f.write(f"{r[0]}\t{r[1]}\t{r[2]}\t{r[3]:.4f}\t{r[4]:.4f}\n")
        rng = np.random.default_rng(0)
        cells = collections.defaultdict(lambda: ([], []))
        for r in rows:
            cells[(r[2], binned(r[3]), binned(r[4]))][r[1]].append(r)
        matched = []
        for key in sorted(cells):
            rep, gen = cells[key]
            n = min(len(gen), len(rep))
            for group in (gen, rep):
                matched += [group[i] for i in sorted(rng.choice(len(group), size=n, replace=False))]
        per_env = collections.Counter((r[2], r[1]) for r in matched)
        by_env = collections.defaultdict(list)
        for r in rows:
            by_env[(r[2], r[1])].append(r)
        random_sub = []
        for key in sorted(per_env):
            group = by_env[key]
            random_sub += [group[i] for i in sorted(rng.choice(len(group), size=per_env[key], replace=False))]
        for name, sub in (("matched", matched), ("random", random_sub)):
            with open(os.path.join(args.out, f"keep_{split}_{name}.txt"), "w") as f:
                f.write("\n".join(r[0] for r in sub) + "\n")
        summary[split] = {"all": summarise(rows), "matched": summarise(matched), "random": summarise(random_sub)}
        print(split, json.dumps(summary[split]), flush=True)
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
