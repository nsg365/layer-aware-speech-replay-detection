"""
Revision P11, step 1 (server, CPU, seconds): a bank of measured headphone responses for RLS.

Source: AutoEq (github.com/jaakkopasanen/AutoEq), oratory1990 over-ear measurements (one measurement rig,
CSV `frequency,raw` in dB from 20 Hz). Used as published ("raw", no target compensation), only to build
filters; the measurements are not redistributed (the bank is written outside the repository).

Excluded before any run (decided 2026-11-15): every model of a playback device in a test corpus, so that no
test device's own measurement is in training: Audio-Technica ATH-AD700X (ReMASC playback device 1) and the
Beyerdynamic DT 770 variants (2017 V2 P05). The AKG K242HD (2017 V2 P26) is not in the source.

Per curve: dB interpolated linearly in log frequency onto a 1 Hz grid 0-8000 Hz (below 20 Hz the 20 Hz value
is held), shifted to 0 dB mean over 300-3400 Hz, limited to [-60, +30] dB, stored as natural log.

  python revision/p11/build_bank.py --autoeq_dir EXT/AutoEq --out EXT/p11_headphones.npz
Writes the bank to --out and a summary (counts, excluded names, AutoEq commit) to revision/p11/bank_summary.json.
"""
import os
import re
import sys
import json
import glob
import argparse
import subprocess
import numpy as np

EXCLUDE = [r"ATH-AD700", r"DT ?770"]
SUBDIR = os.path.join("measurements", "oratory1990", "data", "over-ear")


def load_curve(path):
    rows = [l.strip().split(",") for l in open(path) if l[:1].isdigit()]
    f = np.array([float(r[0]) for r in rows])
    db = np.array([float(r[1]) for r in rows])
    return f, db


def to_grid(f, db):
    grid = np.arange(0, 8001, dtype=float)
    out = np.interp(np.log(np.maximum(grid, f[0])), np.log(f), db)   # holds the end values outside the range
    band = (grid >= 300) & (grid <= 3400)
    out = np.clip(out - out[band].mean(), -60, 30)
    return out / (20 / np.log(10))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--autoeq_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "bank_summary.json"))
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(args.autoeq_dir, SUBDIR, "*.csv")))
    if not files:
        sys.exit(f"no CSVs under {os.path.join(args.autoeq_dir, SUBDIR)}")
    keep, excluded, curves = [], [], []
    for p in files:
        name = os.path.splitext(os.path.basename(p))[0]
        if any(re.search(x, name, re.I) for x in EXCLUDE):
            excluded.append(name)
            continue
        f, db = load_curve(p)
        if len(f) < 50 or f[0] > 50 or f[-1] < 8000:
            excluded.append(f"{name} (incomplete range)")
            continue
        keep.append(name)
        curves.append(to_grid(f, db))
    logmag = np.stack(curves).astype(np.float32)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, logmag=logmag, names=np.array(keep))
    try:
        commit = subprocess.run(["git", "-C", args.autoeq_dir, "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True).stdout.strip()
    except Exception:
        commit = "unknown"
    db = logmag * 20 / np.log(10)
    grid = np.arange(8001)
    summary = {"source": "AutoEq oratory1990 over-ear", "autoeq_commit": commit, "n_files": len(files),
               "n_kept": len(keep), "excluded": excluded, "exclude_patterns": EXCLUDE,
               "median_db_at": {str(fq): round(float(np.median(db[:, fq])), 2) for fq in (50, 100, 200, 1000, 3000, 6000)},
               "bank_file": os.path.abspath(args.out)}
    json.dump(summary, open(args.summary, "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "excluded"}, indent=1))
    print(f"excluded: {excluded}")


if __name__ == "__main__":
    main()
