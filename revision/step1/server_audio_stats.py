"""
Step 1e and 1g (audio needed, so on the lab server; CPU only, a few minutes).

1e  Trivial baselines: per clip, the share of energy below 200 Hz, below 300 Hz and above 4 kHz (dB
    relative to the clip's total energy), computed on the same 40 dB-trimmed audio the detectors see. The
    score's sign (does more of this energy mean genuine or replay?) is chosen on a development set only:
    2017 V2 Dev for 2017 V2 Eval, the 8 held-out ReMASC Core speakers for ReMASC Eval. EER on dev and test.
1g  Estimated ReMASC playback-device responses, from the 32 ReMASC Core *training* speakers only: within
    each (environment, recorder) cell, mean log-power spectrum of the replays through device d minus that of
    the genuine clips, averaged over the cells that have both. This is the device response plus the room
    and second-microphone differences between replay and genuine recordings; it is an estimate, not a
    measurement.

  python revision/step1/server_audio_stats.py --remasc_dir ... --dir_2017 ... --proto_dir ... --out revision/step1/server
"""
import os
import sys
import json
import argparse
import collections
from multiprocessing import Pool
import numpy as np
import librosa

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                "codebase_wavelm"))
from utils.audio import load_wav
from train_ecapa import (MIN_TRIMMED, remasc_rows, remasc_core_speakers, REMASC_GENUINE, REMASC_ENV,
                         REMASC_PLAYBACK, REMASC_RECORDER)
from sasv_eval import eer_threshold

SR, N_FFT, HOP, TRIM_DB = 16000, 1024, 256, 40
FREQS = np.fft.rfftfreq(N_FFT, 1 / SR)
BANDS = {"below_200Hz": FREQS < 200, "below_300Hz": FREQS < 300, "above_4kHz": FREQS > 4000}


def clip_stats(path):
    """(band energy shares in dB, mean log-power spectrum in dB) of one trimmed clip."""
    y = load_wav(path)
    t, _ = librosa.effects.trim(y, top_db=TRIM_DB, frame_length=400, hop_length=160)
    if len(t) >= MIN_TRIMMED:
        y = t
    p = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP)) ** 2      # (F, T)
    total = p.sum() + 1e-12
    shares = {k: float(10 * np.log10(p[m].sum() / total + 1e-12)) for k, m in BANDS.items()}
    return shares, 10 * np.log10(p.mean(axis=1) + 1e-12)


def compute(paths, workers):
    with Pool(workers) as pool:
        return pool.map(clip_stats, paths, chunksize=32)


def baseline(dev, test):
    """dev/test: lists of (label, shares). Sign from dev; EER (%) on dev and test for each band."""
    out = {}
    for band in BANDS:
        d = np.array([s[band] for _, s in dev]); dl = np.array([l for l, _ in dev])
        t = np.array([s[band] for _, s in test]); tl = np.array([l for l, _ in test])
        eer = lambda x, l: eer_threshold(x[l == 1], x[l == 0])[0]
        sign = 1 if eer(d, dl) <= eer(-d, dl) else -1
        out[band] = {"sign_from_dev": "higher share = genuine" if sign == 1 else "higher share = replay",
                     "eer_dev": round(float(eer(sign * d, dl)), 2), "eer_test": round(float(eer(sign * t, tl)), 2)}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--remasc_dir", required=True)
    p.add_argument("--dir_2017", required=True, help="folder with ASVspoof2017_V2_dev and ASVspoof2017_V2_eval")
    p.add_argument("--proto_dir", required=True)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--out", default="revision/step1/server")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    result = {"bands": list(BANDS), "trim_db": TRIM_DB, "n_fft": N_FFT}

    # 2017 V2: Dev (sign) and Eval (test)
    sets = {}
    for split in ("dev", "eval"):
        proto = os.path.join(args.proto_dir, f"ASVspoof2017_V2_{split}.{'trl' if split != 'train' else 'trn'}.txt")
        rows = [l.split() for l in open(proto)]
        paths = [os.path.join(args.dir_2017, f"ASVspoof2017_V2_{split}", r[0]) for r in rows]
        stats = compute(paths, args.workers)
        sets[split] = [(1 if r[1] == "genuine" else 0, s) for r, (s, _) in zip(rows, stats)]
        print(f"2017 {split}: {len(rows)} clips", flush=True)
    result["2017"] = baseline(sets["dev"], sets["eval"])

    # ReMASC: held-out Core speakers (sign), Eval (test), Core training speakers (device responses)
    train_spk, dev_spk = remasc_core_speakers(args.remasc_dir)
    core = remasc_rows(args.remasc_dir, "core")
    ev = remasc_rows(args.remasc_dir, "eval")
    wav = lambda subset, r: os.path.join(args.remasc_dir, subset, "wav", f"{r[0]}.wav")
    core_stats = compute([wav("core", r) for r in core], args.workers)
    ev_stats = compute([wav("eval", r) for r in ev], args.workers)
    lab = lambda r: 1 if int(r[1]) == REMASC_GENUINE else 0
    dev = [(lab(r), s) for r, (s, _) in zip(core, core_stats) if int(r[2]) in dev_spk]
    test = [(lab(r), s) for r, (s, _) in zip(ev, ev_stats)]
    result["remasc"] = baseline(dev, test)
    test_no_tts = [(lab(r), s) for r, (s, _) in zip(ev, ev_stats) if r[2] != "0"]
    result["remasc_without_tts"] = baseline(dev, test_no_tts)
    print(f"ReMASC: {len(core)} Core clips ({len(dev)} held-out speakers), {len(ev)} Eval clips", flush=True)

    cells = collections.defaultdict(lambda: collections.defaultdict(list))
    for r, (_, spec) in zip(core, core_stats):
        if int(r[2]) in train_spk:
            key = "genuine" if lab(r) else r[REMASC_PLAYBACK]
            cells[(r[REMASC_ENV], r[REMASC_RECORDER])][key].append(spec)
    responses = {}
    for dev_id in sorted({k for c in cells.values() for k in c if k != "genuine"}):
        diffs = [np.mean(c[dev_id], axis=0) - np.mean(c["genuine"], axis=0)
                 for c in cells.values() if dev_id in c and "genuine" in c]
        if diffs:
            responses[dev_id] = {"cells": len(diffs), "db": [round(float(v), 3) for v in np.mean(diffs, axis=0)]}
    result["remasc_device_response_estimates"] = {"freqs_hz": [round(float(f), 2) for f in FREQS],
                                                  "devices": responses}
    with open(os.path.join(args.out, "audio_stats.json"), "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps({k: v for k, v in result.items() if k != "remasc_device_response_estimates"}, indent=1))
    print(f"Device responses estimated for playback ids {sorted(responses)}; saved {args.out}/audio_stats.json")


if __name__ == "__main__":
    main()
