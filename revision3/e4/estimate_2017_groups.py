"""
Round 3, E4b (server, CPU, minutes): estimated responses of the 2017 V2 Eval playback-device groups of Table 8, with
the estimator of Figure 2 (revision/step1/server_audio_stats.py, clip_stats: trimmed clip, mean log-power spectrum
in dB, n_fft 1024). Cells are (speaker, replay configuration): the mean spectrum of that speaker's replays in that
configuration minus the mean spectrum of the same speaker's genuine clips; a group's response is the mean over its
cells. 2017 V2 genuine clips were not re-recorded, so unlike the ReMASC estimates (where genuine and replay share the
environment and recorder of a cell) these contain the replay room and recorder as well as the playback device.
  python revision3/e4/estimate_2017_groups.py --audio_2017 DIR --protocol FILE
"""
import os
import sys
import json
import argparse
import collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "revision", "step1"))
sys.path.insert(0, os.path.join(ROOT, "codebase_wavelm"))
from server_audio_stats import compute, FREQS

GROUPS = {  # Table 8 (revision2/b1/b1_analysis.py)
    "Studio monitors": "P03 P04 P07 P09 P15 P22 P25", "PC / multimedia speakers": "P12 P14 P17 P19",
    "Laptop, tablet, phone speakers": "P08 P10 P11 P16 P18 P20 P21", "Headphones": "P05 P26",
    "Line output": "P13 P23 P24"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio_2017", required=True)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    rows = [l.split() for l in open(a.protocol) if l.strip()]
    stats = compute([os.path.join(a.audio_2017, r[0]) for r in rows], a.workers)
    gen = collections.defaultdict(list)
    rep = collections.defaultdict(list)
    for r, (_, spec) in zip(rows, stats):
        if r[1] == "genuine":
            gen[r[2]].append(spec)
        else:
            rep[(r[2], r[4], r[5], r[6])].append(spec)          # (speaker, environment, playback, recorder)
    group_of = {c: g for g, codes in GROUPS.items() for c in codes.split()}
    diffs = collections.defaultdict(list)
    for (spk, env, play, rec), specs in rep.items():
        if spk in gen and play in group_of:
            diffs[group_of[play]].append(np.mean(specs, axis=0) - np.mean(gen[spk], axis=0))
    out = {"freqs_hz": [round(float(f), 2) for f in FREQS], "groups": {
        g: {"cells": len(d), "db": [round(float(v), 3) for v in np.mean(d, axis=0)]} for g, d in diffs.items()}}
    json.dump(out, open(os.path.join(HERE, "groups_2017.json"), "w"))
    print({g: v["cells"] for g, v in out["groups"].items()})


if __name__ == "__main__":
    main()
