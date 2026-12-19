"""
Round 2, B5: magnitude responses of 50 random RLS loudspeakers (generator seed 0), the estimated ReMASC playback-
device responses (revision/step1/server/audio_stats.json; replay-minus-genuine long-term spectra, so device plus
room and second microphone), and the bass cut-off ranges of the small- (250-600 Hz) and large-loudspeaker
(40-120 Hz) variants and of the default (80-500 Hz) marked. Every curve is shifted to 0 dB mean over 300-3400 Hz.
  btp7thSem/bin/python revision2/b5/rls_responses_ranges.py   (writes revision2/b5/rls_responses_ranges.{pdf,png})
"""
import os
import sys
import json
import math
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "codebase_wavelm"))
from augment.rls import sample_loudspeakers, log_magnitude

OUT = os.path.dirname(os.path.abspath(__file__))
N_FFT, SR = 4096, 16000
NAMES = {"1": "ATH-AD700X headphones", "2": "iPod Touch", "3": "Sony SRS-X11", "4": "Sony SRS-X5", "5": "Vehicle speaker"}
COLORS = {"1": "#1b6ca8", "2": "#d1495b", "3": "#2e8b57", "4": "#e09f3e", "5": "#7b4fa0"}
RANGES = [("large-loudspeaker variant 40–120 Hz", 40, 120, "#2e8b57"), ("default 80–500 Hz", 80, 500, "#9a9a9a"),
          ("small-loudspeaker variant 250–600 Hz", 250, 600, "#d1495b")]


def normalise(f, db):
    band = (f >= 300) & (f <= 3400)
    return db - db[..., band].mean(axis=-1, keepdims=True)


def main():
    f = np.fft.rfftfreq(N_FFT, 1 / SR)
    db = normalise(f, (20 / math.log(10)) * log_magnitude(sample_loudspeakers(50, torch.Generator().manual_seed(0)), N_FFT).numpy())
    plt.rcParams.update({"font.size": 8})  # drawn at print size (one column, 3.4 in)
    fig, ax = plt.subplots(figsize=(3.4, 2.75))
    keep = f >= 30
    for i, curve in enumerate(db):
        ax.plot(f[keep], curve[keep], color="#9a9a9a", lw=0.5, alpha=0.55, label="RLS (50 random)" if i == 0 else None)
    short = {"large-loudspeaker variant 40–120 Hz": "large: 40–120 Hz", "default 80–500 Hz": "default: 80–500 Hz"}
    for y0, (lab, lo, hi, c) in zip((-41, -33, -25), RANGES):
        c = "#4a4a48"  # neutral: the device colours belong to the ReMASC curves
        ax.plot([lo, hi], [y0, y0], color=c, lw=2.5, solid_capstyle="butt")
        ax.text(hi * 1.08, y0, "bass cut-off, " + short.get(lab, lab.replace("small-loudspeaker variant ", "small: ")).split(": ")[0], fontsize=7, va="center", color=c)
    est = os.path.join(ROOT, "revision", "step1", "server", "audio_stats.json")
    r = json.load(open(est))["remasc_device_response_estimates"]
    fe = np.array(r["freqs_hz"])
    for d, v in sorted(r["devices"].items()):
        ke = fe >= 30
        ax.plot(fe[ke], normalise(fe, np.array(v["db"]))[ke], color=COLORS[d], lw=1.4, label=NAMES[d])
    g17 = os.path.join(ROOT, "revision3", "e4", "groups_2017.json")  # 2017 V2 Eval group estimates (round 3, E4)
    if os.path.exists(g17):
        g = json.load(open(g17)); fg = np.array(g["freqs_hz"]); kg = fg >= 30
        ax.plot(fg[kg], normalise(fg, np.array(g["groups"]["Headphones"]["db"]))[kg], color="black", lw=1.2, ls="--",
                label="2017 V2 headphone group")
    ax.set_xscale("log"); ax.set_xlim(30, 8000); ax.set_ylim(-45, 20); ax.set_yticks([-40, -20, 0, 20])
    ax.set_xticks([50, 100, 200, 500, 1000, 2000, 5000]); ax.set_xticklabels(["50", "100", "200", "500", "1k", "2k", "5k"])
    ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Magnitude (dB)")
    ax.grid(True, which="both", color="#e5e5e5", lw=0.5)
    ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.3), ncol=2, columnspacing=0.8, handlelength=1.5)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"rls_responses_ranges.{ext}"), dpi=200, bbox_inches="tight", pad_inches=0.02)
    print("saved revision2/b5/rls_responses_ranges.{pdf,png}")


if __name__ == "__main__":
    main()
