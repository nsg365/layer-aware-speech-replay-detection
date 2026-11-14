"""
Step 1g: magnitude responses of 50 random RLS loudspeakers (linear part, generator seed 0), with the
estimated ReMASC playback-device responses overlaid when revision/step1/server/audio_stats.json exists.
Every curve is shifted to 0 dB mean over 300-3400 Hz, so only the shapes are compared. No measured
loudspeaker responses are available in this project; the ReMASC curves are replay-minus-genuine
long-term spectra (see server_audio_stats.py), i.e. device plus room/microphone differences.

  btp7thSem/bin/python revision/step1/rls_response_figure.py   (writes revision/step1/rls_responses.{pdf,png})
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

OUT = os.path.join(ROOT, "revision", "step1")
N_FFT, SR = 1024, 16000
NAMES = {"1": "ATH-AD700X headphones", "2": "iPod Touch", "3": "Sony SRS-X11", "4": "Sony SRS-X5",
         "5": "Vehicle speaker"}
COLORS = {"1": "#1b6ca8", "2": "#d1495b", "3": "#2e8b57", "4": "#e09f3e", "5": "#7b4fa0"}


def normalise(f, db):
    band = (f >= 300) & (f <= 3400)
    return db - db[..., band].mean(axis=-1, keepdims=True)


def main():
    gen = torch.Generator().manual_seed(0)
    f = np.fft.rfftfreq(N_FFT, 1 / SR)
    db = (20 / math.log(10)) * log_magnitude(sample_loudspeakers(50, gen), N_FFT).numpy()
    db = normalise(f, db)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    keep = f >= 50
    for i, curve in enumerate(db):
        ax.plot(f[keep], curve[keep], color="#9a9a9a", lw=0.7, alpha=0.6, label="RLS loudspeakers (50)" if i == 0 else None)
    est = os.path.join(OUT, "server", "audio_stats.json")
    if os.path.exists(est):
        r = json.load(open(est))["remasc_device_response_estimates"]
        fe = np.array(r["freqs_hz"])
        for d, v in sorted(r["devices"].items()):
            ke = fe >= 50
            ax.plot(fe[ke], normalise(fe, np.array(v["db"]))[ke], color=COLORS.get(d, "black"), lw=2,
                    label=f"ReMASC {NAMES.get(d, d)} (estimated)")
    ax.set_xscale("log")
    ax.set_xlim(50, 8000)
    ax.set_ylim(-40, 20)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude (dB, 0 dB = mean 300–3400 Hz)")
    ax.grid(True, which="both", color="#e5e5e5", lw=0.5)
    ax.legend(fontsize=7, frameon=False, loc="lower center")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"rls_responses.{ext}"), dpi=200)
    print(f"Saved {OUT}/rls_responses.pdf/png ({'with' if os.path.exists(est) else 'without'} ReMASC estimates)")


if __name__ == "__main__":
    main()
