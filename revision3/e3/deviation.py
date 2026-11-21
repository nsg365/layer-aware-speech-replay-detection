"""
Round 3, E3a (server, CPU, seconds): how strongly each simulation-only variant of Tables 6 and 7 colours the
pseudo-replays. For 1,000 draws per variant (one generator, seed 20261119, fresh per variant): the spectral deviation
of the linear filter the variant applies to a pseudo-replay (augment.rls.spectral_deviation: mean |dB| from flat over
300-7000 Hz on 512 log-spaced frequencies, after shifting to 0 dB mean), on the FFT grid of a 4 s training clip.
Variants without a linear filter (second hop only, non-linearity only) have none (0 by construction); the second hop's
microphone response, applied to 50 % of all clips of both classes, is given separately. RawBoost: its first-order
(0 dB) filter h_1. Worst-case variant: the sampled loudspeakers before the search (the search depends on the
detector). Writes deviation.json and rls_linear_deviations.npy (the targets of the E3b control).
  python revision3/e3/deviation.py [--bank EXT/p11_headphones.npz]
"""
import os
import sys
import json
import argparse
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "codebase_wavelm"))
from augment import rls
from augment.rawboost import bandstop_filters, N_TERMS, N_BANDS

SEED, N, L = 20261119, 1000, 64000
N_FFT = 2 * ((L + 4096 + 1) // 2)   # as apply_response for a 4 s clip

RANGES = {  # run scripts: revision/p1, p4, p9 (exact strings)
    "bass cut-off halved": "hp_fc=126.5:316.2", "bass cut-off doubled": "hp_fc=32.0:1250.0",
    "treble cut-off halved": "lp_fc=4726.8:6600.6", "treble cut-off doubled": "lp_fc=2864.5:7900",
    "resonance gain halved": "pk_gain=6", "resonance gain doubled": "pk_gain=24",
    "small-loudspeaker ranges": "hp_fc=250:600,pk_gain=12,pk_q=2:6", "large-loudspeaker ranges": "hp_fc=40:120,pk_gain=4,pk_q=0.7:2",
    "wider: bass to 40 Hz, treble rise": "hp_fc=40:500,treble_rise=10",
    "wider + far-field room (loudspeaker as wider)": "hp_fc=40:500,treble_rise=10",
}
SAME_AS_LINEAR = ["linear + non-linearity", "full RLS", "non-linearity halved", "non-linearity doubled",
                  "half of the replays worst-case (before the search)",
                  "simulation only from ReMASC Core genuine clips"]


def gen():
    return torch.Generator().manual_seed(SEED)


def loudspeaker_dev(ranges=None, components=None):
    p = rls.sample_loudspeakers(N, gen(), "cpu", rls.parse_ranges(ranges) if ranges else None)
    return rls.spectral_deviation(rls.log_magnitude(p, N_FFT, components=components), N_FFT)


def rawboost_dev():
    h = bandstop_filters((N, N_TERMS, N_BANDS), gen(), "cpu")[:, 0]       # first-order term, 5 band-stops
    H = torch.fft.rfft(h, n=N_FFT).prod(dim=1).abs()
    H = H / H.amax(dim=-1, keepdim=True)
    return rls.spectral_deviation(torch.log(H.clamp(min=1e-6)), N_FFT)


def measured_dev(bank):
    lm, _ = rls.load_measured_bank(bank)
    f = torch.linspace(0, rls.SR / 2, N_FFT // 2 + 1)
    pick = torch.randint(lm.shape[0], (N,), generator=gen())
    return rls.spectral_deviation(lm[pick][:, f.round().long().clamp(0, lm.shape[1] - 1)], N_FFT)


def summary(d):
    d = d.numpy()
    q = np.percentile(d, [25, 50, 75])
    return {"median": round(float(q[1]), 2), "q1": round(float(q[0]), 2), "q3": round(float(q[2]), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", default=None)
    ap.add_argument("--suffix", default="", help="output suffix, e.g. _80 with RLS_DEV_BAND=80:7000 (round 4)")
    a = ap.parse_args()
    out = {"seed": SEED, "draws": N, "n_fft": N_FFT, "band_hz": rls.DEV_BAND, "grid": rls.DEV_GRID, "variants": {}}
    V = out["variants"]
    lin = loudspeaker_dev()
    np.save(os.path.join(HERE, f"rls_linear_deviations{a.suffix}.npy"), lin.numpy())
    V["second hop only (no loudspeaker filter)"] = {"median": 0.0, "q1": 0.0, "q3": 0.0, "note": "no linear filter"}
    V["non-linearity only"] = {"median": 0.0, "q1": 0.0, "q3": 0.0, "note": "no linear filter"}
    V["linear response only"] = summary(lin)
    for name, comp in (("bass roll-off only", ["bass"]), ("treble roll-off only", ["treble"]), ("resonances only", ["peaks"]),
                       ("bass + treble roll-off", ["bass", "treble"]), ("control: first-order high-pass", ["highpass"])):
        V[name] = summary(loudspeaker_dev(components=comp))
    for name in SAME_AS_LINEAR:
        V[name] = {**summary(lin), "note": "same linear response distribution as linear response only"}
    for name, r in RANGES.items():
        V[name] = summary(loudspeaker_dev(r))
    V["RawBoost instead of the loudspeaker (h_1)"] = summary(rawboost_dev())
    if a.bank:
        m = measured_dev(a.bank)
        V["measured headphones (all replays)"] = summary(m)
        half = torch.where(torch.rand(N, generator=gen()) < 0.5, m, lin)
        V["measured headphones (half)"] = summary(half)
    V["spline control (E3b)"] = {**summary(lin), "note": "matched to linear response only by construction"}
    mic = rls.spectral_deviation(rls.log_magnitude(rls.sample_microphones(N, gen()), N_FFT), N_FFT)
    out["second_hop_microphone_response"] = summary(mic)
    json.dump(out, open(os.path.join(HERE, f"deviation{a.suffix}.json"), "w"), indent=1)
    for k, v in V.items():
        print(f"{k:<55} median {v['median']:6.2f}  IQR [{v['q1']:.2f}, {v['q3']:.2f}]")
    print("microphone response (second hop):", out["second_hop_microphone_response"])


if __name__ == "__main__":
    main()
