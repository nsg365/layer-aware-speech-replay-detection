"""
Random Loudspeaker Simulation (RLS): pseudo-replays made from genuine speech by a random parametric
loudspeaker, for training replay detectors on more playback devices than any real corpus has.

A simulated loudspeaker has
  - a linear response: Butterworth bass roll-off (cutoff LogUniform(80, 500) Hz, order 2 or 4), treble
    roll-off (cutoff Uniform(4, 7.8) kHz, order 1 or 2) and 2-5 peaking resonances (centre
    LogUniform(200, 6000) Hz, gain Uniform(-12, 12) dB, Q LogUniform(1, 5)), applied as a
    minimum-phase filter;
  - a nonlinearity: soft clipping tanh(g x) / tanh(g), g LogUniform(1, 10), or a polynomial
    x + a2 x^2 + a3 x^3 with |a2|, |a3| < 0.3, after a random playback gain.
A pseudo-replay is genuine speech through the loudspeaker, then (part 'hop') through a second room
and microphone: a synthetic room impulse response, a mild random microphone response and noise at
Uniform(20, 45) dB SNR.

Control: the same room/microphone/noise channel is also applied to any training clip, of either class,
with probability p_channel, so that filtering by itself does not reveal the class; only the loudspeaker
separates pseudo-replays from the clips they were made from. Every processed clip is scaled back to its
original RMS, so level does not reveal it either.

Measured responses (revision P11): with measured_bank (an .npz from revision/p11/build_bank.py: natural-log
magnitudes of measured devices on a 1 Hz grid 0-8000 Hz), each pseudo-replay's linear part is, with
probability p_measured, a measured response drawn uniformly from the bank (as a minimum-phase filter) instead
of the parametric one; the non-linearity and the second hop are unchanged. Without a bank nothing changes
and no extra random numbers are drawn, so existing configurations are reproduced exactly.

Everything runs on batches of fixed-length waveforms on the GPU (B, L), float32, 16 kHz.
"""
import math
import os
import torch

from augment.rawboost import RawBoostLnL

SR = 16000
PARTS = ("linear", "nonlinear", "hop")
# Round 3, E3: a strength-matched control in place of the linear response: random smooth filters (cubic spline in
# log-frequency through 6-10 random knots), each rescaled to a spectral deviation drawn from a given list (the
# deviations of RLS linear responses), as one minimum-phase filter. Not loudspeaker-shaped.
CONTROL_PARTS = ("spline",)
DEV_BAND = (300.0, 7000.0)   # band of the spectral-deviation measure
if os.environ.get("RLS_DEV_BAND"):  # round 4: e.g. "80:7000" to match the spline control down to 80 Hz
    DEV_BAND = tuple(float(v) for v in os.environ["RLS_DEV_BAND"].split(":"))
DEV_GRID = 512               # log-spaced frequencies in DEV_BAND
SPLINE_MIN_GAP = 0.1         # minimum knot spacing in ln-frequency (about 1/7 octave)
# Sub-components of the linear response, for the component ablation (revision P2); "highpass" is a control:
# a first-order high-pass at the loudspeaker's bass cut-off, without any loudspeaker shape.
LINEAR_SUBPARTS = ("bass", "treble", "peaks", "highpass")
MAX_PEAKS = 5
RIR_LEN = 8000  # 0.5 s
# Loudspeaker parameter ranges (fixed once before the first result). Overridable per run for the sensitivity
# sweep and the small/large loudspeaker variants (revision P1, P4): hp_fc, lp_fc, pk_q, nl_g as (lo, hi);
# pk_gain and nl_a as the maximum absolute value.
# treble_rise (revision P9): maximum gain (dB) of a first-order high shelf at 3 kHz, 0 = off (not sampled);
# hop_rt60 / hop_drr: reverberation time (s) and direct-to-reverberant ratio (dB) of the synthetic room, used
# for the second hop and for the control channel alike, so that the room never reveals the class.
DEFAULT_RANGES = {"hp_fc": (80.0, 500.0), "lp_fc": (4000.0, 7800.0), "pk_gain": 12.0, "pk_q": (1.0, 5.0),
                  "nl_g": (1.0, 10.0), "nl_a": 0.3, "treble_rise": 0.0, "hop_rt60": (0.15, 0.7), "hop_drr": (0.0, 12.0)}
SHELF_FC = 3000.0


# Continuous loudspeaker parameters that the worst-case search (revision P12) may move, with their sampling scale
WORST_PARAMS = {"hp_fc": "log", "lp_fc": "lin", "pk_f0": "log", "pk_gain": "lin", "pk_q": "log", "nl_g": "log",
                "nl_a2": "lin", "nl_a3": "lin"}


def _bounds(ranges):
    r = {**DEFAULT_RANGES, **(ranges or {})}
    return {"hp_fc": r["hp_fc"], "lp_fc": r["lp_fc"], "pk_f0": (200.0, 6000.0), "pk_gain": (-r["pk_gain"], r["pk_gain"]),
            "pk_q": r["pk_q"], "nl_g": r["nl_g"], "nl_a2": (-r["nl_a"], r["nl_a"]), "nl_a3": (-r["nl_a"], r["nl_a"])}


def _to_unit(v, b, scale):
    if scale == "log":
        return (torch.log(v) - math.log(b[0])) / (math.log(b[1]) - math.log(b[0]))
    return (v - b[0]) / (b[1] - b[0])


def _from_unit(z, b, scale):
    if scale == "log":
        return torch.exp(math.log(b[0]) + z * (math.log(b[1]) - math.log(b[0])))
    return b[0] + z * (b[1] - b[0])


def parse_ranges(spec):
    """'hp_fc=126.5:316.2,pk_gain=6' -> {'hp_fc': (126.5, 316.2), 'pk_gain': 6.0}; empty -> {}."""
    out = {}
    for item in filter(None, (spec or "").split(",")):
        key, val = item.split("=")
        if key not in DEFAULT_RANGES:
            raise ValueError(f"unknown RLS range {key}; known: {', '.join(DEFAULT_RANGES)}")
        vals = tuple(float(v) for v in val.split(":"))
        if len(vals) != (2 if isinstance(DEFAULT_RANGES[key], tuple) else 1):
            raise ValueError(f"{key} takes {'lo:hi' if isinstance(DEFAULT_RANGES[key], tuple) else 'one value'}")
        out[key] = vals if len(vals) == 2 else vals[0]
    return out


def _log_uniform(n, lo, hi, gen, device):
    return torch.exp(torch.empty(n, device=device).uniform_(math.log(lo), math.log(hi), generator=gen))


def _uniform(n, lo, hi, gen, device):
    return torch.empty(n, device=device).uniform_(lo, hi, generator=gen)


def _choice(n, values, gen, device):
    idx = torch.randint(len(values), (n,), generator=gen, device=device)
    return torch.tensor(values, dtype=torch.float32, device=device)[idx]


def sample_loudspeakers(n, gen, device="cpu", ranges=None):
    """Parameters of n random loudspeakers, as a dict of tensors with first dimension n."""
    r = {**DEFAULT_RANGES, **(ranges or {})}
    n_peaks = torch.randint(2, MAX_PEAKS + 1, (n,), generator=gen, device=device)
    active = torch.arange(MAX_PEAKS, device=device)[None, :] < n_peaks[:, None]
    params = {
        "hp_fc": _log_uniform(n, *r["hp_fc"], gen, device), "hp_order": _choice(n, [2, 4], gen, device),
        "lp_fc": _uniform(n, *r["lp_fc"], gen, device), "lp_order": _choice(n, [1, 2], gen, device),
        "pk_f0": _log_uniform(n * MAX_PEAKS, 200, 6000, gen, device).view(n, MAX_PEAKS),
        "pk_gain": _uniform(n * MAX_PEAKS, -r["pk_gain"], r["pk_gain"], gen, device).view(n, MAX_PEAKS) * active,
        "pk_q": _log_uniform(n * MAX_PEAKS, *r["pk_q"], gen, device).view(n, MAX_PEAKS),
        "nl_soft": torch.rand(n, generator=gen, device=device) < 0.5,
        "nl_g": _log_uniform(n, *r["nl_g"], gen, device),
        "nl_a2": _uniform(n, -r["nl_a"], r["nl_a"], gen, device), "nl_a3": _uniform(n, -r["nl_a"], r["nl_a"], gen, device),
    }
    if r["treble_rise"] > 0:  # drawn last, so the other parameters keep their random stream
        params["sh_gain"] = _uniform(n, 0.0, r["treble_rise"], gen, device)
    return params


def sample_microphones(n, gen, device="cpu"):
    """Mild random microphone responses: bass roll-off 20-120 Hz and 1-2 peaks of at most +-4 dB."""
    n_peaks = torch.randint(1, 3, (n,), generator=gen, device=device)
    active = torch.arange(MAX_PEAKS, device=device)[None, :] < n_peaks[:, None]
    return {
        "hp_fc": _log_uniform(n, 20, 120, gen, device), "hp_order": torch.full((n,), 2.0, device=device),
        "lp_fc": _uniform(n, 6500, 7900, gen, device), "lp_order": torch.full((n,), 1.0, device=device),
        "pk_f0": _log_uniform(n * MAX_PEAKS, 300, 6000, gen, device).view(n, MAX_PEAKS),
        "pk_gain": _uniform(n * MAX_PEAKS, -4, 4, gen, device).view(n, MAX_PEAKS) * active,
        "pk_q": _log_uniform(n * MAX_PEAKS, 0.7, 2, gen, device).view(n, MAX_PEAKS),
    }


def index_params(params, idx):
    return {k: v[idx] for k, v in params.items()}


def log_magnitude(params, n_fft, sr=SR, components=None):
    """
    Natural-log magnitude response (B, n_fft // 2 + 1) of the linear part of the given devices: all of it
    (components=None), or only the listed LINEAR_SUBPARTS.
    """
    device = params["hp_fc"].device
    f = torch.linspace(0, sr / 2, n_fft // 2 + 1, device=device).clamp(min=1.0)[None, :]
    if components is not None:
        return _log_magnitude_parts(params, f, sr, components)
    logmag = (-0.5 * torch.log1p((params["hp_fc"][:, None] / f) ** (2 * params["hp_order"][:, None]))
              - 0.5 * torch.log1p((f / params["lp_fc"][:, None]) ** (2 * params["lp_order"][:, None])))
    # RBJ peaking biquads evaluated on the unit circle
    z1 = torch.exp(-1j * 2 * math.pi * f / sr)[:, None, :]  # (1, 1, F)
    A = (10 ** (params["pk_gain"] / 40))[..., None]
    w0 = (2 * math.pi * params["pk_f0"] / sr)[..., None]
    alpha = torch.sin(w0) / (2 * params["pk_q"][..., None])
    cw = torch.cos(w0)
    num = (1 + alpha * A) - 2 * cw * z1 + (1 - alpha * A) * z1 ** 2
    den = (1 + alpha / A) - 2 * cw * z1 + (1 - alpha / A) * z1 ** 2
    logmag = logmag + torch.log((num / den).abs().clamp(min=1e-6)).sum(dim=1)
    if "sh_gain" in params:  # first-order high shelf: gain 1 well below SHELF_FC, 10^(sh_gain/20) well above
        G2 = (10 ** (params["sh_gain"] / 10))[:, None]
        x2 = (f / SHELF_FC) ** 2
        logmag = logmag + 0.5 * torch.log((1 + G2 * x2) / (1 + x2))
    return logmag.clamp(min=math.log(1e-6))


def _peaks_logmag(params, f, sr):
    z1 = torch.exp(-1j * 2 * math.pi * f / sr)[:, None, :]
    A = (10 ** (params["pk_gain"] / 40))[..., None]
    w0 = (2 * math.pi * params["pk_f0"] / sr)[..., None]
    alpha = torch.sin(w0) / (2 * params["pk_q"][..., None])
    cw = torch.cos(w0)
    num = (1 + alpha * A) - 2 * cw * z1 + (1 - alpha * A) * z1 ** 2
    den = (1 + alpha / A) - 2 * cw * z1 + (1 - alpha / A) * z1 ** 2
    return torch.log((num / den).abs().clamp(min=1e-6)).sum(dim=1)


def _log_magnitude_parts(params, f, sr, components):
    """Log magnitude of only some sub-components of the linear response (component ablation)."""
    logmag = torch.zeros(params["hp_fc"].shape[0], f.shape[1], device=f.device)
    if "bass" in components:
        logmag = logmag - 0.5 * torch.log1p((params["hp_fc"][:, None] / f) ** (2 * params["hp_order"][:, None]))
    if "treble" in components:
        logmag = logmag - 0.5 * torch.log1p((f / params["lp_fc"][:, None]) ** (2 * params["lp_order"][:, None]))
    if "peaks" in components:
        logmag = logmag + _peaks_logmag(params, f, sr)
    if "highpass" in components:
        logmag = logmag - 0.5 * torch.log1p((params["hp_fc"][:, None] / f) ** 2)
    return logmag.clamp(min=math.log(1e-6))


def minimum_phase(logmag, n_fft):
    """Minimum-phase complex spectrum with the given log magnitude (real-cepstrum folding)."""
    c = torch.fft.irfft(logmag, n=n_fft)
    fold = torch.zeros(n_fft, device=logmag.device)
    fold[0] = 1
    fold[1:n_fft // 2] = 2
    fold[n_fft // 2] = 1
    return torch.exp(torch.fft.rfft(c * fold, n=n_fft))


def apply_response(x, params, pad=4096, components=None):
    """Filter waveforms (B, L) with the minimum-phase linear responses (or some components) of the devices."""
    L = x.shape[1]
    n_fft = 2 * ((L + pad + 1) // 2)
    H = minimum_phase(log_magnitude(params, n_fft, components=components), n_fft)
    return torch.fft.irfft(torch.fft.rfft(x, n=n_fft) * H, n=n_fft)[:, :L]


def apply_logmag(x, logmag_fn, pad=4096):
    """Filter waveforms (B, L) with minimum-phase filters whose natural-log magnitudes logmag_fn(n_fft) gives."""
    L = x.shape[1]
    n_fft = 2 * ((L + pad + 1) // 2)
    H = minimum_phase(logmag_fn(n_fft), n_fft)
    return torch.fft.irfft(torch.fft.rfft(x, n=n_fft) * H, n=n_fft)[:, :L]


def dev_grid_index(n_fft, sr=SR):
    """FFT-bin indices nearest to DEV_GRID log-spaced frequencies in DEV_BAND."""
    f = torch.logspace(math.log10(DEV_BAND[0]), math.log10(DEV_BAND[1]), DEV_GRID)
    return (f / (sr / 2) * (n_fft // 2)).round().long()


def spectral_deviation(logmag, n_fft, sr=SR):
    """Mean absolute deviation from flat (dB) over DEV_BAND on a log-frequency grid, after shifting each response
    to 0 dB mean over that grid. logmag: (B, n_fft // 2 + 1) natural-log magnitudes."""
    db = logmag[:, dev_grid_index(n_fft, sr).to(logmag.device)] * (20 / math.log(10))
    return (db - db.mean(dim=1, keepdim=True)).abs().mean(dim=1)


def spline_logmag(n, n_fft, gen, targets, sr=SR):
    """(n, n_fft // 2 + 1) natural-log magnitudes of random smooth filters: a natural cubic spline in log-frequency
    through K ~ U{6..10} knots with N(0, 1) values, constant outside the knots, then scaled so that its
    spectral_deviation equals a value drawn from targets (dB). Knot positions: uniform order statistics in
    ln-frequency over [50, 7800] Hz with a minimum spacing of SPLINE_MIN_GAP (without it, two nearly coincident knots
    gave spikes of up to 1e6 dB and NaN training; first E3 run). Result clipped to [-120, +30] dB."""
    import numpy as np
    from scipy.interpolate import CubicSpline
    device = targets.device
    f = torch.linspace(0, sr / 2, n_fft // 2 + 1).clamp(min=1.0).numpy()
    lf = np.log(np.clip(f, 50.0, 7800.0))
    out = np.empty((n, len(f)), dtype=np.float64)
    ks = torch.randint(6, 11, (n,), generator=gen, device=device).cpu().numpy()
    for i in range(n):
        k = int(ks[i])
        span = math.log(7800.0) - math.log(50.0) - (k - 1) * SPLINE_MIN_GAP
        u = torch.sort(torch.empty(k, device=device).uniform_(0.0, span, generator=gen))[0]
        x = (math.log(50.0) + u.cpu().double().numpy() + np.arange(k) * SPLINE_MIN_GAP)
        v = torch.randn(k, generator=gen, device=device).cpu().double().numpy()
        out[i] = CubicSpline(x, v, bc_type="natural")(np.clip(lf, x[0], x[-1]))
    lm = torch.tensor(out, dtype=torch.float32, device=device)
    dev = spectral_deviation(lm, n_fft, sr).clamp(min=1e-6)
    tgt = targets[torch.randint(len(targets), (n,), generator=gen, device=device)]
    return (lm * (tgt / dev)[:, None]).clamp(min=math.log(1e-6), max=30 * math.log(10) / 20)


def load_measured_bank(path, device="cpu"):
    """(N, 8001) natural-log magnitudes on a 1 Hz grid 0-8000 Hz, and the device names."""
    import numpy as np
    d = np.load(path, allow_pickle=False)
    return torch.tensor(d["logmag"], dtype=torch.float32, device=device), [str(n) for n in d["names"]]


def apply_measured(x, logmag_1hz, pad=4096):
    """Filter waveforms (B, L) with minimum-phase versions of measured responses (B, 8001), 1 Hz grid."""
    L = x.shape[1]
    n_fft = 2 * ((L + pad + 1) // 2)
    f = torch.linspace(0, SR / 2, n_fft // 2 + 1, device=x.device)
    idx = f.round().long().clamp(0, logmag_1hz.shape[1] - 1)
    H = minimum_phase(logmag_1hz[:, idx], n_fft)
    return torch.fft.irfft(torch.fft.rfft(x, n=n_fft) * H, n=n_fft)[:, :L]


def apply_nonlinearity(x, params, gen):
    """Random playback gain, then soft clipping or a polynomial (per device), back to the input peak."""
    peak = x.abs().amax(dim=1, keepdim=True).clamp(min=1e-6)
    u = x / peak * _uniform(x.shape[0], 0.5, 1.0, gen, x.device)[:, None]
    g = params["nl_g"][:, None]
    soft = torch.tanh(g * u) / torch.tanh(g)
    poly = u + params["nl_a2"][:, None] * u ** 2 + params["nl_a3"][:, None] * u ** 3
    poly = poly - poly.mean(dim=1, keepdim=True)  # the x^2 term adds a DC offset
    return torch.where(params["nl_soft"][:, None], soft, poly) * peak


def synthetic_rir(n, gen, device="cpu", sr=SR, rt60=(0.15, 0.7), drr=(0, 12)):
    """Room impulse responses (n, RIR_LEN): direct path, then exponentially decaying noise from 2-5 ms,
    RT60 Uniform(0.15, 0.7) s, direct-to-reverberant ratio Uniform(0, 12) dB."""
    t = torch.arange(RIR_LEN, device=device)[None, :] / sr
    rt60 = _uniform(n, *rt60, gen, device)[:, None]
    onset = _uniform(n, 0.002, 0.005, gen, device)[:, None]
    tail = torch.randn(n, RIR_LEN, generator=gen, device=device) * torch.exp(-6.9078 * t / rt60) * (t >= onset)
    drr = 10 ** (_uniform(n, *drr, gen, device)[:, None] / 10)
    tail = tail / tail.pow(2).sum(dim=1, keepdim=True).sqrt().clamp(min=1e-8) / drr.sqrt()
    tail[:, 0] = 1.0
    return tail


def apply_channel(x, gen, rt60=(0.15, 0.7), drr=(0, 12)):
    """Second room and microphone: synthetic RIR, mild microphone response, noise at 20-45 dB SNR."""
    B, L = x.shape
    rir = synthetic_rir(B, gen, x.device, rt60=rt60, drr=drr)
    n_fft = 2 * ((L + RIR_LEN + 1) // 2)
    y = torch.fft.irfft(torch.fft.rfft(x, n=n_fft) * torch.fft.rfft(rir, n=n_fft), n=n_fft)[:, :L]
    y = apply_response(y, sample_microphones(B, gen, x.device))
    snr = 10 ** (_uniform(B, 20, 45, gen, x.device)[:, None] / 10)
    power = y.pow(2).mean(dim=1, keepdim=True)
    return y + torch.randn(B, L, generator=gen, device=x.device) * (power / snr).sqrt()


def _match_rms(y, x):
    return y * (x.pow(2).mean(dim=1, keepdim=True).sqrt() / y.pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-8))


class RandomLoudspeakers:
    """
    Turns genuine clips into pseudo-replays. n_devices = 0 draws a new loudspeaker for every clip; otherwise
    a fixed bank of n_devices loudspeakers (drawn once from the seed) is sampled from. parts is a subset of
    ('linear', 'nonlinear', 'hop'). p_channel is the probability that any training clip, genuine, replayed
    or pseudo-replayed, also goes through a random room/microphone channel (the control). model='rawboost'
    replaces the loudspeaker (all parts) by RawBoost algorithm 1, the baseline with the same channel control.
    """
    def __init__(self, n_devices=0, parts=PARTS, p_channel=0.5, seed=0, device="cpu", model="loudspeaker",
                 measured_bank=None, p_measured=1.0, ranges=None, spline_targets=None):
        unknown = set(parts) - set(PARTS) - set(LINEAR_SUBPARTS) - set(CONTROL_PARTS)
        if unknown or not parts:
            raise ValueError(f"parts must be a non-empty subset of {PARTS + LINEAR_SUBPARTS + CONTROL_PARTS}, got {parts}")
        if ("linear" in parts and set(parts) & set(LINEAR_SUBPARTS)) or ("spline" in parts and
                                                                     ("linear" in parts or set(parts) & set(LINEAR_SUBPARTS))):
            raise ValueError("give one of: linear, its sub-components, or the spline control")
        if ("spline" in parts) != (spline_targets is not None):
            raise ValueError("the spline control needs spline_targets (a .npy of target deviations, dB), and only it")
        self.spline_targets = (None if spline_targets is None else
                               torch.tensor(__import__("numpy").load(spline_targets), dtype=torch.float32, device=device))
        self.n_devices, self.parts, self.p_channel, self.device = n_devices, tuple(parts), p_channel, device
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(seed)
        self.ranges = dict(ranges or {})
        r = {**DEFAULT_RANGES, **self.ranges}
        self.room = {"rt60": r["hop_rt60"], "drr": r["hop_drr"]}
        self.bank = sample_loudspeakers(n_devices, self.gen, device, self.ranges) if n_devices > 0 else None
        self.model = model
        self.rawboost = RawBoostLnL(seed, device) if model == "rawboost" else None
        self.measured, self.measured_names, self.p_measured = None, [], p_measured
        if measured_bank is not None:
            if "linear" not in self.parts or model != "loudspeaker":
                raise ValueError("measured responses replace the full linear part: use parts including 'linear'")
            self.measured, self.measured_names = load_measured_bank(measured_bank, device)

    def loudspeakers(self, n):
        if self.bank is None:
            return sample_loudspeakers(n, self.gen, self.device, self.ranges)
        return index_params(self.bank, torch.randint(self.n_devices, (n,), generator=self.gen, device=self.device))

    def pseudo_replay(self, x):
        if self.rawboost is not None:
            return self.rawboost(x)
        params = self.loudspeakers(x.shape[0])
        y = x
        if "nonlinear" in self.parts:
            y = apply_nonlinearity(y, params, self.gen)
        if "linear" in self.parts:
            if self.measured is None:
                y = apply_response(y, params)
            else:
                n = y.shape[0]
                use = torch.rand(n, generator=self.gen, device=self.device) < self.p_measured
                pick = torch.randint(self.measured.shape[0], (n,), generator=self.gen, device=self.device)
                y = torch.where(use[:, None], apply_measured(y, self.measured[pick]), apply_response(y, params))
        sub = [p for p in self.parts if p in LINEAR_SUBPARTS]
        if sub:
            y = apply_response(y, params, components=sub)
        if "spline" in self.parts:
            y = apply_logmag(y, lambda n_fft: spline_logmag(y.shape[0], n_fft, self.gen, self.spline_targets))
        if "hop" in self.parts:
            y = apply_channel(y, self.gen, **self.room)
        return _match_rms(y, x)

    def worst_case_replay(self, x, loss_fn, steps=2, step_size=0.1):
        """
        Pseudo-replays whose loudspeakers were moved, within the parameter ranges, towards the current detector's
        worst case (revision P12): `steps` signed-gradient ascent steps of loss_fn on the continuous parameters
        (WORST_PARAMS) in [0, 1] coordinates of their sampling ranges, starting from a random loudspeaker. Filter
        orders, the soft/polynomial choice and which resonances are active stay as sampled; the non-linearity's
        random playback gain is the same in every step; the second hop is applied once, after the search.
        Returns the pseudo-replays and, per parameter, the share of clips that ended on a range edge.
        """
        if self.rawboost is not None or self.measured is not None or set(self.parts) & set(LINEAR_SUBPARTS):
            raise ValueError("the worst-case search is implemented for the parametric loudspeaker parts only")
        params = self.loudspeakers(x.shape[0])
        bounds = _bounds(self.ranges)
        active = params["pk_gain"] != 0
        z = {k: _to_unit(params[k], bounds[k], sc).clamp(0, 1).detach().requires_grad_(True) for k, sc in WORST_PARAMS.items()}
        state = self.gen.get_state()

        def speaker(zz):
            self.gen.set_state(state)
            p = dict(params)
            for k, sc in WORST_PARAMS.items():
                p[k] = _from_unit(zz[k], bounds[k], sc)
            p["pk_gain"] = p["pk_gain"] * active
            y = x
            if "nonlinear" in self.parts:
                y = apply_nonlinearity(y, p, self.gen)
            if "linear" in self.parts:
                y = apply_response(y, p)
            return _match_rms(y, x)

        with torch.enable_grad():
            for _ in range(steps):
                grads = torch.autograd.grad(loss_fn(speaker(z)), list(z.values()), allow_unused=True)
                with torch.no_grad():
                    for v, g in zip(z.values(), grads):
                        if g is not None:
                            v.add_(step_size * g.sign()).clamp_(0, 1)
        with torch.no_grad():
            y = speaker({k: v.detach() for k, v in z.items()})
            if "hop" in self.parts:
                y = _match_rms(apply_channel(y, self.gen, **self.room), x)
            edge = {k: float(((v <= 0) | (v >= 1)).float().mean()) for k, v in z.items()}
        return y, edge

    def pop_edge_stats(self):
        """Mean share of worst-case clips per parameter that ended on a range edge since the last call."""
        n, self.edge_n = getattr(self, "edge_n", 0), 0
        out = {k: round(v / n, 4) for k, v in getattr(self, "edge_sum", {}).items()} if n else {}
        self.edge_sum = {}
        return out

    @torch.no_grad()
    def __call__(self, wav, pseudo, worst=None, loss_fn=None, steps=2, step_size=0.1):
        """
        wav (B, L) on self.device; pseudo (B,) bool marks the clips to turn into pseudo-replays. worst (B,) bool,
        a subset of pseudo, marks those made by the worst-case search against loss_fn (revision P12).
        """
        wav = wav.float().clone()
        if worst is not None and worst.any():
            plain = pseudo & ~worst
            if plain.any():
                wav[plain] = self.pseudo_replay(wav[plain])
            wav[worst], edge = self.worst_case_replay(wav[worst], loss_fn, steps, step_size)
            self.edge_sum = {k: getattr(self, "edge_sum", {}).get(k, 0.0) + v for k, v in edge.items()}
            self.edge_n = getattr(self, "edge_n", 0) + 1
        elif pseudo.any():
            wav[pseudo] = self.pseudo_replay(wav[pseudo])
        chan = torch.rand(wav.shape[0], generator=self.gen, device=self.device) < self.p_channel
        if chan.any():
            wav[chan] = _match_rms(apply_channel(wav[chan], self.gen, **self.room), wav[chan])
        return wav

    def describe(self):
        if self.rawboost is not None:
            return f"Pseudo-replays: {self.rawboost.describe()} | room/microphone channel on {100 * self.p_channel:.0f}% of all clips"
        meas = ("" if self.measured is None else
                f" | measured linear response on {100 * self.p_measured:.0f}% ({len(self.measured_names)} devices)")
        rng = "" if not self.ranges else " | ranges " + ", ".join(f"{k}={v}" for k, v in self.ranges.items())
        return (f"RLS: {'a new loudspeaker per clip' if self.n_devices == 0 else f'{self.n_devices} loudspeakers'}"
                f" | parts {'+'.join(self.parts)}{meas}{rng} | room/microphone channel on {100 * self.p_channel:.0f}% of all clips")
