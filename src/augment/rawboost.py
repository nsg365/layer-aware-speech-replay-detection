"""
RawBoost linear and non-linear convolutive noise (Tak et al., ICASSP 2022, algorithm 1), as a baseline for
RLS: the same kind of random linear + non-linear signal colouring, but not modelled on a loudspeaker.

  y = sum_{i=1..5} h_i * x^i,  then mean removed and peak-normalised (the official code); we additionally
  scale back to the input RMS, as RLS does.
  h_i is a cascade of 5 Hamming-windowed FIR band-stop filters: centre Uniform(20, 8000) Hz, bandwidth
  Uniform(100, 1000) Hz, an odd number of taps in [11, 101]; normalised to a peak magnitude of 1 and scaled
  by G_i dB, G_1 = 0, G_i ~ Uniform(-20, -5) for i > 1 (the official defaults).

Batched on the GPU like augment/rls.py. Each band-stop filter is centred in a 101-tap frame so that all
cascades share one linear-phase delay, which is removed as in the official filterFIR.
"""
import math
import torch

SR = 16000
N_TERMS, N_BANDS, MAX_TAPS = 5, 5, 101


def _uniform(shape, lo, hi, gen, device):
    return lo + (hi - lo) * torch.rand(shape, generator=gen, device=device)


def bandstop_filters(shape, gen, device, sr=SR):
    """(*shape, MAX_TAPS) Hamming-windowed band-stop FIRs with random band and odd length, centred."""
    fc = _uniform(shape, 20, 8000, gen, device)
    bw = _uniform(shape, 100, 1000, gen, device)
    f1 = (fc - bw / 2).clamp(min=1e-3)
    f2 = (fc + bw / 2).clamp(max=sr / 2 - 1e-3)
    taps = torch.randint(10, 101, shape, generator=gen, device=device)
    taps = taps + (taps % 2 == 0).long()  # odd, as in the official code
    n = torch.arange(MAX_TAPS, device=device, dtype=torch.float32) - (MAX_TAPS - 1) / 2
    half = ((taps - 1) / 2).unsqueeze(-1).float()
    inside = n.abs() <= half
    lowpass = lambda f: 2 * f.unsqueeze(-1) / sr * torch.sinc(2 * f.unsqueeze(-1) / sr * n)
    h = lowpass(f1) - lowpass(f2) + (n == 0).float()
    window = 0.54 + 0.46 * torch.cos(math.pi * n / half.clamp(min=1))
    h = h * window * inside
    return h / h.sum(-1, keepdim=True).clamp(min=1e-3)  # unit gain at DC (scipy.signal.firwin scaling)


class RawBoostLnL:
    """Turns flagged clips into pseudo-replays with RawBoost algorithm 1 instead of a simulated loudspeaker."""

    def __init__(self, seed=0, device="cpu"):
        self.device = device
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(seed)

    def __call__(self, x):
        """x (B, L) float32 on self.device -> (B, L)."""
        B, L = x.shape
        delay = N_BANDS * (MAX_TAPS - 1) // 2
        n_fft = 2 ** math.ceil(math.log2(L + N_BANDS * MAX_TAPS))
        H = torch.fft.rfft(bandstop_filters((B, N_TERMS, N_BANDS), self.gen, x.device), n=n_fft).prod(dim=2)
        gain_db = _uniform((B, N_TERMS), -20, -5, self.gen, x.device)
        gain_db[:, 0] = 0
        H = H / H.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) * (10 ** (gain_db / 20)).unsqueeze(-1)
        powers = torch.stack([x ** (i + 1) for i in range(N_TERMS)], dim=1)
        y = torch.fft.irfft(torch.fft.rfft(powers, n=n_fft) * H, n=n_fft)[..., delay:delay + L].sum(dim=1)
        y = y - y.mean(dim=1, keepdim=True)
        y = y / y.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        return y * (x.pow(2).mean(dim=1, keepdim=True).sqrt() / y.pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-8))

    def describe(self):
        return "RawBoost algorithm 1 (linear + non-linear convolutive noise)"
