"""
Shortcut check for ReMASC (as done for silence in 2019 PA): can trivial clip properties separate
genuine from replayed recordings on their own? For every genuine/replayed clip of ReMASC core and
eval (and, for comparison, 2017 V2 eval) it measures the duration, leading and trailing silence
(more than 40 dB below the peak, as in training), the level (RMS and peak, dBFS; the model sees
unnormalised audio) and the DC offset, and reports the EER of each property used directly as a score.
EERs above 50% mean the property separates the classes with the opposite sign, so the table also
gives min(EER, 100 - EER). Values near 50% mean the property carries no class information.
"""
import os
import argparse
import numpy as np
import librosa
from concurrent.futures import ThreadPoolExecutor
from sklearn.metrics import roc_curve

from eval_cross_dataset import parse_2017_protocol
from utils.audio import load_wav
from train_ecapa import remasc_items

FEATURES = ("duration_s", "leading_silence_s", "trailing_silence_s", "rms_dbfs", "peak_dbfs", "dc_offset")


def tie_safe_eer(scores, labels):
    """EER in %; tied scores share one threshold, so a constant property gives 50%."""
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1 - tpr
    i = np.argmin(np.abs(fnr - fpr))
    return 50.0 * (fpr[i] + fnr[i])


def clip_features(path, top_db):
    y = load_wav(path)
    if len(y) == 0:
        return None
    _, (start, end) = librosa.effects.trim(y, top_db=top_db, frame_length=400, hop_length=160)
    eps = 1e-10
    return (len(y) / 16000, start / 16000, (len(y) - end) / 16000,
            20 * np.log10(np.sqrt(np.mean(y ** 2)) + eps), 20 * np.log10(np.max(np.abs(y)) + eps),
            float(np.mean(y)))


def check(name, audio_dir, items, top_db, workers):
    with ThreadPoolExecutor(workers) as pool:
        feats = list(pool.map(lambda it: clip_features(os.path.join(audio_dir, f"{it[0]}.wav"), top_db), items))
    keep = [i for i, f in enumerate(feats) if f is not None]
    x = np.array([feats[i] for i in keep])
    labels = np.array([items[i][1] for i in keep])
    print(f"\n{name}: {int(labels.sum())} genuine, {int((1 - labels).sum())} replayed")
    print(f"{'property':<20}{'genuine median':>16}{'replayed median':>17}{'EER %':>8}{'min(EER,100-EER)':>18}")
    for j, feat in enumerate(FEATURES):
        eer = tie_safe_eer(x[:, j], labels)
        print(f"{feat:<20}{np.median(x[labels == 1, j]):>16.3f}{np.median(x[labels == 0, j]):>17.3f}"
              f"{eer:>8.2f}{min(eer, 100 - eer):>18.2f}")


def main():
    parser = argparse.ArgumentParser(description="Trivial-property shortcut check for ReMASC")
    parser.add_argument("--remasc_dir", required=True)
    parser.add_argument("--audio_2017", default=None, help="2017 V2 eval wav directory (optional comparison)")
    parser.add_argument("--protocol_2017", default=None)
    parser.add_argument("--top_db", type=float, default=40)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    for subset in ("core", "eval"):
        check(f"ReMASC {subset}", os.path.join(args.remasc_dir, subset, "wav"),
              remasc_items(args.remasc_dir, subset), args.top_db, args.workers)
    if args.audio_2017 and args.protocol_2017:
        check("ASVspoof 2017 V2 eval", args.audio_2017, parse_2017_protocol(args.protocol_2017),
              args.top_db, args.workers)


if __name__ == "__main__":
    main()
