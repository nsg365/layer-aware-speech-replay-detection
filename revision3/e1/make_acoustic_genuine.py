"""
Round 3, E1 (server, CPU): the 13,398 ReplayDF genuine originals (M-AILABS, 16 kHz copies from C1a) through the RLS
second hop only, exactly as in training (augment.rls.apply_channel: synthetic room impulse response, mild random
microphone response, white noise at 20-45 dB SNR; then the RMS of the original), no loudspeaker. One draw per clip
from one generator, seed 20261119, clips in sorted order, each at its full length. Writes float wavs outside the
repository, a symlink to the C1a replays beside them (so the replay scores can be recomputed as a check), the list
file, and the source-format counts of the downloaded M-AILABS originals.
  python revision3/e1/make_acoustic_genuine.py --c1a_dir EXT/replaydf_c1a --out EXT/replaydf_e1
"""
import os
import sys
import csv
import json
import argparse
import collections
import numpy as np
import soundfile as sf
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "codebase_wavelm"))
from augment.rls import apply_channel, _match_rms, DEFAULT_RANGES

SEED = 20261119


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--c1a_dir", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rows = list(csv.DictReader(open(os.path.join(ROOT, "revision2", "c1a", "meta.tsv")), delimiter="\t"))
    gen_ids = sorted(r["file_id"] for r in rows if r["label"] == "1")
    # source format of the downloaded originals (before any conversion)
    fmt = collections.Counter()
    for fid in gen_ids:
        i = sf.info(os.path.join(a.c1a_dir, "orig", fid[len("orig/"):] + ".wav"))
        fmt[(i.format, i.subtype, i.samplerate, i.channels)] += 1
    fmt_out = [{"format": k[0], "subtype": k[1], "samplerate": k[2], "channels": k[3], "clips": v} for k, v in fmt.most_common()]
    print("M-AILABS originals as downloaded:", fmt_out, flush=True)
    os.makedirs(os.path.join(a.out, "16k"), exist_ok=True)
    link = os.path.join(a.out, "16k", "replay")
    if not os.path.islink(link):
        os.symlink(os.path.join(os.path.abspath(a.c1a_dir), "16k", "replay"), link)
    gen = torch.Generator().manual_seed(SEED)
    room = {"rt60": DEFAULT_RANGES["hop_rt60"], "drr": DEFAULT_RANGES["hop_drr"]}
    for k, fid in enumerate(gen_ids):
        x, sr = sf.read(os.path.join(a.c1a_dir, "16k", fid + ".wav"), dtype="float32")
        assert sr == 16000 and x.ndim == 1, fid
        xt = torch.from_numpy(x)[None, :]
        y = _match_rms(apply_channel(xt, gen, **room), xt)[0].numpy()   # fp32 throughout
        dst = os.path.join(a.out, "16k", fid + ".wav")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        sf.write(dst, y, 16000, subtype="FLOAT")
        if k % 2000 == 0:
            print(f"{k}/{len(gen_ids)}", flush=True)
    # list: the processed genuine clips and the unchanged C1a replays
    items = [l.split() for l in open(os.path.join(ROOT, "revision2", "c1a", "list.txt"))]
    assert sum(1 for _, l in items if l == "1") == len(gen_ids)
    with open(os.path.join(HERE, "list.txt"), "w") as f:
        f.writelines(f"{fid} {lab}\n" for fid, lab in items)
    json.dump({"seed": SEED, "genuine_clips": len(gen_ids), "room": room, "mailabs_source_format": fmt_out},
              open(os.path.join(HERE, "make_acoustic_genuine.json"), "w"), indent=1)
    print(f"done: {len(gen_ids)} genuine clips through the second hop; list.txt {len(items)} clips")


if __name__ == "__main__":
    main()
