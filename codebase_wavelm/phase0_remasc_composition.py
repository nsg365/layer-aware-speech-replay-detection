"""
Phase 0.2: what ReMASC Eval is made of, and how much of the Eval error comes from the speaker whose
clips are replayed text-to-speech (speaker 0, replays only), no training.

Needs only the two meta.csv files of the converted corpus (prepare_remasc.py) and the per-clip CM
scores (eval_ecapa.py --scores_dir). Prints clip counts per speaker / environment / playback device /
recorder, then the EER of every scored model on ReMASC Eval with and without speaker 0, per playback
device, and on the held-out Core speakers for comparison.

  python codebase_wavelm/phase0_remasc_composition.py --remasc_dir ReMASC_16k --scores_dir outputs/cm_scores \
      --out outputs/phase0
"""
import os
import glob
import json
import argparse
import collections
import numpy as np

from evaluation.bootstrap import read_scores, eer_ci
from train_ecapa import REMASC_GENUINE, REMASC_REPLAYED, REMASC_ENV, REMASC_PLAYBACK, REMASC_RECORDER, REMASC_NAMES

TTS_SPEAKER = "0"


def read_meta(path):
    """{file_id: row} for genuine and replayed clips (same filter as sasv_eval.remasc_trials)."""
    rows = {}
    with open(path) as f:
        for line in f:
            r = [x.strip() for x in line.split(",")]
            if len(r) < 9 or not r[0] or not r[1].isdigit() or int(r[1]) not in (REMASC_GENUINE, REMASC_REPLAYED):
                continue
            rows[r[0]] = r
    return rows


def composition(rows):
    out = {}
    for name, col in (("speaker", 2), ("env", REMASC_ENV), ("playback", REMASC_PLAYBACK), ("recorder", REMASC_RECORDER)):
        c = collections.Counter((r[col], "genuine" if int(r[1]) == REMASC_GENUINE else "replayed") for r in rows.values())
        out[name] = {k: {"genuine": c[(k, "genuine")], "replayed": c[(k, "replayed")]}
                     for k in sorted({k for k, _ in c}, key=lambda x: (len(x), x))}
    return out


def main():
    parser = argparse.ArgumentParser(description="ReMASC Eval composition and the TTS-speaker effect")
    parser.add_argument("--remasc_dir", required=True)
    parser.add_argument("--scores_dir", default="outputs/cm_scores")
    parser.add_argument("--n_boot", type=int, default=1000)
    parser.add_argument("--out", default="outputs/phase0")
    args = parser.parse_args()

    meta = {s: read_meta(os.path.join(args.remasc_dir, s, "meta.csv")) for s in ("core", "eval")}
    comp = {s: composition(rows) for s, rows in meta.items()}
    for s in ("core", "eval"):
        print(f"\n== ReMASC {s}: {len(meta[s])} clips")
        for factor, counts in comp[s].items():
            names = REMASC_NAMES.get(factor, {})
            print(f"  {factor}: " + ", ".join(f"{names.get(k, k)} {v['genuine']}/{v['replayed']}" for k, v in counts.items()))
    tts = comp["eval"]["speaker"].get(TTS_SPEAKER, {"genuine": 0, "replayed": 0})
    n_rep = sum(v["replayed"] for v in comp["eval"]["speaker"].values())
    print(f"\nEval speaker {TTS_SPEAKER} (TTS): {tts['genuine']} genuine, {tts['replayed']} replayed "
          f"= {100 * tts['replayed'] / max(n_rep, 1):.1f}% of the {n_rep} Eval replays")

    results = {}
    for path in sorted(glob.glob(os.path.join(args.scores_dir, "*__remasc_eval.txt"))):
        run = os.path.basename(path).split("__")[0]
        ids, labels, scores = read_scores(path)
        missing = [fid for fid in ids if fid not in meta["eval"]]
        assert not missing, f"{run}: {len(missing)} scored clips not in eval meta.csv"
        spk = np.array([meta["eval"][fid][2] for fid in ids])
        pb = np.array([meta["eval"][fid][REMASC_PLAYBACK] for fid in ids])
        res = {}
        for name, keep in (("all", np.ones(len(ids), bool)), ("without TTS speaker", spk != TTS_SPEAKER),
                           ("TTS replays only", (spk == TTS_SPEAKER) | (labels == 1))):
            e, lo, hi = eer_ci(labels[keep], scores[keep], args.n_boot)
            res[name] = {"eer": round(e, 2), "ci95": [round(lo, 2), round(hi, 2)],
                         "n_genuine": int((labels[keep] == 1).sum()), "n_replay": int((labels[keep] == 0).sum())}
        for d in sorted(set(pb[labels == 0])):
            keep = (labels == 1) | (pb == d)
            e, lo, hi = eer_ci(labels[keep], scores[keep], args.n_boot)
            res[f"playback {REMASC_NAMES['playback'].get(d, d)}"] = {
                "eer": round(e, 2), "ci95": [round(lo, 2), round(hi, 2)], "n_replay": int((labels[keep] == 0).sum())}
        dev_path = os.path.join(args.scores_dir, f"{run}__remasc_core_dev.txt")
        if os.path.exists(dev_path):
            _, dl, ds = read_scores(dev_path)
            e, lo, hi = eer_ci(dl, ds, args.n_boot)
            res["held-out Core speakers"] = {"eer": round(e, 2), "ci95": [round(lo, 2), round(hi, 2)]}
        results[run] = res
        print(f"\n{run}")
        for k, v in res.items():
            print(f"  {k:40s} {v['eer']:6.2f} [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}]")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "remasc_composition.json"), "w") as f:
        json.dump({"composition": comp, "tts_speaker": TTS_SPEAKER, "eer": results}, f, indent=2)
    print(f"\nSaved {args.out}/remasc_composition.json")


if __name__ == "__main__":
    main()
