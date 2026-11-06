"""
Speaker statistics for spoofing-aware speaker verification: for every speaker of ASVspoof 2017 V2,
ASVspoof 2019 PA and ReMASC, how many genuine (bona fide) clips and how many replayed clips of that
same speaker exist. A speaker is usable for speaker verification with replays if they have genuine
clips to enrol from plus replayed clips to attack with. For 2019 PA it also summarises the official
ASV protocols (enrolment models and target / non-target / spoof trials).

Reads only protocol / metadata files, no audio. Each dataset is optional:
  python codebase_wavelm/speaker_stats.py --protocol_2017_dir protocol_V2 \
      --pa2019_dir ASVspoof2019_PA/PA --remasc_dir ../ReMASC_16k
Per-speaker tables are written to outputs/speaker_stats_<dataset>.csv.
"""
import os
import csv
import argparse
import collections
import numpy as np

REMASC_SOURCE, REMASC_GENUINE, REMASC_REPLAYED = 1, 2, 3


def count_2017(protocol_dir):
    """{split: {speaker: Counter(genuine=, replayed=)}} from the 2017 V2 protocols."""
    out = {}
    for split, name in (("train", "ASVspoof2017_V2_train.trn.txt"), ("dev", "ASVspoof2017_V2_dev.trl.txt"),
                        ("eval", "ASVspoof2017_V2_eval.trl.txt")):
        counts = collections.defaultdict(collections.Counter)
        with open(os.path.join(protocol_dir, name)) as f:
            for line in f:
                p = line.split()
                counts[p[2]]["genuine" if p[1] == "genuine" else "replayed"] += 1
        out[split] = counts
    return out


def count_2019(pa_dir):
    """{split: {speaker: Counter(genuine=, replayed=)}} from the 2019 PA CM protocols."""
    out = {}
    for split, suffix in (("train", "train.trn"), ("dev", "dev.trl"), ("eval", "eval.trl")):
        path = os.path.join(pa_dir, "ASVspoof2019_PA_cm_protocols", f"ASVspoof2019.PA.cm.{suffix}.txt")
        if not os.path.exists(path):
            continue
        counts = collections.defaultdict(collections.Counter)
        with open(path) as f:
            for line in f:
                p = line.split()
                counts[p[0]]["genuine" if p[4] == "bonafide" else "replayed"] += 1
        out[split] = counts
    return out


def count_remasc(remasc_dir):
    """{subset: {speaker: Counter(source=, genuine=, replayed=)}} from ReMASC meta.csv."""
    names = {REMASC_SOURCE: "source", REMASC_GENUINE: "genuine", REMASC_REPLAYED: "replayed"}
    out = {}
    for subset in ("core", "eval"):
        counts = collections.defaultdict(collections.Counter)
        with open(os.path.join(remasc_dir, subset, "meta.csv")) as f:
            for line in f:
                r = [x.strip() for x in line.split(",")]
                if len(r) < 9 or not r[0] or not r[1].isdigit() or int(r[1]) not in names:
                    continue
                counts[r[2]][names[int(r[1])]] += 1
        out[subset] = counts
    return out


def summarise(dataset, splits, show_speakers):
    rows = []
    for split, counts in splits.items():
        gen = np.array([c["genuine"] for c in counts.values()])
        rep = np.array([c["replayed"] for c in counts.values()])
        both = int(((gen > 0) & (rep > 0)).sum())
        print(f"\n{dataset} {split}: {len(counts)} speakers | {gen.sum()} genuine, {rep.sum()} replayed | "
              f"{both} speakers with both genuine and replayed clips")
        for label, x in (("genuine", gen), ("replayed", rep)):
            print(f"  {label:<9} clips per speaker: min {x.min()}, median {np.median(x):g}, max {x.max()}")
        if show_speakers:
            extra = any("source" in c for c in counts.values())
            print(f"  {'speaker':<10}{'genuine':>9}{'replayed':>10}" + (f"{'source':>8}" if extra else ""))
            for spk in sorted(counts, key=lambda s: (len(s), s)):
                c = counts[spk]
                print(f"  {spk:<10}{c['genuine']:>9}{c['replayed']:>10}" + (f"{c['source']:>8}" if extra else ""))
        for spk, c in counts.items():
            rows.append({"split": split, "speaker": spk, "genuine": c["genuine"], "replayed": c["replayed"],
                         "source": c.get("source", "")})
    os.makedirs("outputs", exist_ok=True)
    path = f"outputs/speaker_stats_{dataset.lower().replace(' ', '_')}.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["split"], len(r["speaker"]), r["speaker"])))
    print(f"  per-speaker table saved to {path}")


def asv_protocols_2019(pa_dir):
    """Enrolment models and trial counts of the official 2019 PA ASV protocols (male + female)."""
    proto_dir = os.path.join(pa_dir, "ASVspoof2019_PA_asv_protocols")
    print("\nASVspoof 2019 PA official ASV protocols (male + female):")
    for split in ("dev", "eval"):
        models, enrol_utts, trials = set(), [], collections.Counter()
        for gender in ("male", "female"):
            with open(os.path.join(proto_dir, f"ASVspoof2019.PA.asv.{split}.{gender}.trn.txt")) as f:
                for line in f:
                    model, utts = line.split()
                    models.add(model)
                    enrol_utts.append(len(utts.split(",")))
            with open(os.path.join(proto_dir, f"ASVspoof2019.PA.asv.{split}.{gender}.trl.txt")) as f:
                for line in f:
                    trials[line.split()[4]] += 1
        speakers = {m.rsplit("_", 1)[0] for m in models}
        print(f"  {split}: {len(speakers)} speakers, {len(models)} enrolment models (speaker x environment), "
              f"{np.median(enrol_utts):g} enrolment utterances per model | trials: {trials['target']} target, "
              f"{trials['nontarget']} non-target, {trials['spoof']} spoof")


def main():
    parser = argparse.ArgumentParser(description="Genuine / replayed clips per speaker")
    parser.add_argument("--protocol_2017_dir", default=None, help="Directory with the 2017 V2 protocol files")
    parser.add_argument("--pa2019_dir", default=None, help="ASVspoof2019_PA/PA directory")
    parser.add_argument("--remasc_dir", default=None, help="ReMASC directory with core/ and eval/ meta.csv")
    args = parser.parse_args()
    if args.protocol_2017_dir:
        summarise("ASVspoof 2017", count_2017(args.protocol_2017_dir), show_speakers=True)
    if args.pa2019_dir:
        summarise("ASVspoof 2019 PA", count_2019(args.pa2019_dir), show_speakers=False)
        asv_protocols_2019(args.pa2019_dir)
    if args.remasc_dir:
        summarise("ReMASC", count_remasc(args.remasc_dir), show_speakers=True)


if __name__ == "__main__":
    main()
