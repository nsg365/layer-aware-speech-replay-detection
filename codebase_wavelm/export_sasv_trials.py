"""
Write the SASV enrolment and trial lists that sasv_eval.py builds (same --enrol and --seed), so they
can be released with the paper. 2019 PA Dev uses the official ASV protocol and is not exported.

  python codebase_wavelm/export_sasv_trials.py --out protocols/sasv \
      --audio_2017 ASVspoof2017_V2_eval --protocol_2017 protocol_V2/ASVspoof2017_V2_eval.trl.txt \
      [--remasc_dir ReMASC_16k]
Output per corpus: <name>.enrol.txt ('<model> <file_id,...>') and <name>.trials.txt
('<model> <file_id> target|nontarget|spoof').
"""
import os
import argparse
import collections

from sasv_eval import trials_2017, remasc_trials


def write(out_dir, name, enrolment, trials):
    with open(os.path.join(out_dir, f"{name}.enrol.txt"), "w") as f:
        for model in sorted(enrolment):
            f.write(f"{model} {','.join(enrolment[model])}\n")
    with open(os.path.join(out_dir, f"{name}.trials.txt"), "w") as f:
        for model, fid, kind in trials:
            f.write(f"{model} {fid} {kind}\n")
    c = collections.Counter(k for _, _, k in trials)
    print(f"{name}: {len(enrolment)} models, {c['target']} target, {c['nontarget']} non-target, {c['spoof']} spoof")


def main():
    parser = argparse.ArgumentParser(description="Export SASV trial lists")
    parser.add_argument("--out", default="protocols/sasv")
    parser.add_argument("--enrol", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--audio_2017", default="ASVspoof2017_V2_eval")
    parser.add_argument("--protocol_2017", default="protocol_V2/ASVspoof2017_V2_eval.trl.txt")
    parser.add_argument("--remasc_dir", default=None)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    _, enrolment, trials = trials_2017(args.audio_2017, args.protocol_2017, args.enrol, args.seed)
    write(args.out, "asvspoof2017_v2_eval", enrolment, trials)
    if args.remasc_dir:
        _, enrolment, trials = remasc_trials(args.remasc_dir, args.enrol, args.seed)
        write(args.out, "remasc_eval", enrolment, trials)
        # The calibration set: the held-out Core speakers (same call as sasv_eval.py --calibrate)
        from train_ecapa import remasc_core_speakers
        _, dev = remasc_core_speakers(args.remasc_dir)
        _, enrolment, trials = remasc_trials(args.remasc_dir, args.enrol, args.seed, subset="core", keep=set(dev))
        write(args.out, "remasc_core_heldout", enrolment, trials)


if __name__ == "__main__":
    main()
