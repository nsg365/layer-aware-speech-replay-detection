"""
Phase 0.5 and 0.6 from the per-clip CM score files (eval_ecapa.py --scores_dir), no training.

  1. EER with a stratified bootstrap 95% interval for every model and test set.
  2. Paired bootstrap tests between the training corpora on the same test clips.
  3. 2017 V2 Eval broken down by replay configuration: for each playback device, environment and
     recorder code, the EER of all genuine clips against the replays made with that code.

  python codebase_wavelm/phase0_2017_breakdown.py --scores_dir outputs/cm_scores \
      --protocol protocol_V2/ASVspoof2017_V2_eval.trl.txt --info Instructions_V2.txt --out outputs/phase0
"""
import os
import re
import csv
import json
import argparse
import collections
import numpy as np

from evaluation.bootstrap import read_scores, eer, eer_ci, paired_test

# All seeds of each training corpus, seed 0 first (paired tests use seed 0). Seeds without a score
# file for a test set are skipped (the 2021 PA subsets have seed 0 only).
B = "ecapa_sb_wavlm_L0-4_c512_trim40"
MODELS = collections.OrderedDict([
    ("2019 PA", [B] + [f"{B}_seed{i}" for i in range(1, 5)]),
    ("2017 V2 train", [f"train2017_{B}"] + [f"train2017_{B}_seed{i}" for i in (1, 2)]),
    ("ReMASC Core", [f"trainremasc_{B}"] + [f"trainremasc_{B}_seed{i}" for i in (1, 2)]),
    ("ReMASC size-matched", [f"trainremasc_{B}_n1507"] + [f"trainremasc_{B}_n1507_seed{i}" for i in (1, 2)]),
])
TEST_SETS = ("2017_eval", "remasc_eval", "2019_dev", "2021pa_hidden_trim", "2021pa_hidden_notrim")
PAIRS = (("ReMASC Core", "2017 V2 train"), ("ReMASC Core", "2019 PA"), ("2017 V2 train", "2019 PA"),
         ("ReMASC size-matched", "2017 V2 train"))
FACTORS = (("playback", 5), ("env", 4), ("recorder", 6))  # protocol column of each code


def load(scores_dir, run, test):
    ids, labels, scores = read_scores(os.path.join(scores_dir, f"{run}__{test}.txt"))
    order = np.argsort(ids)
    return ids[order], labels[order], scores[order]


def code_names(info_path):
    """'P03' -> 'Genelec 8020C studio monitor', from the dataset's instruction file."""
    names = {}
    with open(info_path) as f:
        for line in f:
            m = re.match(r"\s*([EPR]\d\d): '(.*)'", line)
            if m:
                names[m.group(1)] = m.group(2).strip()
    return names


def main():
    parser = argparse.ArgumentParser(description="Bootstrap CIs and 2017 V2 per-configuration EERs")
    parser.add_argument("--scores_dir", default="outputs/cm_scores")
    parser.add_argument("--protocol", default="protocol_V2/ASVspoof2017_V2_eval.trl.txt")
    parser.add_argument("--info", default="Instructions_V2.txt")
    parser.add_argument("--n_boot", type=int, default=1000)
    parser.add_argument("--out", default="outputs/phase0")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # 1. EER with bootstrap intervals, per seed and for the score average of the seeds
    summary, seed0 = {}, {}
    for test in TEST_SETS:
        for name, runs in MODELS.items():
            runs = [r for r in runs if os.path.exists(os.path.join(args.scores_dir, f"{r}__{test}.txt"))]
            if not runs:
                continue
            per_run = [load(args.scores_dir, r, test) for r in runs]
            ids, labels = per_run[0][0], per_run[0][1]
            assert all((p[0] == ids).all() for p in per_run), f"clip lists differ for {name} on {test}"
            entry = {"runs": {}}
            eers = []
            for r, (_, _, s) in zip(runs, per_run):
                e, lo, hi = eer_ci(labels, s, args.n_boot)
                entry["runs"][r] = {"eer": round(e, 2), "ci95": [round(lo, 2), round(hi, 2)]}
                eers.append(e)
            entry["seed_mean"], entry["seed_sd"] = round(float(np.mean(eers)), 2), \
                round(float(np.std(eers, ddof=1)), 2) if len(eers) > 1 else None
            if len(runs) > 1:
                e, lo, hi = eer_ci(labels, np.mean([p[2] for p in per_run], axis=0), args.n_boot)
                entry["score_average"] = {"eer": round(e, 2), "ci95": [round(lo, 2), round(hi, 2)]}
            entry["n_genuine"], entry["n_replay"] = int((labels == 1).sum()), int((labels == 0).sum())
            summary.setdefault(test, {})[name] = entry
            seed0[(test, name)] = (ids, labels, per_run[0][2])
            print(f"{test:12s} {name:14s} " + "  ".join(
                f"{v['eer']:.2f} [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}]" for v in entry["runs"].values()))

    # 2. Paired tests on the same clips (seed 0 of each corpus)
    paired = {}
    for test in TEST_SETS:
        for a, b in PAIRS:
            if (test, a) not in seed0 or (test, b) not in seed0:
                continue
            ids_a, labels, s_a = seed0[(test, a)]
            ids_b, _, s_b = seed0[(test, b)]
            assert (ids_a == ids_b).all()
            d, lo, hi, p = paired_test(labels, s_a, s_b, args.n_boot)
            paired[f"{test}: {a} - {b}"] = {"diff": round(d, 2), "ci95": [round(lo, 2), round(hi, 2)], "p": p}
            print(f"paired {test:12s} {a} - {b}: {d:+.2f} pp [{lo:+.2f}, {hi:+.2f}], p = {p:.3f}")

    # 3. 2017 V2 Eval per replay configuration
    names = code_names(args.info)
    proto = {}
    with open(args.protocol) as f:
        for line in f:
            p = line.split()
            proto[os.path.splitext(p[0])[0]] = p
    rows = []
    for factor, col in FACTORS:
        codes = sorted({p[col] for p in proto.values() if p[1] == "spoof"})
        for code in codes:
            row = {"factor": factor, "code": code, "name": names.get(code, ""),
                   "n_replay": sum(p[1] == "spoof" and p[col] == code for p in proto.values())}
            for name in MODELS:
                ids, labels, s = seed0[("2017_eval", name)]
                keep = np.array([labels[i] == 1 or proto[fid][col] == code for i, fid in enumerate(ids)])
                e, lo, hi = eer_ci(labels[keep], s[keep], args.n_boot)
                row[name] = round(e, 2)
                row[f"{name} ci95"] = f"[{lo:.2f}, {hi:.2f}]"
            rows.append(row)
    with open(os.path.join(args.out, "2017_eval_per_config.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print("\n2017 V2 Eval per playback device (all genuine clips vs that device's replays), EER %")
    print(f"{'code':5s} {'device':52s} {'n':>5s} " + " ".join(f"{m:>14s}" for m in MODELS))
    for r in rows:
        if r["factor"] == "playback":
            print(f"{r['code']:5s} {r['name'][:52]:52s} {r['n_replay']:5d} " + " ".join(f"{r[m]:14.2f}" for m in MODELS))

    with open(os.path.join(args.out, "bootstrap_summary.json"), "w") as f:
        json.dump({"n_boot": args.n_boot, "eer": summary, "paired": paired}, f, indent=2)
    print(f"\nSaved {args.out}/bootstrap_summary.json and {args.out}/2017_eval_per_config.csv")


if __name__ == "__main__":
    main()
