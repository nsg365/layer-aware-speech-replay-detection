"""
Plan the ReMASC diversity ablation (train_ecapa.py --train_on remasc with --remasc_playback /
--remasc_recorders / --remasc_envs and --remasc_per_class).

Default: prints how playback devices, recorders and environments overlap in the ReMASC core training
speakers, then, for every subset of each factor used by the sweep, the clips available and the
largest --remasc_per_class that subset allows (replays, and genuine clips in the replays'
environment/recorder conditions). The sweep has to use one per-class size for all subsets of a
factor, so the minimum is the binding number.

--combos AXIS prints the subsets the sweep trains on, one per line (used by run_remasc_ablation.sh):
all subsets of each size if there are at most --max_combos of them, otherwise a fixed random choice.
--ids restricts the values used (e.g. playback devices 1,2,3,4 leaves out the vehicle speaker, which
exists only in the vehicle environment, so subsets with it also restrict the environment).
"""
import argparse
import itertools
import collections
import numpy as np

from train_ecapa import (remasc_rows, remasc_core_speakers, remasc_select, REMASC_GENUINE, REMASC_REPLAYED,
                         REMASC_ENV, REMASC_PLAYBACK, REMASC_RECORDER, REMASC_NAMES)

AXES = {"playback": (REMASC_PLAYBACK, "playback"), "recorder": (REMASC_RECORDER, "recorders"),
        "env": (REMASC_ENV, "envs")}


def combos(ids, max_combos, seed):
    rng = np.random.default_rng(seed)
    out = []
    for k in range(1, len(ids) + 1):
        all_k = list(itertools.combinations(ids, k))
        if len(all_k) > max_combos:
            all_k = [all_k[i] for i in sorted(rng.choice(len(all_k), size=max_combos, replace=False))]
        out.extend(all_k)
    return out


def max_per_class(rows):
    """Largest N such that N replays and N condition-matched genuine clips are (expected to be) available."""
    rep = collections.Counter((r[REMASC_ENV], r[REMASC_RECORDER]) for r in rows if int(r[1]) == REMASC_REPLAYED)
    gen = collections.Counter((r[REMASC_ENV], r[REMASC_RECORDER]) for r in rows if int(r[1]) == REMASC_GENUINE)
    total = sum(rep.values())
    if total == 0:
        return 0
    return int(min([total] + [gen[c] * total / n for c, n in rep.items()]))


def crosstab(rows, row_col, col_col, row_names, col_names, title):
    t = collections.Counter((r[row_col], r[col_col]) for r in rows)
    cols = sorted(col_names)
    print(f"\n{title}")
    print(f"{'':<24}" + "".join(f"{col_names[c][:14]:>16}" for c in cols))
    for rk in sorted(row_names):
        print(f"{row_names[rk]:<24}" + "".join(f"{t[(rk, c)]:>16}" for c in cols))


def main():
    parser = argparse.ArgumentParser(description="Plan the ReMASC diversity ablation")
    parser.add_argument("--remasc_dir", required=True)
    parser.add_argument("--combos", choices=list(AXES), default=None, help="Only print the sweep's subsets")
    parser.add_argument("--max_combos", type=int, default=5, help="Subsets per subset size (random if more)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ids", default=None, help="With --combos: only these values, e.g. 1,2,3,4")
    args = parser.parse_args()

    if args.combos:
        ids = sorted(args.ids.split(",")) if args.ids else sorted(REMASC_NAMES[args.combos])
        for c in combos(ids, args.max_combos, args.seed):
            print(",".join(c))
        return

    train_speakers, dev_speakers = remasc_core_speakers(args.remasc_dir)
    rows = remasc_rows(args.remasc_dir, "core", train_speakers)
    dev_rows = remasc_rows(args.remasc_dir, "core", dev_speakers)
    rep = [r for r in rows if int(r[1]) == REMASC_REPLAYED]
    gen = [r for r in rows if int(r[1]) == REMASC_GENUINE]
    print(f"ReMASC core training speakers ({len(train_speakers)}): {len(gen)} genuine, {len(rep)} replayed")
    n = REMASC_NAMES
    crosstab(rep, REMASC_PLAYBACK, REMASC_ENV, n["playback"], n["env"], "Replayed clips: playback device x environment")
    crosstab(rep, REMASC_PLAYBACK, REMASC_RECORDER, n["playback"], n["recorder"],
             "Replayed clips: playback device x recorder")
    crosstab(gen, REMASC_ENV, REMASC_RECORDER, n["env"], n["recorder"], "Genuine clips: environment x recorder")

    print(f"\nSize-matched full-diversity run: max per class {max_per_class(rows)} "
          f"(2017 V2 train has 1507 per class)")
    variants = [(axis, sorted(n[axis])) for axis in AXES] + [("playback", ["1", "2", "3", "4"])]
    for axis, ids in variants:
        key = AXES[axis][1]
        print(f"\n=== {axis} ablation over {','.join(ids)} (subsets used by the sweep, --max_combos {args.max_combos}) ===")
        print(f"{'subset':<12}{'genuine':>9}{'replayed':>10}{'max per class':>15}{'dev gen/rep':>14}")
        worst = None
        for c in combos(ids, args.max_combos, args.seed):
            sel = remasc_select(rows, **{key: set(c)})
            dev = remasc_select(dev_rows, **{key: set(c)})
            m = max_per_class(sel)
            dev_g = sum(int(r[1]) == REMASC_GENUINE for r in dev)
            dev_r = len(dev) - dev_g
            flag = "  <- no selection data" if dev_g == 0 or dev_r == 0 else ""
            print(f"{','.join(c):<12}{len(sel) - sum(int(r[1]) == REMASC_REPLAYED for r in sel):>9}"
                  f"{sum(int(r[1]) == REMASC_REPLAYED for r in sel):>10}{m:>15}{f'{dev_g}/{dev_r}':>14}{flag}")
            worst = m if worst is None else min(worst, m)
        # Random sampling of the replays shifts the per-condition genuine need a little: keep a margin
        print(f"Binding size: {worst} -> suggested PER_CLASS={int(worst * 0.9) // 50 * 50}"
              + (f" (IDS={','.join(ids)})" if ids != sorted(n[axis]) else ""))


if __name__ == "__main__":
    main()
