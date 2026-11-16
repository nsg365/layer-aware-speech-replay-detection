"""
Round 2, B1 analysis: the single-device ReMASC detectors (revision2/b1/scores; one checkpoint per device, seed 0)
next to small-/large-range and full RLS (revision/p4/scores, outputs/cm_scores_logit)
(outputs/cm_scores_logit), plus EERs per 2017 V2 playback-device group (genuine clips against that group's
replays; threshold-free, because the P4 runs have no 2017 V2 Dev scores for the P3 thresholds). Same cluster bootstrap
as Step 1a (speakers; speakers x replay configurations on 2017 V2 Eval; 1,000 resamples; seeds pooled).

  btp7thSem/bin/python revision2/b1/b1_analysis.py   (writes revision2/b1/paired.{json,md})
"""
import os
import sys
import json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "revision", "step1"))
import common
from common import seeds, TestSet, Scored

B, SEED = 1000, 20261114
OUT = os.path.join(ROOT, "revision2", "b1")
P4 = os.path.join(ROOT, "revision", "p4", "scores")
B1 = os.path.join(OUT, "scores")
OURS = "ecapa_wavlm_L0-4_c512_trim40"
PB = "trainremasc_ecapa_sb_wavlm_L0-4_c512_trim40_pb{}_n1300"
SYS = {  # name -> (score directory, runs)
    "ReMASC headphones only (1 seed)": (B1, [PB.format(1)]),
    "ReMASC iPod only (1 seed)": (B1, [PB.format(2)]),
    "ReMASC SRS-X11 only (1 seed)": (B1, [PB.format(3)]),
    "ReMASC SRS-X5 only (1 seed)": (B1, [PB.format(4)]),
    "Small loudspeakers": (P4, seeds(f"{OURS}_rlsonly_p4small")),
    "Large loudspeakers": (P4, seeds(f"{OURS}_rlsonly_p4large")),
    "Full RLS": (common.SCORES, seeds(f"{OURS}_rlsonly")),
}
ALL4 = ("2017_eval",)
COMPARISONS = [(a, "Small loudspeakers", ALL4) for a in SYS if a.startswith("ReMASC")]
GROUPS = {  # 2017 V2 Eval playback devices present in Eval (as in the paper's Table 8)
    "Studio monitors": "P03 P04 P07 P09 P15 P22 P25", "PC / multimedia speakers": "P12 P14 P17 P19",
    "Laptop / tablet / phone speakers": "P08 P10 P11 P16 P18 P20 P21", "Headphones": "P05 P26",
    "Line output": "P13 P23 P24"}


def read(d, run, test):
    common.SCORES = d
    return common.read_scores(run, test)


def main():
    curves = {}
    for test in ALL4:
        loaded = {s: [read(d, r, test) for r in runs] for s, (d, runs) in SYS.items()}
        for s, per in loaded.items():
            if any(p is None for p in per):
                raise FileNotFoundError(f"{s} on {test}")
        clips = sorted(set.intersection(*[set(p) for per in loaded.values() for p in per]))
        ts = TestSet(test, clips)
        rng = np.random.default_rng(SEED)
        weights = [ts.resample_weights(rng, by_config=(test == "2017_eval")) for _ in range(B)]
        for s, per in loaded.items():
            sc = [Scored(np.array([p[c][1] for c in clips]), np.array([p[c][0] for c in clips])) for p in per]
            eers = [x.eer() for x in sc]
            curves[(s, test)] = (float(np.mean(eers)), eers, np.array([np.mean([x.eer(w) for x in sc]) for w in weights]))
        print(f"{test}: {len(clips)} clips", flush=True)
    rows = []
    for a, b, tl in COMPARISONS:
        for t in tl:
            (pa, _, ba), (pb, _, bb) = curves[(a, t)], curves[(b, t)]
            d = ba - bb
            p = 2 * min((d <= 0).mean(), (d >= 0).mean())
            rows.append({"A": a, "B": b, "test": t, "eer_A": round(pa, 2), "eer_B": round(pb, 2),
                         "diff": round(pa - pb, 2), "ci_low": round(float(np.percentile(d, 2.5)), 2),
                         "ci_high": round(float(np.percentile(d, 97.5)), 2), "p": float(p),
                         "p_text": f"< {2 / B:g}" if p == 0 else f"{p:.3f}"})
    per_seed = {f"{s} | {t}": [round(e, 2) for e in curves[(s, t)][1]] for s in SYS for t in ALL4}
    json.dump({"rows": rows, "per_seed": per_seed}, open(os.path.join(OUT, "paired.json"), "w"), indent=1)
    with open(os.path.join(OUT, "paired.md"), "w") as f:
        f.write(f"# B1: per-playback-group EERs, cluster bootstrap ({B} resamples, seeds pooled)\n\n## Mean EER (%) over 3 seeds\n\n")
        f.write("| System | " + " | ".join(ALL4) + " |\n|---|" + "---|" * len(ALL4) + "\n")
        for s in SYS:
            f.write(f"| {s} | " + " | ".join(f"{curves[(s, t)][0]:.2f}" for t in ALL4) + " |\n")
        f.write("\n## Paired differences\n\n| A | B | Test | EER A | EER B | A - B | 95% CI | p |\n|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['A']} | {r['B']} | {r['test']} | {r['eer_A']:.2f} | {r['eer_B']:.2f} | {r['diff']:+.2f} | "
                    f"[{r['ci_low']:+.2f}, {r['ci_high']:+.2f}] | {r['p_text']} |\n")
    play = {os.path.splitext(l.split()[0])[0]: l.split()[5] for l in open(os.path.join(ROOT, "protocol_V2", "ASVspoof2017_V2_eval.trl.txt"))}
    with open(os.path.join(OUT, "paired.md"), "a") as f:
        f.write("\n## 2017 V2 Eval EER (%) per playback-device group (all genuine clips against the group's replays; mean over seeds)\n\n")
        f.write("| System | " + " | ".join(GROUPS) + " |\n|---|" + "---|" * len(GROUPS) + "\n")
        for name, (d, runs) in SYS.items():
            cells = []
            for g, codes in GROUPS.items():
                e = []
                for run in runs:
                    sc = read(d, run, "2017_eval")
                    keep = [c for c, (y, _) in sc.items() if y == 1 or play.get(c) in codes.split()]
                    e.append(Scored(np.array([sc[c][1] for c in keep]), np.array([sc[c][0] for c in keep])).eer())
                cells.append(f"{np.mean(e):.2f}")
            f.write(f"| {name} | " + " | ".join(cells) + " |\n")
    print(open(os.path.join(OUT, "paired.md")).read())


if __name__ == "__main__":
    main()


def group_bootstrap():
    """Paired cluster bootstrap per 2017 V2 playback-device group (genuine clips + that group's replays)."""
    play = {os.path.splitext(l.split()[0])[0]: l.split()[5] for l in open(os.path.join(ROOT, "protocol_V2", "ASVspoof2017_V2_eval.trl.txt"))}
    loaded = {s: [read(d, r, "2017_eval") for r in runs] for s, (d, runs) in SYS.items()}
    common_clips = set.intersection(*[set(p) for per in loaded.values() for p in per])
    lines = ["\n## Per-group paired cluster bootstrap on 2017 V2 Eval (speakers x configurations, 1,000 resamples)\n",
             "| A | B | Group | EER A | EER B | A - B | 95% CI | p |", "|---|---|---|---|---|---|---|---|"]
    for g, codes in GROUPS.items():
        clips = sorted(c for c in common_clips if loaded["Full RLS"][0][c][0] == 1 or play.get(c) in codes.split())
        ts = TestSet("2017_eval", clips)
        rng = np.random.default_rng(SEED)
        weights = [ts.resample_weights(rng, by_config=True) for _ in range(B)]
        cur = {}
        for s, per in loaded.items():
            sc = [Scored(np.array([p[c][1] for c in clips]), np.array([p[c][0] for c in clips])) for p in per]
            cur[s] = (float(np.mean([x.eer() for x in sc])), np.array([np.mean([x.eer(w) for x in sc]) for w in weights]))
        for a in [n for n in SYS if n.startswith("ReMASC")]:
            d = cur[a][1] - cur["Small loudspeakers"][1]
            p = 2 * min((d <= 0).mean(), (d >= 0).mean())
            lines.append(f"| {a} | Small loudspeakers | {g} | {cur[a][0]:.2f} | {cur['Small loudspeakers'][0]:.2f} | {cur[a][0] - cur['Small loudspeakers'][0]:+.2f} | "
                         f"[{np.percentile(d, 2.5):+.2f}, {np.percentile(d, 97.5):+.2f}] | {'< 0.002' if p == 0 else f'{p:.3f}'} |")
    with open(os.path.join(OUT, "paired.md"), "a") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    group_bootstrap()
