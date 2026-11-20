"""
Round 3, E1 analysis: ReplayDF with acoustic genuine clips (the 13,398 originals through the RLS second hop, seed
20261119) against the unchanged replays. EER per detector (3 seeds), cluster bootstrap over the 109 setups (as C1a:
1,000 resamples, seed 20261114, seeds pooled; an original's weight is the mean count of the setups that replayed it).
Check: the replay scores must equal those of C1a / the C1a diagnostic. Interpretation rule (fixed before the run,
revision3/PLAN.md): control - RLS >= 10 pp -> ReplayDF supports the loudspeaker claim (abstract); <= 5 pp -> it is a
test of the acoustic path, not the loudspeaker (leaves the abstract); in between: both numbers, no headline.
  btp7thSem/bin/python revision3/e1/e1_analysis.py   (writes revision3/e1/e1.{md,json})
"""
import os
import sys
import csv
import json
import collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "revision", "step1"))
from common import seeds, Scored

B, SEED = 1000, 20261114
SB, OURS = "ecapa_sb_wavlm_L0-4_c512_trim40", "ecapa_wavlm_L0-4_c512_trim40"
SYS = {"2019 PA": seeds(SB), "2017 V2 train": seeds(f"train2017_{SB}"), "ReMASC Core": seeds(f"trainremasc_{SB}"),
       "RLS (simulation only)": seeds(f"{OURS}_rlsonly"), "Second hop only (control)": seeds(f"{OURS}_rlsonly_hop")}
COMP = [("Second hop only (control)", "RLS (simulation only)"), ("RLS (simulation only)", "ReMASC Core"),
        ("RLS (simulation only)", "2017 V2 train"), ("RLS (simulation only)", "2019 PA"), ("ReMASC Core", "2017 V2 train")]
C1A = os.path.join(ROOT, "revision2", "c1a")


def read(path):
    return {l.split()[0]: float(l.split()[2]) for l in open(path)}


def setup_weights(clips, y):
    rows = list(csv.DictReader(open(os.path.join(C1A, "meta.tsv")), delimiter="\t"))
    rep = [r for r in rows if r["label"] == "0"]
    setups = sorted({r["uid"] for r in rep}); sidx = {s: i for i, s in enumerate(setups)}
    of = {r["file_id"]: sidx[r["uid"]] for r in rep}
    used = collections.defaultdict(set)
    for r in rep:
        used[r["original"]].add(sidx[r["uid"]])
    rng = np.random.default_rng(SEED)
    rep_idx = np.array([of.get(c, -1) for c in clips])
    gen = np.flatnonzero(y == 1); gsets = [np.array(sorted(used[clips[i]])) for i in gen]
    W = []
    for _ in range(B):
        ws = np.bincount(rng.integers(len(setups), size=len(setups)), minlength=len(setups)).astype(float)
        w = np.zeros(len(clips)); m = rep_idx >= 0
        w[m] = ws[rep_idx[m]]
        w[gen] = [ws[s].mean() for s in gsets]
        W.append(w)
    return W


def main():
    items = [l.split() for l in open(os.path.join(HERE, "list.txt"))]
    clips = [i[0] for i in items]; y = np.array([int(i[1]) for i in items])
    res = {"n_genuine": int(y.sum()), "n_replay": int((y == 0).sum()), "eer": {}, "eer_c1a_studio_genuine": {},
           "replay_score_check_max_abs_diff": {}, "paired": []}
    W = setup_weights(clips, y)
    boot = {}
    for name, runs in SYS.items():
        sc, maxdiff = [], 0.0
        for run in runs:
            s = read(os.path.join(HERE, "scores", f"{run}__replaydf_acoustic.txt"))
            old_dir = "scores" if "hop" not in run else "scores_diag"
            old = read(os.path.join(C1A, old_dir, f"{run}__replaydf_bonafide.txt"))
            maxdiff = max(maxdiff, max(abs(s[c] - old[c]) for c, l in zip(clips, y) if l == 0))
            sc.append(Scored(np.array([s[c] for c in clips]), y))
            res["eer_c1a_studio_genuine"].setdefault(name, []).append(Scored(np.array([old[c] for c in clips]), y).eer())
        res["replay_score_check_max_abs_diff"][name] = round(maxdiff, 6)
        e = [x.eer() for x in sc]
        res["eer"][name] = {"mean": round(float(np.mean(e)), 2), "sd": round(float(np.std(e, ddof=1)), 2), "seeds": [round(v, 2) for v in e]}
        res["eer_c1a_studio_genuine"][name] = round(float(np.mean(res["eer_c1a_studio_genuine"][name])), 2)
        boot[name] = np.array([np.mean([x.eer(w) for x in sc]) for w in W])
    for a, b in COMP:
        d = boot[a] - boot[b]; p = 2 * min((d <= 0).mean(), (d >= 0).mean())
        res["paired"].append({"A": a, "B": b, "diff": round(res["eer"][a]["mean"] - res["eer"][b]["mean"], 2),
                              "ci": [round(float(np.percentile(d, 2.5)), 2), round(float(np.percentile(d, 97.5)), 2)],
                              "p": "< 0.002" if p == 0 else f"{p:.3f}"})
    gap = res["paired"][0]["diff"]
    res["rule"] = ("A: control - RLS >= 10 pp: ReplayDF supports the loudspeaker claim (abstract)" if gap >= 10 else
                   "B: control - RLS <= 5 pp: ReplayDF tests the acoustic path, not the loudspeaker (leaves the abstract)" if gap <= 5 else
                   "C: between 5 and 10 pp: both numbers reported, no headline")
    res["mailabs_source_format"] = json.load(open(os.path.join(HERE, "make_acoustic_genuine.json")))["mailabs_source_format"]
    json.dump(res, open(os.path.join(HERE, "e1.json"), "w"), indent=1)
    with open(os.path.join(HERE, "e1.md"), "w") as f:
        f.write(f"# E1: ReplayDF with acoustic genuine clips ({res['n_genuine']} genuine through the RLS second hop, "
                f"{res['n_replay']} replays)\n\n| Detector | EER acoustic genuine | seeds | EER studio genuine (C1a) | "
                "replay-score check (max abs diff) |\n|---|---|---|---|---|\n")
        for n in SYS:
            e = res["eer"][n]
            f.write(f"| {n} | {e['mean']:.2f} ± {e['sd']:.2f} | {', '.join(f'{v:.2f}' for v in e['seeds'])} | "
                    f"{res['eer_c1a_studio_genuine'][n]:.2f} | {res['replay_score_check_max_abs_diff'][n]} |\n")
        f.write("\n## Paired differences (cluster bootstrap over the 109 setups)\n\n| A | B | A - B | 95% CI | p |\n|---|---|---|---|---|\n")
        for r in res["paired"]:
            f.write(f"| {r['A']} | {r['B']} | {r['diff']:+.2f} | [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}] | {r['p']} |\n")
        f.write(f"\n**Rule triggered:** {res['rule']}\n\nM-AILABS originals as downloaded: {res['mailabs_source_format']}\n")
    print(open(os.path.join(HERE, "e1.md")).read())


if __name__ == "__main__":
    main()
