"""
Round 2, C1a analysis: the four Table 6 detectors (3 seeds) on ReplayDF bona fide replays (26,160 recordings, 109
loudspeaker-microphone setups) against their M-AILABS originals (13,398 clips, the genuine class). EER per detector;
cluster bootstrap over the 109 setups for the paired differences (1,000 resamples, seeds pooled, as in the paper):
a resample weights each replay by its setup's count and each original by the mean count of the setups that replayed
it (so all weights are 1 without resampling). EER per language and per setup (that setup's replays against their
own originals). Diagnostic (run_c1a_diag.sh, added after the first result): the RLS part-ablation checkpoints of
Table 5, among them the second-hop-only control (room + microphone, no loudspeaker), and clip properties as scores.
No threshold is set on these data.
  btp7thSem/bin/python revision2/c1a/c1a_analysis.py   (writes revision2/c1a/c1a.{md,json})
"""
import os
import sys
import csv
import json
import collections
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "revision", "step1"))
from common import seeds, Scored

OUT = os.path.dirname(os.path.abspath(__file__))
B, SEED = 1000, 20261114
SB = "ecapa_sb_wavlm_L0-4_c512_trim40"
SYS = {"2019 PA": seeds(SB), "2017 V2 train": seeds(f"train2017_{SB}"), "ReMASC Core": seeds(f"trainremasc_{SB}"),
       "RLS (simulation only)": seeds("ecapa_wavlm_L0-4_c512_trim40_rlsonly")}
DIAG = {"RLS: second hop only (control)": seeds("ecapa_wavlm_L0-4_c512_trim40_rlsonly_hop"),
        "RLS: non-linearity only": seeds("ecapa_wavlm_L0-4_c512_trim40_rlsonly_non"),
        "RLS: linear response only": seeds("ecapa_wavlm_L0-4_c512_trim40_rlsonly_lin")}
COMP = [("RLS (simulation only)", "2019 PA"), ("RLS (simulation only)", "2017 V2 train"), ("RLS (simulation only)", "ReMASC Core"),
        ("ReMASC Core", "2017 V2 train"), ("ReMASC Core", "2019 PA"),
        ("RLS (simulation only)", "RLS: second hop only (control)"), ("RLS: linear response only", "RLS: second hop only (control)"),
        ("RLS (simulation only)", "RLS: linear response only")]
PROPS = ["duration", "rms_db", "peak_db", "noise_floor_db"]


def main():
    rows = list(csv.DictReader(open(os.path.join(OUT, "meta.tsv")), delimiter="\t"))
    clips = [r["file_id"] for r in rows]
    y = np.array([int(r["label"]) for r in rows])
    rep = [r for r in rows if r["label"] == "0"]
    setups = sorted({r["uid"] for r in rep}); sidx = {s: i for i, s in enumerate(setups)}
    cidx = {c: i for i, c in enumerate(clips)}
    setup_of = np.full(len(clips), -1); setup_of[[cidx[r["file_id"]] for r in rep]] = [sidx[r["uid"]] for r in rep]
    # originals: which setups replayed them
    orig_setups = collections.defaultdict(set)
    for r in rep:
        orig_setups[r["original"]].add(sidx[r["uid"]])
    gen = np.flatnonzero(y == 1)
    gen_sets = [np.array(sorted(orig_setups[clips[i]])) for i in gen]
    lang_of = {}
    for r in rep:
        lang_of[r["file_id"]] = r["language"]; lang_of[r["original"]] = r["language"]
    lang = np.array([lang_of[c] for c in clips])
    spk_of_setup = {r["uid"]: r["speaker"] for r in rep}; mic_of_setup = {r["uid"]: r["mic"] for r in rep}

    scores = {}
    for name, runs in {**SYS, **DIAG}.items():
        per = []
        for run in runs:
            d = "scores" if name in SYS else "scores_diag"
            sc = {l.split()[0]: float(l.split()[2]) for l in open(os.path.join(OUT, d, f"{run}__replaydf_bonafide.txt"))}
            per.append(np.array([sc[c] for c in clips]))
        scores[name] = per

    rng = np.random.default_rng(SEED)
    W = []
    for _ in range(B):
        ws = np.bincount(rng.integers(len(setups), size=len(setups)), minlength=len(setups)).astype(float)
        w = np.zeros(len(clips))
        rm = setup_of >= 0
        w[rm] = ws[setup_of[rm]]
        w[gen] = [ws[s].mean() for s in gen_sets]
        W.append(w)

    res = {"n_genuine": int((y == 1).sum()), "n_replay": int((y == 0).sum()), "n_setups": len(setups),
           "eer": {}, "per_language": {}, "per_setup": {}, "paired": []}
    boot, setup_eer = {}, {}
    for name, per in scores.items():
        sc = [Scored(s, y) for s in per]
        e = [x.eer() for x in sc]
        res["eer"][name] = {"mean": round(float(np.mean(e)), 2), "sd": round(float(np.std(e, ddof=1)), 2), "seeds": [round(v, 2) for v in e]}
        boot[name] = np.array([np.mean([x.eer(w) for x in sc]) for w in W])
        res["per_language"][name] = {}
        for lg in sorted(set(lang)):
            m = lang == lg
            res["per_language"][name][lg] = round(float(np.mean([Scored(s[m], y[m]).eer() for s in per])), 2)
        se = []
        for k, u in enumerate(setups):
            m = setup_of == k
            g = np.zeros(len(clips), bool); g[gen[[k in set(s) for s in gen_sets]]] = True
            m = m | g
            se.append(float(np.mean([Scored(s[m], y[m]).eer() for s in per])))
        setup_eer[name] = np.array(se)
        q = np.percentile(se, [0, 25, 50, 75, 100])
        res["per_setup"][name] = {"min": round(q[0], 2), "q1": round(q[1], 2), "median": round(q[2], 2), "q3": round(q[3], 2),
                                  "max": round(q[4], 2), "setups_over_30": int((np.array(se) > 30).sum())}
    for a, b in COMP:
        d = boot[a] - boot[b]; p = 2 * min((d <= 0).mean(), (d >= 0).mean())
        res["paired"].append({"A": a, "B": b, "diff": round(res["eer"][a]["mean"] - res["eer"][b]["mean"], 2),
                              "ci": [round(float(np.percentile(d, 2.5)), 2), round(float(np.percentile(d, 97.5)), 2)],
                              "p": "< 0.002" if p == 0 else f"{p:.3f}"})
    # setups where RLS is worst / best (with their loudspeaker and microphone)
    order = np.argsort(setup_eer["RLS (simulation only)"])
    res["rls_worst_setups"] = [{"uid": setups[i], "speaker": spk_of_setup[setups[i]], "mic": mic_of_setup[setups[i]],
                                **{n: round(float(setup_eer[n][i]), 2) for n in SYS}} for i in order[::-1][:8]]
    res["rls_better_than_remasc_setups"] = int((setup_eer["RLS (simulation only)"] < setup_eer["ReMASC Core"]).sum())
    # clip properties as scores (diagnostic; both directions shown, since no direction is fixed in advance)
    res["properties"] = {}
    for pr in PROPS:
        v = {l.split()[0]: float(l.split()[2]) for l in open(os.path.join(OUT, "scores_diag", f"property_{pr}__replaydf_bonafide.txt"))}
        v = np.array([v[c] for c in clips])
        res["properties"][pr] = {"eer_high_is_genuine": round(Scored(v, y).eer(), 2), "eer_low_is_genuine": round(Scored(-v, y).eer(), 2)}
    json.dump(res, open(os.path.join(OUT, "c1a.json"), "w"), indent=1)

    langs = sorted(set(lang))
    with open(os.path.join(OUT, "c1a.md"), "w") as f:
        f.write(f"# C1a: ReplayDF bona fide replays vs their M-AILABS originals ({res['n_genuine']} genuine, "
                f"{res['n_replay']} replays, {len(setups)} setups)\n\n"
                "| Detector | EER mean ± sd | seeds | " + " | ".join(langs) + " |\n|---|---|---|" + "---|" * len(langs) + "\n")
        for n in {**SYS, **DIAG}:
            e = res["eer"][n]
            f.write(f"| {n} | {e['mean']:.2f} ± {e['sd']:.2f} | {', '.join(f'{v:.2f}' for v in e['seeds'])} | " +
                    " | ".join(f"{res['per_language'][n][lg]:.2f}" for lg in langs) + " |\n")
        f.write("\n## Per setup (EER of that setup's replays against their own originals; seeds averaged)\n\n"
                "| Detector | min | Q1 | median | Q3 | max | setups > 30 % |\n|---|---|---|---|---|---|---|\n")
        for n in {**SYS, **DIAG}:
            p = res["per_setup"][n]
            f.write(f"| {n} | {p['min']:.2f} | {p['q1']:.2f} | {p['median']:.2f} | {p['q3']:.2f} | {p['max']:.2f} | {p['setups_over_30']} |\n")
        f.write(f"\nRLS below ReMASC Core on {res['rls_better_than_remasc_setups']} of {len(setups)} setups.\n")
        f.write("\n## Paired differences (cluster bootstrap over setups, seeds pooled)\n\n| A | B | A - B | 95% CI | p |\n|---|---|---|---|---|\n")
        for r in res["paired"]:
            f.write(f"| {r['A']} | {r['B']} | {r['diff']:+.2f} | [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}] | {r['p']} |\n")
        f.write("\n## Clip properties as scores (EER %, both directions)\n\n| property | high = genuine | low = genuine |\n|---|---|---|\n")
        for pr, v in res["properties"].items():
            f.write(f"| {pr} | {v['eer_high_is_genuine']:.2f} | {v['eer_low_is_genuine']:.2f} |\n")
        f.write("\n## Setups where RLS is worst\n\n| setup | loudspeaker | microphone | " + " | ".join(SYS) + " |\n|---|---|---|" + "---|" * len(SYS) + "\n")
        for r in res["rls_worst_setups"]:
            f.write(f"| {r['uid']} | {r['speaker']} | {r['mic']} | " + " | ".join(f"{r[n]:.2f}" for n in SYS) + " |\n")
    print(open(os.path.join(OUT, "c1a.md")).read())


if __name__ == "__main__":
    main()
