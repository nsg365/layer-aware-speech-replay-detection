"""
Revision P11 analysis: RLS with measured headphone responses (revision/p11/scores) against full parametric RLS
and the 2019 PA reference (outputs/cm_scores_logit), plus EERs on the headphone replays alone. Same cluster bootstrap
as Step 1a (speakers; speakers x replay configurations on 2017 V2 Eval; 1,000 resamples; seeds pooled).

  btp7thSem/bin/python revision/p11/p11_analysis.py   (writes revision/p11/paired.{json,md})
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
OUT = os.path.join(ROOT, "revision", "p11")
P11 = os.path.join(OUT, "scores")
OURS = "ecapa_wavlm_L0-4_c512_trim40"
SYS = {  # name -> (score directory, runs)
    "Measured headphones only": (P11, seeds(f"{OURS}_rlsonly_meas1")),
    "Half headphones, half parametric": (P11, seeds(f"{OURS}_rlsonly_meas0.5")),
    "Full RLS (parametric)": (common.SCORES, seeds(f"{OURS}_rlsonly")),
    "Ours 2019 PA": (common.SCORES, seeds(OURS)),
}
ALL4 = ("2017_eval", "remasc_eval", "2021pa_hidden_trim", "2021pa_hidden_notrim")
COMPARISONS = [(a, "Full RLS (parametric)", ALL4) for a in ("Measured headphones only", "Half headphones, half parametric")] + [
    (a, "Ours 2019 PA", ALL4) for a in ("Measured headphones only", "Half headphones, half parametric")]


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
        f.write(f"# P11: paired comparisons, cluster bootstrap ({B} resamples, seeds pooled)\n\n## Mean EER (%) over 3 seeds\n\n")
        f.write("| System | " + " | ".join(ALL4) + " |\n|---|" + "---|" * len(ALL4) + "\n")
        for s in SYS:
            f.write(f"| {s} | " + " | ".join(f"{curves[(s, t)][0]:.2f}" for t in ALL4) + " |\n")
        f.write("\n## Paired differences\n\n| A | B | Test | EER A | EER B | A - B | 95% CI | p |\n|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['A']} | {r['B']} | {r['test']} | {r['eer_A']:.2f} | {r['eer_B']:.2f} | {r['diff']:+.2f} | "
                    f"[{r['ci_low']:+.2f}, {r['ci_high']:+.2f}] | {r['p_text']} |\n")
    heads = {"2017_eval": lambda c, m: m.get(c) in ("P05", "P26"), "remasc_eval": lambda c, m: m.get(c) == "1"}
    meta = {"2017_eval": {os.path.splitext(l.split()[0])[0]: l.split()[5] for l in open(os.path.join(ROOT, "protocol_V2", "ASVspoof2017_V2_eval.trl.txt"))},
            "remasc_eval": {l.split()[0]: l.split()[4] for l in open(os.path.join(ROOT, "outputs", "meta", "remasc_eval_meta.txt")) if len(l.split()) >= 6}}
    with open(os.path.join(OUT, "paired.md"), "a") as f:
        f.write("\n## EER (%) on headphone replays only (all genuine clips against 2017 V2 P05/P26 or ReMASC ATH-AD700X replays; mean over seeds)\n\n")
        f.write("| System | 2017 V2 headphones | ReMASC headphones |\n|---|---|---|\n")
        for name, (d, runs) in SYS.items():
            cells = []
            for test, is_head in heads.items():
                e = []
                for run in runs:
                    sc = read(d, run, test)
                    keep = [c for c, (y, _) in sc.items() if y == 1 or is_head(c, meta[test])]
                    e.append(Scored(np.array([sc[c][1] for c in keep]), np.array([sc[c][0] for c in keep])).eer())
                cells.append(f"{np.mean(e):.2f}")
            f.write(f"| {name} | " + " | ".join(cells) + " |\n")
    print(open(os.path.join(OUT, "paired.md")).read())


if __name__ == "__main__":
    main()


def headphone_bootstrap():
    """Paired cluster bootstrap on the headphone-only subsets (genuine clips + headphone replays)."""
    heads = {"2017_eval": ("P05", "P26"), "remasc_eval": ("1",)}
    col = {"2017_eval": lambda l: (os.path.splitext(l.split()[0])[0], l.split()[5]),
           "remasc_eval": lambda l: (l.split()[0], l.split()[4])}
    src = {"2017_eval": os.path.join(ROOT, "protocol_V2", "ASVspoof2017_V2_eval.trl.txt"),
           "remasc_eval": os.path.join(ROOT, "outputs", "meta", "remasc_eval_meta.txt")}
    pairs = [("Measured headphones only", "Full RLS (parametric)"), ("Half headphones, half parametric", "Full RLS (parametric)")]
    lines = ["\n## Headphone-only subsets, paired cluster bootstrap (same resampling as above)\n",
             "| A | B | Subset | EER A | EER B | A - B | 95% CI | p |", "|---|---|---|---|---|---|---|---|"]
    for test, codes in heads.items():
        meta = dict(col[test](l) for l in open(src[test]) if len(l.split()) >= 6)
        loaded = {s: [read(d, r, test) for r in runs] for s, (d, runs) in SYS.items()}
        clips = sorted(c for c in set.intersection(*[set(p) for per in loaded.values() for p in per])
                       if loaded["Full RLS (parametric)"][0][c][0] == 1 or meta.get(c) in codes)
        ts = TestSet(test, clips)
        rng = np.random.default_rng(SEED)
        weights = [ts.resample_weights(rng, by_config=(test == "2017_eval")) for _ in range(B)]
        cur = {}
        for s, per in loaded.items():
            sc = [Scored(np.array([p[c][1] for c in clips]), np.array([p[c][0] for c in clips])) for p in per]
            cur[s] = (float(np.mean([x.eer() for x in sc])), np.array([np.mean([x.eer(w) for x in sc]) for w in weights]))
        for a, b_ in pairs:
            d = cur[a][1] - cur[b_][1]
            p = 2 * min((d <= 0).mean(), (d >= 0).mean())
            lines.append(f"| {a} | {b_} | {test} headphones | {cur[a][0]:.2f} | {cur[b_][0]:.2f} | {cur[a][0] - cur[b_][0]:+.2f} | "
                         f"[{np.percentile(d, 2.5):+.2f}, {np.percentile(d, 97.5):+.2f}] | {'< 0.002' if p == 0 else f'{p:.3f}'} |")
    with open(os.path.join(OUT, "paired.md"), "a") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    headphone_bootstrap()
