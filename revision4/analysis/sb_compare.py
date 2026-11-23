"""
Round 4: SpeechBrain-ECAPA reruns (revision4/scores) against our-ECAPA runs, for every simulation-only row that has
all 3 SB seeds. EER mean +- sd on 2017 V2 Eval, ReMASC Eval and 2021 PA (trim, notrim); 2017 V2 Eval Delta vs full RLS
and vs linear response only (paired cluster bootstrap, revision3/rcommon.py).
  btp7thSem/bin/python revision4/analysis/sb_compare.py   (writes revision4/analysis/sb_compare.{md,json})
"""
import os
import sys
import json

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "revision3"))
import rcommon
from rcommon import seeds, OURS, SB, eer_stats, paired
rcommon.DIRS.insert(0, os.path.join(ROOT, "revision4", "scores"))

TESTS = ["2017_eval", "remasc_eval", "2021pa_hidden_trim", "2021pa_hidden_notrim"]
PARTS = {"full RLS": "", "linear only": "_lin", "hop only": "_hop", "non-linearity only": "_non",
         "linear + non-linearity": "_linnon", "spline control (300-7000 Hz)": "_spl", "spline control (80-7000 Hz)": "_spl_b80",
         "bass only": "_bas", "treble only": "_tre", "resonances only": "_pea", "bass + treble": "_bastre",
         "high-pass": "_hig", "RawBoost instead": "_rawboost", "small ranges": "_p4small", "large ranges": "_p4large"}
# references (any number of seeds available so far), full name templates: {B} = SB or OURS base name
REFS = {"2017 V2 train (360k)": "train2017_{B}_ep120", "2017 V2 train + dev (360k)": "train2017_{B}_trainplusdev_ep77",
        "2019 PA, quality A only": "{B}_e2qA", "2019 PA, quality B only": "{B}_e2qB", "2019 PA, quality C only": "{B}_e2qC",
        "2019 PA + RLS": "{B}_rlsadd", "ReMASC Core + RLS": "trainremasc_{B}_rlsadd", "2019 PA + RawBoost": "{B}_rawboostaug",
        "Sim. only from ReMASC genuine": "trainremasc_{B}_rlsonly"}
VS_LINEAR = ["spline control (300-7000 Hz)", "spline control (80-7000 Hz)", "bass only", "treble only", "resonances only",
             "bass + treble", "high-pass"]


def have(runs, test="2017_eval"):
    try:
        [rcommon.read(r, test) for r in runs]
        return True
    except FileNotFoundError:
        return False


def main():
    sb = lambda s: seeds(f"{SB}_rlsonly{s}")
    full, lin = sb(""), sb("_lin")
    res = {}
    for name, suf in PARTS.items():
        r = sb(suf)
        if not have(r):
            continue
        row = {"sb": {t: eer_stats(r, t) for t in TESTS if have(r, t)}}
        o = seeds(f"{OURS}_rlsonly{suf}")
        if have(o):
            row["ours"] = {t: eer_stats(o, t) for t in TESTS if have(o, t)}
        if suf:
            row["vs_full"] = paired(r, full, "2017_eval")
        if name in VS_LINEAR:
            row["vs_linear"] = {t: paired(r, lin, t) for t in ("2017_eval", "remasc_eval")}
        res[name] = row
    for name, tpl in REFS.items():
        r = [x for x in seeds(tpl.format(B=SB)) if have([x])]
        if not r:
            continue
        row = {"sb": {t: eer_stats(r, t) for t in TESTS if have(r, t)}, "vs_full": paired(r, full, "2017_eval")}
        o = seeds(tpl.format(B=OURS))
        if have(o):
            row["ours"] = {t: eer_stats(o, t) for t in TESTS if have(o, t)}
        res[f"{name} [{len(r)} seed(s)]"] = row
    json.dump(res, open(os.path.join(HERE, "sb_compare.json"), "w"), indent=1)
    m = lambda e: (f"{e['mean']:.2f} ± {e['sd']:.2f}" if e['sd'] is not None else f"{e['mean']:.2f}") if e else ""
    f2 = lambda d: f"{d['diff']:+.2f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}] p={d['p']}"
    with open(os.path.join(HERE, "sb_compare.md"), "w") as f:
        f.write("# SB vs ours, simulation only (3 seeds)\n\n| Row | SB 2017 | ours 2017 | SB ReMASC | ours ReMASC | SB 2021 trim | ours 2021 trim | SB 2021 notrim | Δ vs full (SB, 2017) | Δ vs linear (SB, 2017) | Δ vs linear (SB, ReMASC) |\n|---|---|---|---|---|---|---|---|---|---|---|\n")
        for n, r in res.items():
            s, o = r["sb"], r.get("ours", {})
            f.write(f"| {n} | {m(s.get('2017_eval'))} | {m(o.get('2017_eval'))} | {m(s.get('remasc_eval'))} | {m(o.get('remasc_eval'))} | "
                    f"{m(s.get('2021pa_hidden_trim'))} | {m(o.get('2021pa_hidden_trim'))} | {m(s.get('2021pa_hidden_notrim'))} | "
                    f"{f2(r['vs_full']) if 'vs_full' in r else ''} | {f2(r['vs_linear']['2017_eval']) if 'vs_linear' in r else ''} | "
                    f"{f2(r['vs_linear']['remasc_eval']) if 'vs_linear' in r else ''} |\n")
    print(open(os.path.join(HERE, "sb_compare.md")).read())


if __name__ == "__main__":
    main()
