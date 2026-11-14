"""
Step 1b: normalised minimum t-DCF (ASVspoof 2019 formulation and cost model, common.COST) next to the EER
for every row of Table 4 (training-corpus comparison) and Table 6 (RLS).

ASV: the pretrained SpeechBrain ECAPA of sasv_eval.py, per-trial scores in outputs/asv_trial_scores/.
ASV threshold: the SV-EER point on the 8 held-out ReMASC Core speakers (outputs/sasv_asv_only.json),
the same for every test set. (The official ASVspoof convention instead takes the ASV EER point of the
evaluation data itself; that is threshold setting on the test set, so it is not used here.)
CM: all clips of the test set, log-odds score files. min over CM thresholds, as for the EER.

  btp7thSem/bin/python revision/step1/tdcf_tables.py   (writes revision/step1/tdcf.{json,md})
"""
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, seeds, read_scores, Scored, asv_error_rates, min_tdcf

OUT = os.path.join(ROOT, "revision", "step1")
SB, OURS = "ecapa_sb_wavlm_L0-4_c512_trim40", "ecapa_wavlm_L0-4_c512_trim40"
T4_TESTS = ("2017_eval", "remasc_eval", "2021pa_hidden_trim", "2021pa_hidden_notrim")
T6_TESTS = ("2019_dev",) + T4_TESTS
TABLE4 = []
for model, base in [("ECAPA", SB), ("AASIST", "aasist_trim40_min360k"), ("LCNN", "lcnn_trim40_min360k"),
                    ("GMM", "cqccgmm_trim40")]:
    TABLE4 += [(model, "2019 PA", seeds(base, 5 if base == SB else 3)),
               (model, "2017 V2 train", seeds(f"train2017_{base}")),
               (model, "ReMASC, 3k", seeds(f"trainremasc_{base}_n1507")),
               (model, "ReMASC Core", seeds(f"trainremasc_{base}"))]
TABLE6 = [("Reference: 2019 PA", seeds(OURS)), ("Reference: ReMASC Core", seeds(f"trainremasc_{OURS}")),
          ("Second hop only (control)", seeds(f"{OURS}_rlsonly_hop")),
          ("Non-linearity only", seeds(f"{OURS}_rlsonly_non")),
          ("Linear response only", seeds(f"{OURS}_rlsonly_lin")),
          ("Linear + non-linearity", seeds(f"{OURS}_rlsonly_linnon")),
          ("Full RLS", seeds(f"{OURS}_rlsonly")),
          ("RawBoost instead of the loudspeaker", seeds(f"{OURS}_rlsonly_rawboost")),
          ("2019 PA + RawBoost augmentation", seeds(f"{OURS}_rawboostaug")),
          ("2019 PA + RLS", seeds(f"{OURS}_rlsadd")),
          ("ReMASC Core + RLS", seeds(f"trainremasc_{OURS}_rlsadd")),
          ("RLS only from ReMASC genuine", seeds(f"trainremasc_{OURS}_rlsonly"))]


def cell(runs, test, rates):
    eers, tdcfs = [], []
    for r in runs:
        sc = read_scores(r, test)
        if sc is None:
            return None
        y = np.array([v[0] for v in sc.values()]); s = np.array([v[1] for v in sc.values()])
        eers.append(Scored(s, y).eer()); tdcfs.append(min_tdcf(s, y, rates))
    sd = lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
    return {"seeds": len(runs), "eer": round(float(np.mean(eers)), 2), "eer_sd": round(sd(eers), 2),
            "min_tdcf": round(float(np.mean(tdcfs)), 4), "min_tdcf_sd": round(sd(tdcfs), 4)}


def main():
    thr = json.load(open(os.path.join(ROOT, "outputs", "sasv_asv_only.json")))["calibration"]["asv_threshold"]
    rates = {t: asv_error_rates(t, thr) for t in T6_TESTS}
    out = {"asv_threshold": thr, "asv_rates": {t: {"Pmiss_asv": round(float(r[0]), 4), "Pfa_asv": round(float(r[1]), 4),
                                                    "Pmiss_spoof_asv": round(float(r[2]), 4)} for t, r in rates.items()},
           "table4": [], "table6": []}
    for model, corpus, runs in TABLE4:
        out["table4"].append({"model": model, "train": corpus, "runs": runs,
                              **{t: cell(runs, t, rates[t]) for t in T4_TESTS}})
    for name, runs in TABLE6:
        out["table6"].append({"row": name, "runs": runs, **{t: cell(runs, t, rates[t]) for t in T6_TESTS}})
    json.dump(out, open(os.path.join(OUT, "tdcf.json"), "w"), indent=1)

    fmt = lambda c: "n/a" if c is None else f"{c['eer']:.2f} / {c['min_tdcf']:.3f}"
    with open(os.path.join(OUT, "tdcf.md"), "w") as f:
        f.write(f"# EER (%) / normalised min t-DCF, mean over seeds\n\nASV threshold {thr:.6f} (held-out ReMASC "
                "Core speakers). ASV error rates per test set: " +
                "; ".join(f"{t}: Pmiss {v['Pmiss_asv']}, Pfa {v['Pfa_asv']}, Pmiss_spoof {v['Pmiss_spoof_asv']}"
                          for t, v in out["asv_rates"].items()) + "\n\n## Table 4\n\n")
        f.write("| Model | Training | " + " | ".join(T4_TESTS) + " |\n|---|---|" + "---|" * len(T4_TESTS) + "\n")
        for r in out["table4"]:
            f.write(f"| {r['model']} | {r['train']} | " + " | ".join(fmt(r[t]) for t in T4_TESTS) + " |\n")
        f.write("\n## Table 6\n\n| Row | " + " | ".join(T6_TESTS) + " |\n|---|" + "---|" * len(T6_TESTS) + "\n")
        for r in out["table6"]:
            f.write(f"| {r['row']} | " + " | ".join(fmt(r[t]) for t in T6_TESTS) + " |\n")
    print(open(os.path.join(OUT, "tdcf.md")).read())


if __name__ == "__main__":
    main()
