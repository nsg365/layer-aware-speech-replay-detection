"""
Step 1a: cluster bootstrap for every head-to-head comparison the paper makes, pooled across seeds.

Resampling unit: speakers on every test set; on 2017 V2 Eval two-way (speakers x replay configurations,
a configuration being one environment-playback-recorder triple; genuine clips carry speaker weights only).
One set of B resamples per test set is shared by all systems, so differences are paired. For each
resample the EER of each seed is computed with clip weights, averaged over the seeds of the system, and
the difference A - B taken. Point estimate: the same on the full data. CI: 2.5/97.5 percentiles.
p: two-sided bootstrap, 2 x min(P(d <= 0), P(d >= 0)), reported as < 2/B when no resample crosses 0.

  btp7thSem/bin/python revision/step1/paired_bootstrap.py   (writes revision/step1/paired.{json,md})
"""
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, seeds, read_scores, TestSet, Scored

B = 1000
SEED = 20261114
OUT = os.path.join(ROOT, "revision", "step1")

SB = "ecapa_sb_wavlm_L0-4_c512_trim40"
OURS = "ecapa_wavlm_L0-4_c512_trim40"
SYS = {
    # Table 4 (SpeechBrain ECAPA and baselines)
    "ECAPA-SB 2019 PA (5)": seeds(SB, 5),
    "ECAPA-SB 2017 V2 train": seeds(f"train2017_{SB}"),
    "ECAPA-SB ReMASC Core": seeds(f"trainremasc_{SB}"),
    "ECAPA-SB ReMASC 3k": seeds(f"trainremasc_{SB}_n1507"),
    "AASIST 2017 V2 train": seeds("train2017_aasist_trim40_min360k"),
    "AASIST ReMASC Core": seeds("trainremasc_aasist_trim40_min360k"),
    "LCNN 2017 V2 train": seeds("train2017_lcnn_trim40_min360k"),
    "LCNN ReMASC Core": seeds("trainremasc_lcnn_trim40_min360k"),
    "GMM 2017 V2 train": seeds("train2017_cqccgmm_trim40"),
    "GMM ReMASC Core": seeds("trainremasc_cqccgmm_trim40"),
    # Table 6 (our ECAPA)
    "Ours 2019 PA": seeds(OURS),
    "Ours ReMASC Core": seeds(f"trainremasc_{OURS}"),
    "RLS only": seeds(f"{OURS}_rlsonly"),
    "RLS hop only (control)": seeds(f"{OURS}_rlsonly_hop"),
    "RLS linear only": seeds(f"{OURS}_rlsonly_lin"),
    "RLS linear + non-linear": seeds(f"{OURS}_rlsonly_linnon"),
    "RLS only, K=1": seeds(f"{OURS}_rlsonly_K1"),
    "RLS only, K=256": seeds(f"{OURS}_rlsonly_K256"),
    "RawBoost pseudo-replays": seeds(f"{OURS}_rlsonly_rawboost"),
    "2019 PA + RawBoost aug": seeds(f"{OURS}_rawboostaug"),
    "2019 PA + RLS": seeds(f"{OURS}_rlsadd"),
    "ReMASC Core + RLS": seeds(f"trainremasc_{OURS}_rlsadd"),
    "RLS only from ReMASC genuine": seeds(f"trainremasc_{OURS}_rlsonly"),
}
ALL4 = ("2017_eval", "remasc_eval", "2021pa_hidden_trim", "2021pa_hidden_notrim")
COMPARISONS = [  # (A, B, tests, where the paper makes the claim)
    ("ECAPA-SB ReMASC Core", "ECAPA-SB 2017 V2 train", ALL4, "Sec. 5 text, Table 4"),
    ("ECAPA-SB ReMASC Core", "ECAPA-SB 2019 PA (5)", ALL4, "Sec. 5 text, Table 4"),
    ("ECAPA-SB ReMASC 3k", "ECAPA-SB 2017 V2 train", ("2017_eval",), "Sec. 5 text (size-matched)"),
    ("AASIST ReMASC Core", "AASIST 2017 V2 train", ("2017_eval",), "Table 4, abstract"),
    ("LCNN ReMASC Core", "LCNN 2017 V2 train", ("2017_eval",), "Table 4, abstract"),
    ("GMM ReMASC Core", "GMM 2017 V2 train", ("2017_eval",), "Table 4, abstract"),
    ("RLS only", "Ours 2019 PA", ALL4, "Sec. 6, abstract"),
    ("RLS only", "Ours ReMASC Core", ("2017_eval", "remasc_eval", "2021pa_hidden_trim"), "Sec. 6 ('as good as')"),
    ("RLS only", "ECAPA-SB 2017 V2 train", ("2017_eval",), "Sec. 6 (different implementations)"),
    ("RLS hop only (control)", "Ours 2019 PA", ("2017_eval",), "Sec. 6 ('no better than 2019 PA')"),
    ("RLS linear only", "RLS only", ("2017_eval",), "Sec. 6 component ablation"),
    ("RLS linear + non-linear", "RLS only", ("2017_eval",), "Sec. 6 component ablation"),
    ("RawBoost pseudo-replays", "RLS only", ("2017_eval", "remasc_eval"), "Sec. 6 RawBoost"),
    ("RawBoost pseudo-replays", "Ours 2019 PA", ("2017_eval",), "Sec. 6 ('no better than 2019 PA')"),
    ("2019 PA + RawBoost aug", "2019 PA + RLS", ("2017_eval", "remasc_eval", "2021pa_hidden_trim"), "Sec. 6 RawBoost"),
    ("2019 PA + RLS", "Ours 2019 PA", ALL4, "Sec. 6 (2019 PA Dev scores not saved for RLS runs)"),
    ("ReMASC Core + RLS", "Ours ReMASC Core", ALL4, "Sec. 6, contributions"),
    ("RLS only from ReMASC genuine", "RLS only", ("2017_eval", "remasc_eval", "2021pa_hidden_trim"), "Sec. 6 (step F)"),
    ("RLS only, K=256", "RLS only", ("2017_eval",), "Sec. 6 number of loudspeakers"),
    ("RLS only, K=1", "RLS only, K=256", ("2017_eval",), "Sec. 6 number of loudspeakers"),
]


def main():
    tests = sorted({t for _, _, ts, _ in COMPARISONS for t in ts})
    curves = {}  # (system, test) -> (point estimate, array of B resampled seed-mean EERs)
    for test in tests:
        needed = sorted({s for a, b, ts, _ in COMPARISONS if test in ts for s in (a, b)})
        loaded = {s: [read_scores(r, test) for r in SYS[s]] for s in needed}
        for s, per in loaded.items():
            if any(p is None for p in per):
                raise FileNotFoundError(f"{s} on {test}: missing score file for one of {SYS[s]}")
        clips = sorted(set.intersection(*[set(p) for per in loaded.values() for p in per]))
        ts = TestSet(test, clips)
        rng = np.random.default_rng(SEED)
        weights = [ts.resample_weights(rng, by_config=(test == "2017_eval")) for _ in range(B)]
        for s, per in loaded.items():
            sc = [Scored(np.array([p[c][1] for c in clips]), np.array([p[c][0] for c in clips])) for p in per]
            point = float(np.mean([x.eer() for x in sc]))
            boot = np.array([np.mean([x.eer(w) for x in sc]) for w in weights])
            curves[(s, test)] = (point, boot)
        print(f"{test}: {len(clips)} clips, {len(ts.spk_names)} speakers, {len(ts.cfg_names)} configurations, "
              f"{len(needed)} systems", flush=True)

    rows = []
    for a, b, tlist, where in COMPARISONS:
        for t in tlist:
            (pa, ba), (pb, bb) = curves[(a, t)], curves[(b, t)]
            d = ba - bb
            p = 2 * min((d <= 0).mean(), (d >= 0).mean())
            rows.append({"A": a, "B": b, "test": t, "where": where, "seeds_A": len(SYS[a]), "seeds_B": len(SYS[b]),
                         "eer_A": round(pa, 2), "eer_B": round(pb, 2), "diff": round(pa - pb, 2),
                         "ci_low": round(float(np.percentile(d, 2.5)), 2),
                         "ci_high": round(float(np.percentile(d, 97.5)), 2),
                         "p": float(p), "p_text": f"< {2 / B:g}" if p == 0 else f"{p:.3f}"})
    meta = {"resamples": B, "rng_seed": SEED, "unit": "speakers; speakers x replay configurations on 2017_eval",
            "pooling": "EER averaged over the seeds of each system within each resample"}
    json.dump({"meta": meta, "rows": rows}, open(os.path.join(OUT, "paired.json"), "w"), indent=1)
    with open(os.path.join(OUT, "paired.md"), "w") as f:
        f.write(f"# Paired comparisons, cluster bootstrap ({B} resamples; {meta['unit']}; seeds pooled)\n\n")
        f.write("| A | B | Test | EER A | EER B | A - B | 95% CI | p | Claim in paper |\n|---|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['A']} ({r['seeds_A']}) | {r['B']} ({r['seeds_B']}) | {r['test']} | {r['eer_A']:.2f} | "
                    f"{r['eer_B']:.2f} | {r['diff']:+.2f} | [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}] | {r['p_text']} | "
                    f"{r['where']} |\n")
    print(open(os.path.join(OUT, "paired.md")).read())


if __name__ == "__main__":
    main()
