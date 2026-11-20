"""
Round 3, E4 analysis.
 a. Per-group EER on 2017 V2 Eval (all genuine clips against one Table 8 playback group's replays, as Table 5) for the
    four single-device ReMASC detectors, now with 3 seeds (seed 0: revision2/b1; seeds 1, 2 retrained in E4).
 b. Distance between each ReMASC device's estimated response (Figure 2; revision/step1/server/audio_stats.json) and each
    2017 V2 group's estimated response (estimate_2017_groups.py): both on 200 log-spaced frequencies in 100-7000 Hz
    (linear interpolation of the 1024-point spectra), each shifted to 0 dB mean, RMS of the difference. Spearman
    correlation of distance with per-group EER over the 20 (device, group) points; 95 % interval by resampling the 20
    points (10,000 resamples, seed 20261114); two-sided permutation p (10,000 permutations).
Rule (fixed before the run): significant positive correlation -> "each device catches what resembles it" may stay in
Section 5.2; otherwise the phrase is removed everywhere.
  btp7thSem/bin/python revision3/e4/e4_analysis.py   (writes revision3/e4/e4.{md,json})
"""
import os
import sys
import json
import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(HERE))
from rcommon import read, Scored, SB

GROUPS = {"Studio monitors": "P03 P04 P07 P09 P15 P22 P25", "PC / multimedia speakers": "P12 P14 P17 P19",
          "Laptop, tablet, phone speakers": "P08 P10 P11 P16 P18 P20 P21", "Headphones": "P05 P26",
          "Line output": "P13 P23 P24"}
DEVICES = {"1": "ATH-AD700X headphones", "2": "iPod Touch", "3": "Sony SRS-X11", "4": "Sony SRS-X5"}
GRID = np.logspace(np.log10(100), np.log10(7000), 200)


def curve(freqs, db):
    c = np.interp(GRID, np.array(freqs), np.array(db))
    return c - c.mean()


def main():
    play = {os.path.splitext(l.split()[0])[0]: l.split()[5] for l in open(os.path.join(ROOT, "protocol_V2", "ASVspoof2017_V2_eval.trl.txt"))}
    rec = json.load(open(os.path.join(ROOT, "outputs", "ecapa_remasc_ablation.json")))
    res = {"per_group": {}, "overall_2017": {}, "distance": {}, "points": []}
    for d, dname in DEVICES.items():
        runs = [f"trainremasc_{SB}_pb{d}_n1300{s}" for s in ("", "_seed1", "_seed2")]
        res["per_group"][dname] = {}
        per = [read(r, "2017_eval") for r in runs]
        res["overall_2017"][dname] = {"log_odds_seeds": [round(Scored(np.array([p[c][1] for c in p]), np.array([p[c][0] for c in p])).eer(), 2) for p in per],
                                      "recorded_table4_seeds": [rec.get(r, {}).get("eer_2017_eval") for r in runs]}
        for g, codes in GROUPS.items():
            e = []
            for sc in per:
                keep = [c for c, (y, _) in sc.items() if y == 1 or play.get(c) in codes.split()]
                e.append(Scored(np.array([sc[c][1] for c in keep]), np.array([sc[c][0] for c in keep])).eer())
            res["per_group"][dname][g] = {"mean": round(float(np.mean(e)), 2), "sd": round(float(np.std(e, ddof=1)), 2), "seeds": [round(v, 2) for v in e]}
    rem = json.load(open(os.path.join(ROOT, "revision", "step1", "server", "audio_stats.json")))["remasc_device_response_estimates"]
    g17 = json.load(open(os.path.join(HERE, "groups_2017.json")))
    for d, dname in DEVICES.items():
        a = curve(rem["freqs_hz"], rem["devices"][d]["db"])
        res["distance"][dname] = {}
        for g in GROUPS:
            b = curve(g17["freqs_hz"], g17["groups"][g]["db"])
            dist = float(np.sqrt(np.mean((a - b) ** 2)))
            res["distance"][dname][g] = round(dist, 2)
            res["points"].append({"device": dname, "group": g, "distance_db": round(dist, 3), "eer": res["per_group"][dname][g]["mean"]})
    x = np.array([p["distance_db"] for p in res["points"]]); y = np.array([p["eer"] for p in res["points"]])
    rho = spearmanr(x, y).correlation
    rng = np.random.default_rng(20261114)
    boots = []
    for _ in range(10000):
        i = rng.integers(len(x), size=len(x))
        if len(set(x[i])) > 1 and len(set(y[i])) > 1:
            boots.append(spearmanr(x[i], y[i]).correlation)
    perm = np.array([spearmanr(x, rng.permutation(y)).correlation for _ in range(10000)])
    p = float((np.abs(perm) >= abs(rho)).mean())
    ci = [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)]
    res["spearman"] = {"rho": round(float(rho), 3), "ci": ci, "p_permutation": round(p, 4), "n_points": len(x)}
    sig = rho > 0 and ci[0] > 0 and p < 0.05
    res["rule"] = ("significant positive correlation: the phrase may stay in Section 5.2" if sig else
                   "no significant positive correlation: 'each device catches what resembles it' is removed everywhere")
    # also without the line-output group (no loudspeaker), as a description only (not the rule)
    m = np.array([pt["group"] != "Line output" for pt in res["points"]])
    res["spearman_without_line_output"] = {"rho": round(float(spearmanr(x[m], y[m]).correlation), 3), "n_points": int(m.sum())}
    json.dump(res, open(os.path.join(HERE, "e4.json"), "w"), indent=1)
    with open(os.path.join(HERE, "e4.md"), "w") as f:
        f.write("# E4: single-device ReMASC detectors, 3 seeds; spectral distance to the 2017 V2 groups\n\n"
                "## a. 2017 V2 Eval EER per playback group (mean ± sd over 3 seeds)\n\n| Training device | " + " | ".join(GROUPS) + " |\n|---|" + "---|" * len(GROUPS) + "\n")
        for dname, row in res["per_group"].items():
            f.write(f"| {dname} | " + " | ".join(f"{row[g]['mean']:.1f} ± {row[g]['sd']:.1f}" for g in GROUPS) + " |\n")
        f.write("\nOverall 2017 V2 Eval EER (log-odds, these 3 checkpoints) vs the Table 4 records (probability scores; seeds 1-2 were other, lost checkpoints):\n\n")
        for dname, v in res["overall_2017"].items():
            f.write(f"- {dname}: {v['log_odds_seeds']} vs recorded {v['recorded_table4_seeds']}\n")
        f.write("\n## b. RMS distance (dB, 100-7000 Hz, log grid) between ReMASC device and 2017 V2 group responses\n\n| Device | " + " | ".join(GROUPS) + " |\n|---|" + "---|" * len(GROUPS) + "\n")
        for dname, row in res["distance"].items():
            f.write(f"| {dname} | " + " | ".join(f"{row[g]:.2f}" for g in GROUPS) + " |\n")
        s = res["spearman"]
        f.write(f"\nSpearman (distance vs EER, {s['n_points']} points, a small sample): rho = {s['rho']:+.3f}, 95% CI [{s['ci'][0]:+.3f}, {s['ci'][1]:+.3f}], "
                f"permutation p = {s['p_permutation']:.4f}. Without the line-output group (16 points; description only): rho = {res['spearman_without_line_output']['rho']:+.3f}.\n\n**Rule:** {res['rule']}\n")
    print(open(os.path.join(HERE, "e4.md")).read())


if __name__ == "__main__":
    main()
