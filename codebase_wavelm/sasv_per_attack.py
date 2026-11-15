"""
Which replays get past the complete system? For the replays of the claimed speaker (spoof trials), the
share accepted by the speaker verification (ASV) alone and by ASV + replay detector (CM), per attack
condition: 2017 V2 Eval by playback-device type and device, 2019 PA Dev by attack (attacker distance x
replay-device quality), ReMASC Eval overall. Runs locally on the score files, no audio or GPU.

  ASV  per-trial scores from run_sasv_trials.sh (outputs/asv_trial_scores/<test>.txt); threshold = the
       SV-EER point on the held-out ReMASC Core speakers (fixed before seeing any test set).
  CM   per-clip log-odds files (outputs/cm_scores_logit/<run>__<test>.txt). By default (--cm_frr 10) each
       detector's threshold is set so that it rejects 10% of the genuine target trials of that test set,
       so all detectors are compared at the same cost to real users (an operating point chosen with the
       test labels, as for a DET curve); --cm_frr 0 uses log-odds 0 (probability 0.5) instead, fixed in
       advance; --thresholds_from FILE reads one fixed threshold per run from a JSON file ({run: value}
       or {run: {"threshold": value, ...}}), e.g. set on a calibration set that is not a test set
       (revision/p3). Shares are averaged over the seeds.

  python codebase_wavelm/sasv_per_attack.py --out outputs/sasv_per_attack.json
"""
import os
import re
import json
import argparse
import collections
import numpy as np

B = "ecapa_sb_wavlm_L0-4_c512_trim40"
R = "ecapa_wavlm_L0-4_c512_trim40_rlsonly"
DETECTORS = collections.OrderedDict([
    ("2019 PA", [B, f"{B}_seed1", f"{B}_seed2"]),
    ("2017 V2 train", [f"train2017_{B}", f"train2017_{B}_seed1", f"train2017_{B}_seed2"]),
    ("ReMASC Core", [f"trainremasc_{B}", f"trainremasc_{B}_seed1", f"trainremasc_{B}_seed2"]),
    ("RLS (simulation only)", [R, f"{R}_seed1", f"{R}_seed2"]),
])
TYPES_2017 = collections.OrderedDict([
    ("Studio monitors", "P03 P04 P07 P09 P15 P22 P25"),
    ("PC / multimedia speakers", "P01 P02 P12 P14 P17 P19"),
    ("Laptop / tablet / phone speakers", "P06 P08 P10 P11 P16 P18 P20 P21"),
    ("Headphones", "P05 P26"),
    ("Line output (no loudspeaker)", "P13 P23 P24"),
])
DEVICE_TYPE_2017 = {p: t for t, ps in TYPES_2017.items() for p in ps.split()}
ENV_TYPES_2017 = collections.OrderedDict([
    ("Anechoic room / studio", "E01 E23"),
    ("Home", "E04 E05 E07 E08 E09 E10 E11 E12"),
    ("Office", "E13 E14 E15 E16 E17 E18 E19 E20 E21 E22"),
    ("Balcony (outdoor)", "E02 E03"),
    ("Canteen", "E06"),
    ("Analog wire (no acoustic path)", "E24 E25 E26"),
])
REC_TYPES_2017 = collections.OrderedDict([
    ("Smartphone / tablet", "R02 R04 R07 R12 R13 R14 R17 R18 R19 R20"),
    ("Studio microphone / handy recorder", "R01 R05 R09 R10 R11 R16 R21 R22 R25"),
    ("Headset / lavalier / webcam / PC input", "R03 R06 R08 R15"),
    ("Line input (no microphone)", "R23 R24"),
])


def read_asv(path):
    trials = [line.split() for line in open(path)]
    return [(m, f, k) for m, f, k, _ in trials], np.array([float(t[3]) for t in trials])


def read_cm(path):
    if not os.path.exists(path):
        return None
    return {line.split()[0]: float(line.split()[2]) for line in open(path)}


def code_names(info_path):
    names = {}
    for line in open(info_path):
        m = re.match(r"\s*([EPR]\d\d): '(.*)'", line)
        if m:
            names[m.group(1)] = m.group(2).strip()
    return names


def shares(asv, cm, mask, thr, cm_thr=0.0):
    """% of the masked trials accepted by the ASV alone and by ASV + CM (None if no CM scores)."""
    a = asv[mask] >= thr
    return 100 * a.mean(), (None if cm is None else 100 * (a & (cm[mask] >= cm_thr)).mean())


def cm_threshold(cm, kinds, args):
    """Log-odds 0, or the score below which args.cm_frr % of the genuine target trials fall."""
    return float(np.percentile(cm[kinds == "target"], args.cm_frr)) if args.cm_frr > 0 else 0.0


def analyse(test, groups, args, asv_thr):
    """groups: {name: clip -> bool} over the spoof trials; returns rows of accepted shares."""
    trials, asv = read_asv(os.path.join(args.asv_dir, f"{test}.txt"))
    clips = [f for _, f, _ in trials]
    kinds = np.array([k for _, _, k in trials])
    cms, thresholds = {}, {}
    for det, runs in DETECTORS.items():
        per_seed = []
        for run in runs:
            s = read_cm(os.path.join(args.cm_dir, f"{run}__{test}.txt"))
            if s is not None and all(f in s for f in clips):
                cm = np.array([s[f] for f in clips])
                thr = args.thresholds[run] if args.thresholds else cm_threshold(cm, kinds, args)
                per_seed.append((cm, thr))
                thresholds[run] = float(thr)
        cms[det] = per_seed
    rows = []
    for name, member in [("All targets (genuine)", "target"), ("All non-targets (impostors)", "nontarget")] + list(groups.items()):
        mask = (kinds == member) if isinstance(member, str) else np.array(
            [k == "spoof" and member(f) for f, k in zip(clips, kinds)])
        if not mask.any():
            continue
        row = {"group": name, "trials": int(mask.sum()), "asv_alone": round(shares(asv, None, mask, asv_thr)[0], 2)}
        for det, per_seed in cms.items():
            if per_seed:
                row[det] = round(float(np.mean([shares(asv, cm, mask, asv_thr, thr)[1] for cm, thr in per_seed])), 2)
        rows.append(row)
    return {"seeds": {d: len(v) for d, v in cms.items()}, "cm_thresholds": thresholds, "rows": rows}


def print_table(title, res):
    dets = [d for d in DETECTORS if res["seeds"][d]]
    print(f"\n=== {title} (% accepted; CM seeds: " + ", ".join(f"{d} {res['seeds'][d]}" for d in dets) + ")")
    print(f"{'':<46}{'trials':>7}{'ASV':>7}" + "".join(f"{d[:14]:>16}" for d in dets))
    for r in res["rows"]:
        print(f"{r['group'][:45]:<46}{r['trials']:>7}{r['asv_alone']:>7.1f}"
              + "".join(f"{r.get(d, float('nan')):>16.1f}" for d in dets))


def main():
    p = argparse.ArgumentParser(description="Per-attack acceptance of replays by ASV and ASV + CM")
    p.add_argument("--asv_dir", default="outputs/asv_trial_scores")
    p.add_argument("--cm_dir", default="outputs/cm_scores_logit")
    p.add_argument("--asv_json", default="outputs/sasv_asv_only.json", help="has the calibrated ASV threshold")
    p.add_argument("--protocol_2017", default="protocol_V2/ASVspoof2017_V2_eval.trl.txt")
    p.add_argument("--info_2017", default="Instructions_V2.txt")
    p.add_argument("--protocol_2019", default="ASVspoof2019_PA/PA/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.dev.trl.txt")
    p.add_argument("--meta_remasc", default="outputs/meta/remasc_eval_meta.txt")
    p.add_argument("--meta_2021", default="outputs/meta/pa2021_hidden_meta.txt")
    p.add_argument("--cm_frr", type=float, default=10,
                   help="Set each CM threshold to reject this %% of genuine target trials (0 = log-odds 0)")
    p.add_argument("--thresholds_from", default=None, help="JSON with one fixed CM threshold per run (overrides --cm_frr)")
    p.add_argument("--out", default="outputs/sasv_per_attack.json")
    args = p.parse_args()
    asv_thr = json.load(open(args.asv_json))["calibration"]["asv_threshold"]
    args.thresholds = None
    if args.thresholds_from:
        raw = json.load(open(args.thresholds_from))
        args.thresholds = {r: (v["threshold"] if isinstance(v, dict) else v) for r, v in raw.items()}
    out = {"asv_threshold": asv_thr, "cm_frr_percent": None if args.thresholds else args.cm_frr,
           "thresholds_from": args.thresholds_from}

    playback = {os.path.splitext(l.split()[0])[0]: l.split()[5] for l in open(args.protocol_2017)}
    names = code_names(args.info_2017)
    groups = collections.OrderedDict((t, (lambda t: lambda f: DEVICE_TYPE_2017.get(playback[f]) == t)(t))
                                     for t in TYPES_2017)
    groups.update((f"{c} {names.get(c, '')}", (lambda c: lambda f: playback[f] == c)(c))
                  for c in sorted({v for v in playback.values()}))
    groups["All replays"] = lambda f: True
    out["2017_eval"] = analyse("2017_eval", groups, args, asv_thr)
    print_table("ASVspoof 2017 V2 Eval", out["2017_eval"])
    for key, col, types, title in [("2017_eval_env", 4, ENV_TYPES_2017, "environment"),
                                   ("2017_eval_rec", 6, REC_TYPES_2017, "recording device")]:
        code = {os.path.splitext(l.split()[0])[0]: l.split()[col] for l in open(args.protocol_2017)}
        groups = collections.OrderedDict((t, (lambda cs: lambda f: code[f] in cs)(set(cs.split())))
                                         for t, cs in types.items())
        out[key] = analyse("2017_eval", groups, args, asv_thr)
        print_table(f"ASVspoof 2017 V2 Eval by {title}", out[key])

    attack = {l.split()[1]: l.split()[3] for l in open(args.protocol_2019)}
    dist = {"A": "close", "B": "medium", "C": "far"}
    qual = {"A": "high-quality", "B": "medium-quality", "C": "low-quality"}
    groups = collections.OrderedDict(
        (f"{a} (recorded {dist[a[0]]}, {qual[a[1]]} loudspeaker)", (lambda a: lambda f: attack.get(f) == a)(a))
        for a in sorted({v for v in attack.values() if v != "-"}))
    groups["All replays"] = lambda f: True
    out["2019_dev"] = analyse("2019_dev", groups, args, asv_thr)
    print_table("ASVspoof 2019 PA Dev", out["2019_dev"])

    out["remasc_eval"] = analyse("remasc_eval", {"All replays": lambda f: True}, args, asv_thr)
    print_table("ReMASC Eval", out["remasc_eval"])

    # ReMASC Eval by condition and 2021 PA hidden subsets by attack, when run_sasv_more.sh outputs exist
    if os.path.exists(args.meta_remasc):
        from train_ecapa import REMASC_NAMES
        meta = {r[0]: r for r in (l.split() for l in open(args.meta_remasc)) if len(r) >= 6}
        for key, col, names in [("remasc_eval_env", 3, "env"), ("remasc_eval_playback", 4, "playback"),
                                ("remasc_eval_recorder", 5, "recorder")]:
            codes = sorted({r[col] for r in meta.values() if r[1] == "3"})
            groups = collections.OrderedDict(
                (f"{names} {c} {REMASC_NAMES[names].get(c, '')}", (lambda c: lambda f: f in meta and meta[f][col] == c)(c))
                for c in codes)
            groups["All replays"] = lambda f: True
            out[key] = analyse("remasc_eval", groups, args, asv_thr)
            print_table(f"ReMASC Eval by {names}", out[key])
    if os.path.exists(args.meta_2021):
        meta = {r[1]: r for r in (l.split() for l in open(args.meta_2021)) if len(r) >= 12}
        for trim in ("trim", "notrim"):
            test = f"2021pa_hidden_{trim}"
            if not os.path.exists(os.path.join(args.asv_dir, f"{test}.txt")):
                continue
            for key, cols, title in [("attack", (8, 7), "attacker distance + replay device"),
                                     ("distance", (8,), "attacker-to-talker distance"),
                                     ("device", (7,), "replay device"), ("room", (5,), "attacker room")]:
                label = lambda r: "".join(r[c] for c in cols)
                codes = sorted({label(r) for r in meta.values() if r[9] != "bonafide" and r[10] == trim})
                groups = collections.OrderedDict(
                    (f"{title} {c}", (lambda c: lambda f: f in meta and label(meta[f]) == c)(c)) for c in codes)
                groups["All replays"] = lambda f: True
                out[f"{test}_{key}"] = analyse(test, groups, args, asv_thr)
                print_table(f"ASVspoof 2021 PA hidden {trim} by {title}", out[f"{test}_{key}"])
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
