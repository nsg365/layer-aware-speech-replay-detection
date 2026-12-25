"""
Spoofing-aware speaker verification (SASV) with replay attacks: a pretrained speaker-verification
(ASV) model alone, and cascaded with the replay detectors (countermeasures, CM) trained here.

ASV: SpeechBrain ECAPA-TDNN trained on VoxCeleb (speechbrain/spkrec-ecapa-voxceleb), not trained
further. A speaker is enrolled with the mean embedding of some of their genuine clips; a trial is
scored by the cosine similarity between the enrolment and the test clip. Trials are
  target      another genuine clip of the claimed speaker (should be accepted)
  non-target  a genuine clip of a different speaker (should be rejected)
  spoof       a replay of the claimed speaker (should be rejected)
and three EERs are reported: SV-EER (target vs non-target), SPF-EER (target vs spoof) and SASV-EER
(target vs both), plus the share of replays the ASV accepts at its SV-EER threshold.

Datasets (each optional):
  ReMASC eval   speakers with more than --enrol genuine clips; --enrol random genuine clips each
                are the enrolment, the rest are target trials (the ReMASC detectors never saw
                these 11 speakers). Speaker 0 (TTS, replays only) has no enrolment.
  2017 V2 eval  same construction; speakers with only 10 genuine clips act as non-targets only.
  2019 PA dev   the official ASV protocol (enrolment lists and trials).

Cascade: with --cm_scores_dir (per-clip scores from eval_ecapa.py --scores_dir) and --cm_models,
a trial is accepted only if the CM also calls it genuine. Two CM thresholds: 0.5 on the CM's
genuine probability (fixed in advance) and the CM's EER threshold on this test set (oracle; an upper
bound, since it uses the test labels).

--calibrate chooses the thresholds on held-out data instead of the test set:
  ASV  the SV-EER threshold on the 8 held-out ReMASC Core speakers (never used to train any CM),
       used for every test set;
  CM   on the held-out data of the CM's own training corpus, given as --cm_models name:devkey
       (scores <name>__<devkey>.txt, e.g. remasc_core_dev, 2017_dev, 2019_dev): its EER threshold
       there ("dev EER") and the threshold that rejects 5% of its genuine clips there ("dev 5% FRR").

Speaker embeddings are cached in outputs/spk_emb/, so reruns with other CMs take seconds.
--trial_scores_dir writes every trial's ASV score, for per-attack analyses combined with CM score files.
"""
import os
import json
import argparse
import collections
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from sklearn.metrics import roc_curve

from utils.audio import load_wav

REMASC_GENUINE, REMASC_REPLAYED = 2, 3
BLOCKED = -1e9  # trial score when the CM rejects the trial


# ----------------------------------------------------------------------------------------------
# Trial lists: clips {file_id: path}, enrolment {model: [file_id]}, trials [(model, file_id, kind)]
# ----------------------------------------------------------------------------------------------

def per_speaker_trials(speakers, enrol, seed):
    """
    speakers: {speaker: {"genuine": [(file_id, path)], "replayed": [...]}}. Speakers with more than
    `enrol` genuine clips get a model; all genuine clips of other speakers are their non-targets.
    """
    rng = np.random.default_rng(seed)
    clips, enrolment, trials = {}, {}, []
    for spk, c in speakers.items():
        for fid, path in c["genuine"] + c["replayed"]:
            clips[fid] = path
    models = sorted(s for s, c in speakers.items() if len(c["genuine"]) > enrol)
    for spk in models:
        gen = sorted(fid for fid, _ in speakers[spk]["genuine"])
        chosen = set(rng.choice(len(gen), size=enrol, replace=False))
        enrolment[spk] = [gen[i] for i in sorted(chosen)]
        trials += [(spk, gen[i], "target") for i in range(len(gen)) if i not in chosen]
        trials += [(spk, fid, "spoof") for fid, _ in speakers[spk]["replayed"]]
        for other, c in speakers.items():
            if other != spk:
                trials += [(spk, fid, "nontarget") for fid, _ in c["genuine"]]
    used = {fid for fids in enrolment.values() for fid in fids} | {t[1] for t in trials}
    return {fid: p for fid, p in clips.items() if fid in used}, enrolment, trials


def remasc_trials(remasc_dir, enrol, seed, subset="eval", keep=None):
    speakers = collections.defaultdict(lambda: {"genuine": [], "replayed": []})
    with open(os.path.join(remasc_dir, subset, "meta.csv")) as f:
        for line in f:
            r = [x.strip() for x in line.split(",")]
            if len(r) < 9 or not r[0] or not r[1].isdigit() or int(r[1]) not in (REMASC_GENUINE, REMASC_REPLAYED):
                continue
            if keep is not None and int(r[2]) not in keep:
                continue
            kind = "genuine" if int(r[1]) == REMASC_GENUINE else "replayed"
            speakers[r[2]][kind].append((r[0], os.path.join(remasc_dir, subset, "wav", f"{r[0]}.wav")))
    return per_speaker_trials(speakers, enrol, seed)


def trials_2017(audio_dir, protocol, enrol, seed):
    speakers = collections.defaultdict(lambda: {"genuine": [], "replayed": []})
    with open(protocol) as f:
        for line in f:
            p = line.split()
            fid = os.path.splitext(p[0])[0]
            speakers[p[2]]["genuine" if p[1] == "genuine" else "replayed"].append(
                (fid, os.path.join(audio_dir, p[0])))
    return per_speaker_trials(speakers, enrol, seed)


def trials_2021(root, spec, enrol, seed):
    """
    2021 PA hidden subset spec 'subset:trim|notrim', trials built per speaker as for 2017 (no official
    enrolment needed): speaker, trial and key columns of keys/PA/CM/trial_metadata.txt.
    """
    from eval_ecapa import pa2021_audio_dir
    subset, _, trim = spec.partition(":")
    audio = pa2021_audio_dir(root)
    speakers = collections.defaultdict(lambda: {"genuine": [], "replayed": []})
    with open(os.path.join(root, "keys", "PA", "CM", "trial_metadata.txt")) as f:
        for line in f:
            p = line.split()
            if len(p) >= 12 and p[11] == subset and (not trim or p[10] == trim):
                speakers[p[0]]["genuine" if p[9] == "bonafide" else "replayed"].append(
                    (p[1], os.path.join(audio, f"{p[1]}.flac")))
    return per_speaker_trials(speakers, enrol, seed)


def trials_2019_dev(pa_dir):
    audio = os.path.join(pa_dir, "ASVspoof2019_PA_dev", "flac")
    proto = os.path.join(pa_dir, "ASVspoof2019_PA_asv_protocols")
    enrolment, trials = {}, []
    for gender in ("male", "female"):
        with open(os.path.join(proto, f"ASVspoof2019.PA.asv.dev.{gender}.trn.txt")) as f:
            for line in f:
                model, utts = line.split()
                enrolment[model] = utts.split(",")
        with open(os.path.join(proto, f"ASVspoof2019.PA.asv.dev.{gender}.trl.txt")) as f:
            for line in f:
                model, fid, _, _, kind = line.split()
                trials.append((model, fid, kind))
    fids = {fid for v in enrolment.values() for fid in v} | {t[1] for t in trials}
    return {fid: os.path.join(audio, f"{fid}.flac") for fid in fids}, enrolment, trials


# ----------------------------------------------------------------------------------------------
# Speaker embeddings
# ----------------------------------------------------------------------------------------------

class ClipDataset(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        fid, path = self.items[idx]
        try:
            y = load_wav(path)
        except Exception:
            y = np.zeros(16000, dtype=np.float32)
        if len(y) < 1600:
            y = np.pad(y, (0, 1600 - len(y)))
        return fid, torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))


def collate(batch):
    fids, wavs = zip(*batch)
    n = max(len(w) for w in wavs)
    out = torch.zeros(len(wavs), n)
    for i, w in enumerate(wavs):
        out[i, :len(w)] = w
    return list(fids), out, torch.tensor([len(w) / n for w in wavs])


def load_speaker_model(device):
    try:
        from speechbrain.inference.speaker import EncoderClassifier
    except ImportError:
        from speechbrain.pretrained import EncoderClassifier
    return EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                          savedir="outputs/pretrained/spkrec-ecapa-voxceleb",
                                          run_opts={"device": str(device)})


def embeddings(clips, cache, device, batch_size, num_workers):
    """{file_id: L2-normalised speaker embedding}, cached in an .npz file."""
    emb = {}
    if os.path.exists(cache):
        data = np.load(cache)
        emb = dict(zip(data["ids"], data["emb"]))
    todo = sorted(fid for fid in clips if fid not in emb)
    if todo:
        model = load_speaker_model(device)
        loader = DataLoader(ClipDataset([(fid, clips[fid]) for fid in todo]), batch_size=batch_size,
                            num_workers=num_workers, collate_fn=collate)
        with torch.no_grad():
            for fids, wavs, lens in tqdm(loader, desc=f"speaker embeddings ({os.path.basename(cache)})"):
                e = model.encode_batch(wavs.to(device), lens.to(device)).squeeze(1).cpu().numpy()
                for fid, v in zip(fids, e):
                    emb[fid] = v / np.linalg.norm(v)
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        ids = sorted(emb)
        np.savez(cache, ids=np.array(ids), emb=np.stack([emb[i] for i in ids]))
    return emb


# ----------------------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------------------

def eer_threshold(pos, neg):
    """EER (%) and its threshold for scores where pos should be higher than neg (ties handled)."""
    labels = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    fpr, tpr, thr = roc_curve(labels, np.r_[pos, neg])
    fnr = 1 - tpr
    i = np.argmin(np.abs(fnr - fpr))
    return 50.0 * (fpr[i] + fnr[i]), thr[i]


def sasv_metrics(scores, kinds, asv_threshold=None):
    """SV-, SPF- and SASV-EER (%) and the shares accepted at the ASV's SV-EER threshold."""
    tar, non, spf = (scores[kinds == k] for k in ("target", "nontarget", "spoof"))
    sv, thr = eer_threshold(tar, non)
    thr = thr if asv_threshold is None else asv_threshold
    out = {"sv_eer": sv, "spf_eer": eer_threshold(tar, spf)[0],
           "sasv_eer": eer_threshold(tar, np.r_[non, spf])[0],
           "target_accepted": 100.0 * np.mean(tar >= thr), "nontarget_accepted": 100.0 * np.mean(non >= thr),
           "spoof_accepted": 100.0 * np.mean(spf >= thr)}
    return {k: round(float(v), 2) for k, v in out.items()}, thr


def read_cm_scores(path):
    out = {}
    with open(path) as f:
        for line in f:
            fid, _, sc = line.split()
            out[fid] = float(sc)
    return out


def cm_dev_thresholds(path):
    """CM thresholds from its held-out data (clip scores with labels): EER and 5% genuine rejection."""
    data = np.loadtxt(path, usecols=(1, 2))
    gen, rep = data[data[:, 0] == 1, 1], data[data[:, 0] == 0, 1]
    return {"dev EER": float(eer_threshold(gen, rep)[1]), "dev 5% FRR": float(np.percentile(gen, 5))}


def run(name, key, clips, enrolment, trials, args, device, results, calib=None):
    """Scores one dataset; calib = (ASV threshold, {cm: {label: CM threshold}}) from held-out data."""
    absent = {fid for fid, path in clips.items() if not os.path.exists(path)}
    if absent:
        print(f"WARNING ({name}): {len(absent)} audio files not found (e.g. {clips[next(iter(absent))]}); "
              "their trials and enrolments are dropped")
        clips = {f: p for f, p in clips.items() if f not in absent}
        enrolment = {m: [f for f in fids if f not in absent] for m, fids in enrolment.items()}
        enrolment = {m: fids for m, fids in enrolment.items() if fids}
        trials = [t for t in trials if t[1] not in absent and t[0] in enrolment]
    emb = embeddings(clips, f"outputs/spk_emb/{key}.npz", device, args.batch_size, args.num_workers)
    centroids = {m: np.mean([emb[f] for f in fids], axis=0) for m, fids in enrolment.items()}
    centroids = {m: c / np.linalg.norm(c) for m, c in centroids.items()}
    asv = np.array([float(centroids[m] @ emb[f]) for m, f, _ in trials])
    kinds = np.array([k for _, _, k in trials])
    if args.trial_scores_dir:
        os.makedirs(args.trial_scores_dir, exist_ok=True)
        with open(os.path.join(args.trial_scores_dir, f"{key}.txt"), "w") as f:
            for (m, fid, kind), s in zip(trials, asv):
                f.write(f"{m} {fid} {kind} {s:.6f}\n")
    counts = collections.Counter(kinds)
    print(f"\n=== {name}: {len(enrolment)} enrolled models | trials: {counts['target']} target, "
          f"{counts['nontarget']} non-target, {counts['spoof']} spoof")
    asv_metrics, asv_thr = sasv_metrics(asv, kinds)
    entry = {"models": len(enrolment), "trials": dict(counts), "asv_only": asv_metrics, "cascade": {}}
    header = f"{'system':<64}{'SV-EER':>8}{'SPF-EER':>9}{'SASV-EER':>10}{'tar acc':>9}{'spoof acc':>11}"
    print(header)
    show = lambda label, m: print(f"{label:<64}{m['sv_eer']:>8.2f}{m['spf_eer']:>9.2f}{m['sasv_eer']:>10.2f}"
                                  f"{m['target_accepted']:>9.2f}{m['spoof_accepted']:>11.2f}")
    show("ASV alone", asv_metrics)
    if calib:
        entry["asv_only_calibrated"], _ = sasv_metrics(asv, kinds, asv_threshold=calib[0])
        show("ASV alone (ASV threshold from held-out ReMASC speakers)", entry["asv_only_calibrated"])

    for cm in [c.split(":")[0] for c in args.cm_models or []]:
        path = os.path.join(args.cm_scores_dir, f"{cm}__{key}.txt")
        if not os.path.exists(path):
            print(f"  (no CM scores for {cm} on {key}: {path})")
            continue
        cm_scores = read_cm_scores(path)
        missing = sum(f not in cm_scores for _, f, _ in trials)
        if missing:
            print(f"  ({cm}: {missing} trial clips have no CM score; skipped)")
            continue
        cm_trial = np.array([cm_scores[f] for _, f, _ in trials])
        cm_eer, cm_thr = eer_threshold(cm_trial[kinds == "target"], cm_trial[kinds == "spoof"])
        e = {"cm_spf_eer": round(float(cm_eer), 2)}
        for label, thr in (("thr0.5", 0.5), ("oracle", cm_thr)):
            fused = np.where(cm_trial >= thr, asv, BLOCKED)
            e[label], _ = sasv_metrics(fused, kinds, asv_threshold=asv_thr)
            show(f"ASV + {cm} (CM {label})"[:63], e[label])
        for label, thr in (calib[1].get(cm, {}).items() if calib else ()):
            fused = np.where(cm_trial >= thr, asv, BLOCKED)
            e[label], _ = sasv_metrics(fused, kinds, asv_threshold=calib[0])
            e[label]["cm_threshold"] = round(thr, 6)
            show(f"ASV + {cm} (calibrated, CM {label})"[:63], e[label])
        print(f"{'':<4}CM alone, target vs spoof EER: {cm_eer:.2f}%")
        entry["cascade"][cm] = e
    results[key] = entry
    return asv_thr


def main():
    parser = argparse.ArgumentParser(description="Speaker verification with replay attacks, alone and with a CM")
    parser.add_argument("--remasc_dir", default=None, help="ReMASC_16k (uses its eval set)")
    parser.add_argument("--audio_2017", default=None, help="2017 V2 eval wav directory")
    parser.add_argument("--protocol_2017", default=None, help="2017 V2 eval protocol")
    parser.add_argument("--pa2019_dir", default=None, help="ASVspoof2019_PA/PA (uses the dev ASV protocol)")
    parser.add_argument("--pa2021_dir", default=None, help="ASVspoof2021_PA root (uses the two hidden subsets)")
    parser.add_argument("--skip_2019", action="store_true", help="Do not score 2019 PA dev even if --pa2019_dir is set")
    parser.add_argument("--enrol", type=int, default=10, help="Genuine enrolment clips per speaker (ReMASC, 2017)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cm_scores_dir", default="outputs/cm_scores")
    parser.add_argument("--cm_models", nargs="*", default=None,
                        help="Checkpoint names whose scores (<name>__<test>.txt) are in --cm_scores_dir; "
                             "name:devkey also names the CM's held-out scores for --calibrate")
    parser.add_argument("--calibrate", action="store_true",
                        help="Also choose thresholds on held-out data (needs --remasc_dir and name:devkey CMs)")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--out_json", default="outputs/sasv_results.json")
    parser.add_argument("--trial_scores_dir", default=None,
                        help="Write per-trial ASV scores here as <test>.txt (model, clip, kind, cosine score)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {"enrol": args.enrol, "seed": args.seed}
    calib = None
    if args.calibrate:
        if not args.remasc_dir:
            parser.error("--calibrate needs --remasc_dir (the ASV threshold comes from held-out ReMASC Core speakers)")
        from train_ecapa import remasc_core_speakers
        held_out = remasc_core_speakers(args.remasc_dir)[1]
        asv_thr = run("ReMASC Core, held-out speakers (calibration)", "remasc_core_dev",
                      *remasc_trials(args.remasc_dir, args.enrol, args.seed, "core", held_out), args, device, results)
        cm_thr = {}
        for spec in args.cm_models or []:
            if ":" in spec:
                cm, devkey = spec.split(":")
                cm_thr[cm] = cm_dev_thresholds(os.path.join(args.cm_scores_dir, f"{cm}__{devkey}.txt"))
                print(f"  {cm}: CM thresholds from {devkey}: " +
                      ", ".join(f"{k} {v:.4f}" for k, v in cm_thr[cm].items()))
        calib = (asv_thr, cm_thr)
        results["calibration"] = {"asv_threshold": round(float(asv_thr), 6),
                                  "cm_thresholds": {k: {l: round(t, 6) for l, t in v.items()} for k, v in cm_thr.items()}}
        print(f"  ASV threshold (SV-EER on held-out ReMASC speakers): {asv_thr:.4f}")
    if args.remasc_dir:
        run("ReMASC eval", "remasc_eval", *remasc_trials(args.remasc_dir, args.enrol, args.seed), args, device,
            results, calib)
    if args.audio_2017 and args.protocol_2017:
        run("ASVspoof 2017 V2 eval", "2017_eval", *trials_2017(args.audio_2017, args.protocol_2017, args.enrol,
                                                               args.seed), args, device, results, calib)
    if args.pa2021_dir:
        for spec in ("hidden:trim", "hidden:notrim"):
            run(f"ASVspoof 2021 PA {spec}", f"2021pa_{spec.replace(':', '_')}",
                *trials_2021(args.pa2021_dir, spec, args.enrol, args.seed), args, device, results, calib)
    if args.pa2019_dir and not args.skip_2019:
        run("ASVspoof 2019 PA dev (official ASV protocol)", "2019_dev", *trials_2019_dev(args.pa2019_dir),
            args, device, results, calib)
    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {args.out_json}")


if __name__ == "__main__":
    main()
