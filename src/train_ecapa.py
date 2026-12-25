"""
ECAPA-TDNN on frame-level features from early WavLM layers (frozen WavLM, run on the fly).
By default trains on ASVspoof 2019 PA, selects the best epoch on 2019 dev, then evaluates that
checkpoint zero-shot on ASVspoof 2017 V2 eval.

--train_on 2017v2 instead trains on 2017 V2 train, selects on 2017 V2 dev, and evaluates on
2017 V2 eval (real-data reference) and 2019 PA dev (real -> simulated). --init_ckpt starts from a
trained checkpoint (fine-tuning) and --train_fraction uses a class-stratified subset of the
training set. These runs use target-domain labels, so they are references, not zero-shot results.

--train_on remasc trains on ReMASC core (genuine vs replayed; 8 of its 40 speakers held out for epoch
selection) and tests on 2017 V2 eval, ReMASC eval (11 unseen speakers) and 2019 PA dev. With
--remasc_dir set, every run is additionally tested on ReMASC eval.

For the diversity ablation, --remasc_playback / --remasc_recorders / --remasc_envs restrict ReMASC
training and selection data to some playback devices, recorders or environments (only in
environment/recorder conditions that contain both genuine and replayed clips, so neither can
reveal the class), and --remasc_per_class N samples N replays and N genuine clips, equally many of
each class per environment/recorder condition, so every subset trains on the same amount.
--select_last keeps the final epoch (some subsets have no held-out-speaker clips to select on).

Waveforms are cut or repeat-padded to --max_len samples (default 4 s); training crops
long utterances at a random offset. --trim_db N first removes leading and trailing audio more
than N dB below the clip's peak, in every split (2019 PA clips are ~40% silence with longer
trailing silence for spoofs; 2017 V2 clips have almost none).

--adv_env_weight W adds domain-adversarial training (gradient reversal, Ganin et al. 2016)
against the 27 simulated 2019 PA environments: an environment classifier on the embedding,
whose reversed gradient (ramped from 0 to W) pushes the embedding to drop room information.

--rls add|only enables Random Loudspeaker Simulation (augment/rls.py): genuine training clips are
turned into pseudo-replays on the GPU by random simulated loudspeakers. 'add' adds --rls_ratio x (number
of genuine clips) pseudo-replays to the training set; 'only' trains on the genuine clips and as many
pseudo-replays, without any real replay (use --select_last to keep real replays out of model selection
too). --rls_devices K samples from a fixed bank of K loudspeakers (0 = a new one per clip), --rls_parts
picks the simulated components, and --rls_channel is the probability that any training clip also goes
through a random room/microphone channel (the control that keeps filtering itself from marking a class).

--timing_batches N trains N batches only, reports the measured time per batch and the
projected epoch time, and exits without saving anything.
"""
import os
import json
import time
import collections
import argparse
import numpy as np
import librosa
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from data.dataset import parse_protocol
from eval_cross_dataset import parse_2017_protocol
from utils.audio import load_wav
from models.ecapa import WavLMEarlyLayers, WavLMECAPA, WavLMBiResECAPA
from models.adversarial import DomainAdversary, grl_coefficient
from augment.rls import RandomLoudspeakers, PARTS as RLS_PARTS, parse_ranges
from augment.rawboost import RawBoostLnL
from eval import evaluate_eer


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_layers(spec):
    """'0-4' -> [0, 1, 2, 3, 4]; '0,2,4' -> [0, 2, 4]."""
    if "-" in spec:
        lo, hi = map(int, spec.split("-"))
        return list(range(lo, hi + 1))
    return [int(s) for s in spec.split(",")]


MIN_TRIMMED = 8000  # keep a clip untrimmed if trimming would leave under 0.5 s


class WaveformDataset(Dataset):
    """
    Fixed-length waveforms: optionally silence-trimmed at both ends, then repeat-padded if short
    or cropped if long (random offset when training). Items are (file_id, label[, env[, extra...]]);
    extra fields (e.g. the RLS pseudo-replay flag) are passed through after env.
    """
    def __init__(self, audio_dir, items, ext, max_len=64000, random_crop=False, trim_db=0):
        self.audio_dir, self.items, self.ext = audio_dir, items, ext
        self.max_len, self.random_crop, self.trim_db = max_len, random_crop, trim_db

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        file_id, label = self.items[idx][:2]
        env = self.items[idx][2] if len(self.items[idx]) > 2 else -1
        try:
            y = load_wav(os.path.join(self.audio_dir, f"{file_id}.{self.ext}"))
        except Exception:
            y = np.zeros(self.max_len, dtype=np.float32)
        if len(y) == 0:
            y = np.zeros(self.max_len, dtype=np.float32)
        if self.trim_db > 0:
            trimmed, _ = librosa.effects.trim(y, top_db=self.trim_db, frame_length=400, hop_length=160)
            if len(trimmed) >= MIN_TRIMMED:
                y = trimmed
        if len(y) < self.max_len:
            y = np.tile(y, int(np.ceil(self.max_len / len(y))))[:self.max_len]
        elif len(y) > self.max_len:
            start = np.random.randint(0, len(y) - self.max_len + 1) if self.random_crop else 0
            y = y[start:start + self.max_len]
        return (torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32)), label, env) + tuple(self.items[idx][3:])


def add_pseudo_replays(items, mode, ratio, seed):
    """
    RLS training items (file_id, label, env, pseudo): the original items ('add') or only the genuine ones
    ('only'), plus round(ratio x genuine) copies of genuine clips labelled replayed (0) with pseudo=True.
    """
    base = [(it[0], it[1], it[2] if len(it) > 2 else -1, False) for it in items]
    genuine = [b for b in base if b[1] == 1]
    if mode == "only":
        base = genuine
    rng = np.random.default_rng(seed)
    n = int(round(ratio * len(genuine)))
    idx = np.concatenate([rng.permutation(len(genuine)) for _ in range(int(np.ceil(n / len(genuine))))])[:n]
    return base + [(genuine[i][0], 0, genuine[i][2], True) for i in sorted(idx)]


def extract(extractor, wav, device):
    """Frozen WavLM features; fp16 autocast on CUDA for speed."""
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
        return extractor(wav)


def score(extractor, model, loader, device, desc, logits=False):
    """
    Bonafide scores and labels; for bi-resolution models also mean cos(e1, e2) and branch-1 attention.
    Scores are the softmax probability of the bonafide class, or with logits=True its log-odds (logit
    difference), which ranks clips the same way but does not saturate at 0 or 1, so scores do not tie.
    """
    model.eval()
    bires = isinstance(model, WavLMBiResECAPA)
    scores, labels, cos_sum, alpha_sum, n = [], [], 0.0, 0.0, 0
    with torch.no_grad():
        for wav, y, _ in tqdm(loader, desc=desc, leave=False):
            feats = extract(extractor, wav.to(device, non_blocking=True), device)
            if bires:
                out, e1, e2, alpha = model(feats, return_embeddings=True)
                cos_sum += nn.functional.cosine_similarity(e1, e2, dim=1).sum().item()
                alpha_sum += alpha[:, 0].sum().item()
            else:
                out = model(feats)
            scores.extend((out[:, 1] - out[:, 0] if logits else torch.softmax(out, dim=1)[:, 1]).cpu().numpy())
            labels.extend(np.asarray(y))
            n += wav.size(0)
    diag = {"cos_e1_e2": cos_sum / n, "attn_branch1": alpha_sum / n} if bires else {}
    return np.array(scores), np.array(labels), diag


REMASC_GENUINE, REMASC_REPLAYED = 2, 3
REMASC_DEV_EVERY = 5  # every 5th core speaker (sorted by id) is held out for epoch selection
# meta.csv columns: 0 id, 1 type, 2 speaker, 3 environment, 5 source recorder, 6 playback device,
# 7 recorder, 8 duration (s)
REMASC_ENV, REMASC_PLAYBACK, REMASC_RECORDER = 3, 6, 7
REMASC_NAMES = {
    "env": {"1": "outdoor", "2": "indoor 1", "3": "indoor 2", "4": "vehicle"},
    "playback": {"1": "ATH-AD700X headphones", "2": "iPod Touch", "3": "Sony SRS-X11", "4": "Sony SRS-X5",
                 "5": "vehicle speaker"},
    "recorder": {"1": "Google AIY", "2": "ReSpeaker 4-mic linear", "3": "ReSpeaker Core v2.0",
                 "4": "Amlogic A113X1"},
}


def remasc_rows(remasc_dir, subset, speakers=None):
    """
    meta.csv rows (lists of strings) of the genuine and replayed ReMASC recordings of a subset
    ('core' or 'eval'), optionally restricted to a set of speaker ids. Source recordings are skipped.
    """
    rows = []
    with open(os.path.join(remasc_dir, subset, "meta.csv")) as f:
        for line in f:
            r = [x.strip() for x in line.split(",")]
            if len(r) < 9 or not r[0]:
                continue
            if int(r[1]) not in (REMASC_GENUINE, REMASC_REPLAYED):
                continue
            if speakers is not None and int(r[2]) not in speakers:
                continue
            rows.append(r)
    return rows


def remasc_item(row):
    return row[0], 1 if int(row[1]) == REMASC_GENUINE else 0


def remasc_items(remasc_dir, subset, speakers=None):
    """(file_id, label) for genuine (label 1) and replayed (label 0) ReMASC recordings."""
    return [remasc_item(r) for r in remasc_rows(remasc_dir, subset, speakers)]


def remasc_cell(row):
    return row[REMASC_ENV], row[REMASC_RECORDER]


def remasc_select(rows, playback=None, recorders=None, envs=None):
    """
    Replays made with the given playback devices, and clips of both classes from the given recorders
    and environments (None = all), restricted to (environment, recorder) conditions that contain
    both genuine and replayed clips, so neither can reveal the class.
    """
    if playback is None and recorders is None and envs is None:
        return rows
    rows = [r for r in rows
            if (recorders is None or r[REMASC_RECORDER] in recorders) and (envs is None or r[REMASC_ENV] in envs)
            and (int(r[1]) == REMASC_GENUINE or playback is None or r[REMASC_PLAYBACK] in playback)]
    both = ({remasc_cell(r) for r in rows if int(r[1]) == REMASC_GENUINE}
            & {remasc_cell(r) for r in rows if int(r[1]) == REMASC_REPLAYED})
    return [r for r in rows if remasc_cell(r) in both]


def remasc_cell_capacity(rows):
    """Per (environment, recorder) condition: how many clips of each class it can give (min of the two)."""
    gen = collections.Counter(remasc_cell(r) for r in rows if int(r[1]) == REMASC_GENUINE)
    rep = collections.Counter(remasc_cell(r) for r in rows if int(r[1]) == REMASC_REPLAYED)
    return {c: min(gen[c], rep[c]) for c in gen if rep[c] > 0}


def remasc_sample(rows, per_class, seed):
    """
    per_class genuine and per_class replayed clips, with the same number of each class in every
    (environment, recorder) condition (allocated in proportion to what each condition can give).
    Raises ValueError if there are too few clips.
    """
    rng = np.random.default_rng(seed)
    cap = remasc_cell_capacity(rows)
    total = sum(cap.values())
    if total < per_class:
        raise ValueError(f"at most {total} clips per class available in class-matched conditions, "
                         f"{per_class} needed")
    cells = sorted(cap)
    share = {c: per_class * cap[c] / total for c in cells}
    n = {c: int(share[c]) for c in cells}
    for c in sorted(cells, key=lambda c: share[c] - n[c], reverse=True)[:per_class - sum(n.values())]:
        n[c] += 1
    out = []
    for kind in (REMASC_REPLAYED, REMASC_GENUINE):
        for c in cells:
            pool = [r for r in rows if int(r[1]) == kind and remasc_cell(r) == c]
            out.extend(pool[i] for i in sorted(rng.choice(len(pool), size=n[c], replace=False)))
    return out


def remasc_summary(rows):
    """Clip counts per class and per playback device / recorder / environment, for the log."""
    rep = [r for r in rows if int(r[1]) == REMASC_REPLAYED]
    count = lambda rs, col: dict(sorted(collections.Counter(r[col] for r in rs).items()))
    return (f"{len(rows) - len(rep)} genuine, {len(rep)} replayed | playback {count(rep, REMASC_PLAYBACK)} | "
            f"recorder {count(rows, REMASC_RECORDER)} | env {count(rows, REMASC_ENV)}")


def remasc_core_speakers(remasc_dir):
    """Core speaker ids split into (train, dev): every REMASC_DEV_EVERY-th sorted id goes to dev."""
    speakers = set()
    with open(os.path.join(remasc_dir, "core", "meta.csv")) as f:
        for line in f:
            r = [x.strip() for x in line.split(",")]
            if len(r) >= 9 and r[0] and int(r[1]) in (REMASC_GENUINE, REMASC_REPLAYED):
                speakers.add(int(r[2]))
    ordered = sorted(speakers)
    dev = set(ordered[::REMASC_DEV_EVERY])
    return set(ordered) - dev, dev


def stratified_subset(items, fraction, seed):
    """Class-stratified random subset (labels at index 1), same fraction per class."""
    if fraction >= 1.0:
        return items
    rng = np.random.default_rng(seed)
    keep = []
    for label in sorted({it[1] for it in items}):
        idx = [i for i, it in enumerate(items) if it[1] == label]
        n = max(1, int(round(fraction * len(idx))))
        keep.extend(rng.choice(idx, size=n, replace=False).tolist())
    return [items[i] for i in sorted(keep)]


def add_data_args(parser):
    """Data arguments shared by train_ecapa.py, train_baseline.py and train_gmm.py (see build_splits)."""
    parser.add_argument("--train_audio", required=True, help="2019 PA train flac directory")
    parser.add_argument("--train_proto", required=True)
    parser.add_argument("--dev_audio", required=True, help="2019 PA dev flac directory")
    parser.add_argument("--dev_proto", required=True)
    parser.add_argument("--audio_2017", required=True, help="2017 V2 eval wav directory")
    parser.add_argument("--protocol_2017", required=True)
    parser.add_argument("--train_on", default="2019pa", choices=["2019pa", "2017v2", "remasc"],
                        help="Training/selection data: 2019 PA train/dev, 2017 V2 train/dev, or ReMASC core")
    parser.add_argument("--remasc_dir", default=None,
                        help="Converted ReMASC root (core/, eval/); adds ReMASC eval as a test set")
    parser.add_argument("--remasc_playback", default=None,
                        help="--train_on remasc: playback device ids to keep, e.g. '1,3' (default all)")
    parser.add_argument("--remasc_recorders", default=None, help="--train_on remasc: recorder ids to keep")
    parser.add_argument("--remasc_envs", default=None, help="--train_on remasc: environment ids to keep")
    parser.add_argument("--remasc_per_class", type=int, default=0,
                        help="--train_on remasc: sample this many replayed and genuine training clips (0 = all)")
    parser.add_argument("--skip_2019_test", action="store_true", help="Do not test on 2019 PA dev at the end")
    parser.add_argument("--train_audio_2017", default=None, help="2017 V2 train wav directory (--train_on 2017v2)")
    parser.add_argument("--train_proto_2017", default=None)
    parser.add_argument("--dev_audio_2017", default=None, help="2017 V2 dev wav directory (--train_on 2017v2)")
    parser.add_argument("--dev_proto_2017", default=None)
    parser.add_argument("--trim_db", type=float, default=0,
                        help="Trim leading/trailing audio more than this many dB below the peak (0 = off, e.g. 40)")
    parser.add_argument("--max_len", type=int, default=64000, help="Samples per utterance (64000 = 4 s)")


def remasc_filter_tag(args, error):
    """The ReMASC subset filters ({'playback': ids or None, ...}) and their run-name tag, e.g. '_pb13_n1300'."""
    remasc_filter = {key: set(val.split(",")) if val else None for key, val in
                     (("playback", args.remasc_playback), ("recorders", args.remasc_recorders),
                      ("envs", args.remasc_envs))}
    abl_tag = "".join(f"_{short}{''.join(sorted(remasc_filter[key]))}" for key, short in
                      (("playback", "pb"), ("recorders", "rec"), ("envs", "env")) if remasc_filter[key])
    abl_tag += f"_n{args.remasc_per_class}" if args.remasc_per_class else ""
    if abl_tag and args.train_on != "remasc":
        error("--remasc_playback/--remasc_recorders/--remasc_envs/--remasc_per_class need --train_on remasc")
    return remasc_filter, abl_tag


def build_splits(args, error, remasc_filter):
    """
    Training, selection and test sets for args.train_on (shared with train_baseline.py and
    train_gmm.py so that every model sees exactly the same clips). Returns a dict with train_items,
    train_audio, train_ext, sel_name, sel_key, sel_audio, sel_items, sel_ext, final_tests and envs
    (the 2019 PA environment ids, for the adversary). final_tests entries are
    (key, name, audio_dir, items, ext).
    """
    items_2017 = parse_2017_protocol(args.protocol_2017)
    items_2019_dev = [(e.file_id, e.label) for e in parse_protocol(args.dev_proto)]
    remasc_tests = []
    if args.remasc_dir:
        remasc_tests = [("remasc_eval", "ReMASC eval", os.path.join(args.remasc_dir, "eval", "wav"),
                         remasc_items(args.remasc_dir, "eval"), "wav")]
    if args.train_on == "2019pa":
        train_entries = parse_protocol(args.train_proto)
        envs = sorted({e.env_id for e in train_entries})
        env_index = {env: i for i, env in enumerate(envs)}
        train_items = [(e.file_id, e.label, env_index[e.env_id]) for e in train_entries]
        train_audio, train_ext = args.train_audio, "flac"
        sel_name, sel_key, sel_audio, sel_items, sel_ext = "2019 dev", "2019_dev", args.dev_audio, items_2019_dev, "flac"
        final_tests = [("2017_eval", "2017 eval", args.audio_2017, items_2017, "wav")] + remasc_tests
        for attr, name in (("train_subset", "train_items"), ("sel_subset", "sel_items")):
            path = getattr(args, attr, None)
            if path:  # keep only the listed clips (revision P6: silence-matched or random control subsets)
                keep = {l.strip() for l in open(path) if l.strip()}
                if name == "train_items":
                    train_items = [it for it in train_items if it[0] in keep]
                else:
                    sel_items = [it for it in sel_items if it[0] in keep]
                    sel_name = f"2019 dev subset ({os.path.basename(path)})"
    elif args.train_on == "2017v2":
        for name in ("train_audio_2017", "train_proto_2017", "dev_audio_2017", "dev_proto_2017"):
            if getattr(args, name) is None:
                error(f"--train_on 2017v2 needs --{name}")
        if getattr(args, "adv_env_weight", 0) > 0:
            error("--adv_env_weight needs 2019 PA environment labels (--train_on 2019pa)")
        envs = []
        train_items = parse_2017_protocol(args.train_proto_2017)
        train_audio, train_ext = args.train_audio_2017, "wav"
        sel_name, sel_key, sel_audio, sel_ext = "2017 dev", "2017_dev", args.dev_audio_2017, "wav"
        sel_items = parse_2017_protocol(args.dev_proto_2017)
        if getattr(args, "train_2017_with_dev", False):
            # 2017 V2 dev joins the training set (absolute paths: os.path.join keeps them as they are); no
            # held-out 2017 data is left, so the final epoch is kept (--select_last required)
            train_items = train_items + [(os.path.join(args.dev_audio_2017, it[0]),) + tuple(it[1:]) for it in sel_items]
            sel_name, sel_key, sel_items = "none (train+dev)", "none", []
        final_tests = [("2017_eval", "2017 eval", args.audio_2017, items_2017, "wav"),
                       ("2019_dev", "2019 dev", args.dev_audio, items_2019_dev, "flac")] + remasc_tests
    else:
        if not args.remasc_dir:
            error("--train_on remasc needs --remasc_dir")
        if getattr(args, "adv_env_weight", 0) > 0:
            error("--adv_env_weight needs 2019 PA environment labels (--train_on 2019pa)")
        envs = []
        train_speakers, dev_speakers = remasc_core_speakers(args.remasc_dir)
        print(f"ReMASC core speakers: {len(train_speakers)} train, {len(dev_speakers)} selection {sorted(dev_speakers)}")
        core_audio = os.path.join(args.remasc_dir, "core", "wav")
        train_rows = remasc_select(remasc_rows(args.remasc_dir, "core", train_speakers), **remasc_filter)
        if args.remasc_per_class:
            try:
                train_rows = remasc_sample(train_rows, args.remasc_per_class, args.seed)
            except ValueError as e:
                error(f"--remasc_per_class {args.remasc_per_class} not possible for this condition: {e}")
        sel_rows = remasc_select(remasc_rows(args.remasc_dir, "core", dev_speakers), **remasc_filter)
        print(f"ReMASC training clips: {remasc_summary(train_rows)}")
        print(f"ReMASC selection clips: {remasc_summary(sel_rows)}")
        train_items = [remasc_item(r) for r in train_rows]
        train_audio, train_ext = core_audio, "wav"
        sel_name, sel_key, sel_audio, sel_ext = "ReMASC core dev", "remasc_core_dev", core_audio, "wav"
        sel_items = [remasc_item(r) for r in sel_rows]
        final_tests = [("2017_eval", "2017 eval", args.audio_2017, items_2017, "wav")] + remasc_tests
        if not args.skip_2019_test:
            final_tests.append(("2019_dev", "2019 dev", args.dev_audio, items_2019_dev, "flac"))
    return dict(train_items=train_items, train_audio=train_audio, train_ext=train_ext, sel_name=sel_name,
                sel_key=sel_key, sel_audio=sel_audio, sel_items=sel_items, sel_ext=sel_ext,
                final_tests=final_tests, envs=envs)


def main():
    parser = argparse.ArgumentParser(description="ECAPA-TDNN on early WavLM layers")
    add_data_args(parser)
    parser.add_argument("--select_last", action="store_true",
                        help="Keep the final epoch instead of the best one on the selection set")
    parser.add_argument("--init_ckpt", default=None, help="Start from this trained checkpoint (fine-tuning)")
    parser.add_argument("--train_fraction", type=float, default=1.0,
                        help="Class-stratified fraction of the training set to use (seeded)")
    parser.add_argument("--layers", default="0-4", help="WavLM layers, e.g. '0-4' or '0,2,4'")
    parser.add_argument("--channels", type=int, default=512, help="ECAPA-TDNN channels (512 compact, 1024 full)")
    parser.add_argument("--backend", default="ours", choices=["ours", "speechbrain"],
                        help="ECAPA-TDNN implementation: ours (models/ecapa.py) or SpeechBrain's reference")
    parser.add_argument("--arch", default="single", choices=["single", "bires"],
                        help="single ECAPA, or bi-resolution: two ECAPA branches at full and reduced frame rate")
    parser.add_argument("--skip", type=int, default=1,
                        help="bires only: frames skipped between selected frames in branch 2 (0 = capacity control)")
    parser.add_argument("--adv_env_weight", type=float, default=0,
                        help="Domain-adversarial weight against the 2019 PA environment label (0 = off, e.g. 0.3)")
    parser.add_argument("--rls", default="none", choices=["none", "add", "only"],
                        help="Random Loudspeaker Simulation: add pseudo-replays, or train on genuine + pseudo-replays only")
    parser.add_argument("--rls_ratio", type=float, default=1.0, help="Pseudo-replays per genuine training clip")
    parser.add_argument("--rls_devices", type=int, default=0,
                        help="Number of simulated loudspeakers (fixed bank from the seed; 0 = a new one per clip)")
    parser.add_argument("--rls_parts", default=",".join(RLS_PARTS),
                        help=f"Simulated components, a subset of {','.join(RLS_PARTS)}, or linear sub-components bass,treble,peaks,highpass")
    parser.add_argument("--rls_channel", type=float, default=0.5,
                        help="Probability that any training clip goes through a random room/microphone channel")
    parser.add_argument("--rls_model", default="loudspeaker", choices=["loudspeaker", "rawboost"],
                        help="Pseudo-replay generator: the simulated loudspeaker, or RawBoost algorithm 1 (baseline)")
    parser.add_argument("--rls_bank", default=None,
                        help="Measured device responses (.npz from revision/p11/build_bank.py) for the linear part")
    parser.add_argument("--rls_p_measured", type=float, default=1.0,
                        help="With --rls_bank: probability that a pseudo-replay uses a measured response")
    parser.add_argument("--rls_ranges", default="",
                        help="Override loudspeaker parameter ranges, e.g. hp_fc=126.5:316.2,pk_gain=6 (revision P1, P4)")
    parser.add_argument("--rls_spline_targets", default=None,
                        help="--rls_parts spline (round 3, E3): .npy of target spectral deviations (dB) for the control")
    parser.add_argument("--rls_worst", type=float, default=0,
                        help="Share of pseudo-replays made by the worst-case loudspeaker search (revision P12; 0 = off)")
    parser.add_argument("--rls_worst_steps", type=int, default=2, help="Signed-gradient steps of the worst-case search")
    parser.add_argument("--rls_worst_step", type=float, default=0.1, help="Step size in [0, 1] range coordinates")
    parser.add_argument("--rls_worst_warmup", type=int, default=3, help="Epochs of plain RLS before the search starts")
    parser.add_argument("--rawboost_aug", type=float, default=0,
                        help="Probability of RawBoost algorithm 1 on any training clip, as plain augmentation (0 = off)")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--train_subset", default=None, help="--train_on 2019pa: train only on the clip ids in this file")
    parser.add_argument("--sel_subset", default=None, help="--train_on 2019pa: select only on the clip ids in this file")
    parser.add_argument("--select_every", type=int, default=1,
                        help="Score the selection set every N epochs (and after the last), e.g. for long runs")
    parser.add_argument("--train_2017_with_dev", action="store_true",
                        help="--train_on 2017v2: train on 2017 V2 train + dev (needs --select_last)")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--timing_batches", type=int, default=0, help="Measure speed on N batches and exit")
    parser.add_argument("--tag", default="")
    parser.add_argument("--pa2021_dir", default=None, help="ASVspoof 2021 PA root: adds the two hidden subsets as tests")
    parser.add_argument("--scores_dir", default=None,
                        help="Write per-clip log-odds scores of the final tests here as <run>__<test>.txt")
    parser.add_argument("--save_dir", default="outputs/checkpoints")
    parser.add_argument("--out_json", default="outputs/ecapa_results.json")
    args = parser.parse_args()
    if args.train_2017_with_dev and (args.train_on != "2017v2" or not args.select_last):
        parser.error("--train_2017_with_dev needs --train_on 2017v2 and --select_last")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device()
    nw = 0 if device.type == "mps" else args.num_workers
    layers = parse_layers(args.layers)
    backend_tag = "_sb" if args.backend == "speechbrain" else ""
    arch_tag = "" if args.arch == "single" else ("_bires" if args.skip == 1 else f"_bires_skip{args.skip}")
    trim_tag = f"_trim{args.trim_db:g}" if args.trim_db > 0 else ""
    adv_tag = f"_advenv{args.adv_env_weight:g}" if args.adv_env_weight > 0 else ""
    data_tag = {"2019pa": "", "2017v2": "train2017_", "remasc": "trainremasc_"}[args.train_on]
    ft_tag = "_ft" if args.init_ckpt else ""
    frac_tag = f"_frac{args.train_fraction:g}" if args.train_fraction < 1.0 else ""
    remasc_filter, abl_tag = remasc_filter_tag(args, parser.error)
    rls_parts = tuple(p for p in args.rls_parts.split(",") if p)
    rls_tag = ""
    if args.rls != "none":
        rls_tag = (f"_rls{args.rls}" + (f"{args.rls_ratio:g}" if args.rls_ratio != 1.0 else "")
                   + (f"_K{args.rls_devices}" if args.rls_devices else "")
                   + ("" if set(rls_parts) == set(RLS_PARTS) else "_" + "".join(p[:3] for p in rls_parts))
                   + (f"_ch{args.rls_channel:g}" if args.rls_channel != 0.5 else "")
                   + ("_rawboost" if args.rls_model == "rawboost" else "")
                   + (f"_meas{args.rls_p_measured:g}" if args.rls_bank else "")
                   + (f"_worst{args.rls_worst:g}" if args.rls_worst > 0 else ""))
    if args.rawboost_aug > 0:
        rls_tag += "_rawboostaug" + (f"{args.rawboost_aug:g}" if args.rawboost_aug != 1 else "")
    run_name = (f"{data_tag}ecapa{backend_tag}{arch_tag}_wavlm_L{layers[0]}-{layers[-1]}_c{args.channels}"
                f"{trim_tag}{adv_tag}{ft_tag}{frac_tag}{abl_tag}{rls_tag}{args.tag}")
    print(f"Device: {device} | Run: {run_name} | backend: {args.backend} | arch: {args.arch} | skip: {args.skip} | layers: {layers} | channels: {args.channels} | "
          f"train_on: {args.train_on} | fraction: {args.train_fraction:g} | init: {args.init_ckpt} | "
          f"trim_db: {args.trim_db:g} | adv_env_weight: {args.adv_env_weight:g} | max_len: {args.max_len} | batch: {args.batch_size} | lr: {args.lr} | seed: {args.seed}")

    def loader(audio_dir, items, ext, train=False):
        return DataLoader(WaveformDataset(audio_dir, items, ext, args.max_len, random_crop=train,
                                          trim_db=args.trim_db),
                          batch_size=args.batch_size, shuffle=train, num_workers=nw,
                          pin_memory=(device.type == "cuda"), drop_last=train,
                          persistent_workers=(nw > 0))

    splits = build_splits(args, parser.error, remasc_filter)
    train_items, train_audio, train_ext, envs = (splits[k] for k in ("train_items", "train_audio", "train_ext", "envs"))
    sel_name, sel_key, sel_audio, sel_items, sel_ext, final_tests = (
        splits[k] for k in ("sel_name", "sel_key", "sel_audio", "sel_items", "sel_ext", "final_tests"))
    if args.pa2021_dir:
        from eval_ecapa import pa2021_audio_dir, pa2021_items
        audio_2021 = pa2021_audio_dir(args.pa2021_dir)
        final_tests = list(final_tests) + [(f"2021pa_{spec.replace(':', '_')}", f"2021 PA {spec}", audio_2021,
                                            pa2021_items(args.pa2021_dir, spec), "flac")
                                           for spec in ("hidden:trim", "hidden:notrim")]
    n_full = len(train_items)
    train_items = stratified_subset(train_items, args.train_fraction, args.seed)
    print(f"Training clips: {len(train_items)} of {n_full} | selection set: {sel_name} ({len(sel_items)} clips)")
    rls = None
    if args.rls != "none":
        try:
            rls = RandomLoudspeakers(args.rls_devices, rls_parts, args.rls_channel, args.seed, device, args.rls_model,
                                     measured_bank=args.rls_bank, p_measured=args.rls_p_measured,
                                     ranges=parse_ranges(args.rls_ranges), spline_targets=args.rls_spline_targets)
        except ValueError as e:
            parser.error(f"--rls_parts / --rls_ranges: {e}")
        train_items = add_pseudo_replays(train_items, args.rls, args.rls_ratio, args.seed)
        n_pseudo = sum(it[3] for it in train_items)
        n_gen = sum(it[1] == 1 for it in train_items)
        print(f"{rls.describe()} | training items: {n_gen} genuine, {len(train_items) - n_gen - n_pseudo} real replays, "
              f"{n_pseudo} pseudo-replays")
    rawboost = RawBoostLnL(args.seed + 1000, device) if args.rawboost_aug > 0 else None
    if rawboost is not None:
        print(f"Augmentation: {rawboost.describe()} on {100 * args.rawboost_aug:g}% of training clips")
    train_loader = loader(train_audio, train_items, train_ext, train=True)

    def worst_loss(w):
        """Detector loss on pseudo-replays labelled replay (0), differentiable in the waveform (revision P12)."""
        model.eval()
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            out = model(extractor.forward_grad(w))
        model.train()
        return nn.functional.cross_entropy(out.float(), torch.zeros(len(w), dtype=torch.long, device=w.device))

    def prepare(batch, epoch=None):
        """Training batch on the device, with pseudo-replays and channels simulated when RLS is on."""
        wav, y, env = batch[0].to(device, non_blocking=True), batch[1].to(device), batch[2]
        if rls is not None:
            pseudo = batch[3].to(device)
            if args.rls_worst > 0 and epoch is not None and epoch >= args.rls_worst_warmup:
                worst = pseudo & (torch.rand(len(pseudo), device=device) < args.rls_worst)
                wav = rls(wav, pseudo, worst, worst_loss, args.rls_worst_steps, args.rls_worst_step)
            else:
                wav = rls(wav, pseudo)
        if rawboost is not None:
            wav = wav.float()
            aug = torch.rand(wav.shape[0], device=device) < args.rawboost_aug
            if aug.any():
                wav[aug] = rawboost(wav[aug])
        return wav, y, env

    extractor = WavLMEarlyLayers(layers).to(device)
    if args.arch == "bires":
        model = WavLMBiResECAPA(num_layers=len(layers), channels=args.channels, backend=args.backend,
                                skip=args.skip).to(device)
    else:
        model = WavLMECAPA(num_layers=len(layers), channels=args.channels, backend=args.backend).to(device)
    if args.init_ckpt:
        init = torch.load(args.init_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(init["model_state_dict"])
        print(f"Initialised from {args.init_ckpt} (epoch {init.get('epoch')}, "
              f"selection EER {100 * init.get('eer', float('nan')):.2f}%)")
    adversary = None
    if args.adv_env_weight > 0:
        if args.arch != "single":
            parser.error("--adv_env_weight is implemented for --arch single")
        adversary = DomainAdversary(emb_dim=192, num_domains=len(envs)).to(device)
        print(f"Domain-adversarial training against {len(envs)} environments "
              f"(chance accuracy {100 / len(envs):.1f}%), max weight {args.adv_env_weight:g}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {n_params / 1e6:.2f}M "
          f"(WavLM frozen, transformer blocks kept: {len(extractor.wavlm.encoder.layers)})")

    criterion = nn.CrossEntropyLoss()
    params = list(model.parameters()) + (list(adversary.parameters()) if adversary is not None else [])
    optimizer = torch.optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * len(train_loader))

    # ── Timing mode: measure throughput and exit ─────────────
    if args.timing_batches > 0:
        model.train()
        times, warmup = [], 3
        t_prev = time.time()
        for i, batch in enumerate(train_loader):
            if i >= args.timing_batches + warmup:
                break
            wav, y, _ = prepare(batch)
            optimizer.zero_grad()
            loss = criterion(model(extract(extractor, wav, device)), y)
            loss.backward()
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_now = time.time()
            if i >= warmup:
                times.append(t_now - t_prev)
            t_prev = t_now
        per_batch = float(np.mean(times))
        train_min = per_batch * len(train_loader) / 60
        # Scoring is forward-only: roughly a third of a training step per batch
        dev_min = per_batch / 3 * np.ceil(len(sel_items) / args.batch_size) / 60
        print("\n" + "=" * 66)
        print(f" Timing over {len(times)} batches (batch size {args.batch_size}): {per_batch:.3f} s/batch")
        print(f" Projected: train {train_min:.1f} min + {sel_name} scoring ~{dev_min:.1f} min per epoch")
        print(f" Projected total for {args.epochs} epochs: ~{(train_min + dev_min) * args.epochs / 60:.1f} h")
        if device.type == "cuda":
            print(f" Peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
        print("=" * 66)
        return

    os.makedirs(args.save_dir, exist_ok=True)
    dev_loader = loader(sel_audio, sel_items, sel_ext)
    ckpt_path = os.path.join(args.save_dir, f"{run_name}_best.pt")

    best = {"eer": float("inf")}
    worst_edge = {}
    total_steps, step = args.epochs * len(train_loader), 0
    for epoch in range(args.epochs):
        model.train()
        if adversary is not None:
            adversary.train()
        running_loss, correct, total, env_correct = 0.0, 0, 0, 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}", leave=False)
        for batch in pbar:
            wav, y, env = prepare(batch, epoch)
            optimizer.zero_grad()
            feats = extract(extractor, wav, device)
            if adversary is not None:
                out, emb = model(feats, return_embedding=True)
                coeff = args.adv_env_weight * grl_coefficient(step / total_steps)
                env_out = adversary(emb, coeff)
                env = env.to(device)
                loss = criterion(out, y) + criterion(env_out, env)
                env_correct += env_out.argmax(1).eq(env).sum().item()
            else:
                out = model(feats)
                loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            scheduler.step()
            step += 1
            running_loss += loss.item() * y.size(0)
            correct += out.argmax(1).eq(y).sum().item()
            total += y.size(0)
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
        env_acc = 100.0 * env_correct / total if adversary is not None else None

        scheduled = (epoch + 1) % args.select_every == 0 or epoch + 1 == args.epochs
        if len({it[1] for it in sel_items}) == 2 and scheduled and (not args.select_last or epoch + 1 == args.epochs):
            scores, labels, diag = score(extractor, model, dev_loader, device, sel_name)
            eer, th = evaluate_eer(scores, labels)
        else:  # --select_last before the last epoch, or e.g. a ReMASC device no held-out speaker was replayed with
            diag, eer, th = {}, float("nan"), float("nan")
        eer_pct = eer * 100.0
        weights = torch.softmax(model.layer_weights.detach(), dim=0).cpu().numpy()
        weights_str = " ".join(f"L{l}:{w:.2f}" for l, w in zip(layers, weights))
        print(f"Epoch {epoch+1:2d}/{args.epochs:2d} | Train Loss: {running_loss/total:.4f} "
              f"Acc: {correct/total:.4f} | Val EER: {eer_pct:.2f}% | layer weights: {weights_str}"
              + (f" | cos(e1,e2): {diag['cos_e1_e2']:.3f} | attn branch1: {diag['attn_branch1']:.3f}" if diag else "")
              + (f" | env acc (train): {env_acc:.1f}%" if env_acc is not None else ""))
        if rls is not None and args.rls_worst > 0:
            worst_edge = rls.pop_edge_stats()
            if worst_edge:
                print("   worst-case search, share of clips on a range edge: "
                      + " ".join(f"{k} {100 * v:.0f}%" for k, v in worst_edge.items()))
        if (epoch + 1 == args.epochs) if args.select_last else (eer_pct < best["eer"]):
            best = {"eer": eer_pct, "epoch": epoch + 1, "threshold": th, "diag_dev": diag, "env_acc": env_acc,
                    "layer_weights": {f"layer_{l}": round(float(w), 4) for l, w in zip(layers, weights)}}
            torch.save({"epoch": epoch + 1, "model_state_dict": model.state_dict(), "eer": eer,
                        "threshold": th, "args": vars(args)}, ckpt_path)
            print(f"  >>> {'Final epoch' if args.select_last else 'New Best EER'}: {eer_pct:.2f}% (Saved to {ckpt_path})")

    # Final evaluation of the checkpoint selected on the selection set
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model_state_dict"])
    final_eers, diag_17 = {}, {}
    for key, name, audio, items, ext in final_tests:
        scores, labels, diag = score(extractor, model, loader(audio, items, ext), device, name,
                                     logits=args.scores_dir is not None)
        final_eers[key] = evaluate_eer(scores, labels)[0] * 100.0
        if args.scores_dir:
            os.makedirs(args.scores_dir, exist_ok=True)
            with open(os.path.join(args.scores_dir, f"{run_name}__{key}.txt"), "w") as f:
                for (file_id, *_), lab, sc in zip(items, labels, scores):
                    f.write(f"{file_id} {int(lab)} {sc:.6f}\n")
        if key == "2017_eval":
            diag_17 = diag
    eer_17 = final_eers["2017_eval"]

    print("\n" + "=" * 70)
    print(f" {run_name}: best epoch {best['epoch']} | {sel_name} EER {best['eer']:.2f}% | "
          + " | ".join(f"{name} EER {final_eers[key]:.2f}%" for key, name, *_ in final_tests))
    print(f" Layer weights (best epoch): {best['layer_weights']}")
    if diag_17:
        print(f" cos(e1,e2): dev {best['diag_dev']['cos_e1_e2']:.3f}, 2017 {diag_17['cos_e1_e2']:.3f} | "
              f"attn branch1: dev {best['diag_dev']['attn_branch1']:.3f}, 2017 {diag_17['attn_branch1']:.3f}")
    if args.train_on == "2019pa":
        print(" Reference, WavLM-only (pooled, all 13 layers): 2019 dev 9.33% | 2017 eval 32.88%")
    else:
        print(" References on 2017 eval: CQCC-GMM trained on 2017 train 11.77% | "
              "ECAPA trained on 2017 train 23.18% | ECAPA trained on 2019 PA (trim) 35.21%")
    print("=" * 70)

    results = {}
    if os.path.exists(args.out_json):
        with open(args.out_json) as f:
            results = json.load(f)
    results[run_name] = {
        "backend": args.backend, "arch": args.arch, "skip": args.skip if args.arch == "bires" else None,
        "layers": layers, "channels": args.channels, "trim_db": args.trim_db,
        "adv_env_weight": args.adv_env_weight, "env_acc_train_best_epoch": best["env_acc"],
        "max_len": args.max_len,
        "seed": args.seed,
        "best_epoch": best["epoch"], f"eer_{sel_key}": round(best["eer"], 2),
        "eer_2017_eval": round(eer_17, 2), "layer_weights": best["layer_weights"],
    }
    results[run_name].update({f"eer_{key}": round(v, 2) for key, v in final_eers.items()})
    if args.train_on != "2019pa":
        results[run_name].update({"train_on": args.train_on, "train_fraction": args.train_fraction,
                                  "n_train": len(train_items), "init_ckpt": args.init_ckpt, "lr": args.lr})
    if rls is not None:
        results[run_name].update({"rls": args.rls, "rls_ratio": args.rls_ratio, "rls_devices": args.rls_devices,
                                  "rls_parts": list(rls_parts), "rls_channel": args.rls_channel,
                                  "rls_model": args.rls_model, "rawboost_aug": args.rawboost_aug,
                                  "rls_ranges": args.rls_ranges or None,
                                  "rls_worst": args.rls_worst or None, "rls_worst_steps": args.rls_worst_steps if args.rls_worst else None,
                                  "rls_worst_step": args.rls_worst_step if args.rls_worst else None,
                                  "rls_worst_warmup": args.rls_worst_warmup if args.rls_worst else None,
                                  "rls_worst_edge_last_epoch": worst_edge if args.rls_worst else None, "rls_bank": args.rls_bank, "rls_p_measured": args.rls_p_measured if args.rls_bank else None,
                                  "select_last": args.select_last, "n_train_items": len(train_items)})
    if args.train_on == "remasc":
        results[run_name].update({f"remasc_{key}": sorted(val) if val else "all" for key, val in remasc_filter.items()})
        results[run_name]["remasc_per_class"] = args.remasc_per_class
    if diag_17:
        results[run_name]["cos_e1_e2"] = {"2019_dev": round(best["diag_dev"]["cos_e1_e2"], 4),
                                          "2017_eval": round(diag_17["cos_e1_e2"], 4)}
        results[run_name]["attn_branch1"] = {"2019_dev": round(best["diag_dev"]["attn_branch1"], 4),
                                             "2017_eval": round(diag_17["attn_branch1"], 4)}
    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {args.out_json}")


if __name__ == "__main__":
    main()
