"""
Round 2, C1a, stage 2 (server, CPU): build the ReplayDF bona fide test (genuine = the M-AILABS originals of the
replayed clips, replay = ReplayDF wav/<UID>/benign/ of all setups), as 16 kHz mono wav OUTSIDE the repository.
  plan     read every wav/*/meta.csv, keep label 'bona-fide', write revision2/c1a/pairs.tsv (one row per replay)
           and revision2/c1a/needed_<LANGDIR>.txt (the M-AILABS originals needed, per language archive)
  extract  read one M-AILABS .tgz from stdin (streamed: the archive is never stored) and write only the needed
           originals; stops reading once all are found; writes <OUT>/orig/.done_<LANGDIR> only if none is missing
  convert  write every replay and original as 16 kHz mono wav (soxr_hq), check every output file, write
           revision2/c1a/list.txt ('file_id label', 1 = genuine) and meta.tsv; nothing is selected or dropped
           silently: any unreadable or missing file stops the script
Nothing here looks at scores.
"""
import os
import sys
import csv
import glob
import tarfile
import unicodedata
import argparse
import collections
import numpy as np
import soundfile as sf
import librosa

HERE = os.path.dirname(os.path.abspath(__file__))
SR = 16000


def read_pairs():
    with open(os.path.join(HERE, "pairs.tsv")) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def cmd_plan(a):
    rows = []
    for m in sorted(glob.glob(os.path.join(a.replaydf, "wav", "*", "meta.csv"))):
        with open(m, newline="") as f:
            rows += [r for r in csv.DictReader(f, delimiter="|") if r["label"] == "bona-fide"]
    missing = [r["recorded_file"] for r in rows if not os.path.isfile(os.path.join(a.replaydf, r["recorded_file"]))]
    if missing:
        sys.exit(f"ERROR: {len(missing)} bona fide recordings listed in meta.csv are not on disk, e.g. {missing[:3]}")
    keys = ["uid", "recorded_file", "original_file", "language", "mic", "speaker"]
    with open(os.path.join(HERE, "pairs.tsv"), "w") as f:
        f.write("\t".join(keys) + "\n")
        for r in rows:
            f.write("\t".join(r[k] for k in keys) + "\n")
    by_lang = collections.defaultdict(set)
    for r in rows:
        by_lang[r["original_file"].split("/")[0]].add(r["original_file"])
    for old in glob.glob(os.path.join(HERE, "needed_*.txt")):
        os.remove(old)
    for lang, paths in sorted(by_lang.items()):
        open(os.path.join(HERE, f"needed_{lang}.txt"), "w").write("\n".join(sorted(paths)) + "\n")
    open(os.path.join(HERE, "langs.txt"), "w").write("\n".join(sorted(by_lang)) + "\n")
    setups = collections.Counter(r["uid"] for r in rows)
    orig = collections.Counter(r["original_file"] for r in rows)
    print(f"bona fide replays {len(rows)} | setups {len(setups)} (replays per setup {min(setups.values())}-"
          f"{max(setups.values())}) | unique originals {len(orig)} (setups per original {min(orig.values())}-"
          f"{max(orig.values())})")
    print("originals per archive:", {k: len(v) for k, v in sorted(by_lang.items())})
    print("replays per language:", dict(sorted(collections.Counter(r["language"] for r in rows).items())))
    print("loudspeakers", len({r["speaker"] for r in rows}), "| microphones", len({r["mic"] for r in rows}))


def cmd_extract(a):
    lang = a.lang
    needed = set(open(os.path.join(HERE, f"needed_{lang}.txt")).read().split())
    out = os.path.join(a.out, "orig")
    todo = {p for p in needed if not os.path.isfile(os.path.join(out, p))}
    print(f"{lang}: {len(needed)} needed, {len(todo)} still to extract", flush=True)
    # match 1: the path from by_book/ on (archive prefix may differ: './', 'de_DE/'); match 2, only when that
    # fails: the file name, if it is unique among the needed files. Unicode is NFC-normalised on both sides
    # (accented directory names). Every match is logged in matched_<LANGDIR>.tsv with the archive path.
    nfc = lambda s: unicodedata.normalize("NFC", s)
    base_count = collections.Counter(nfc(os.path.basename(p)) for p in needed)
    by_path = {nfc(p): p for p in todo}
    by_base = {nfc(os.path.basename(p)): p for p in todo if base_count[nfc(os.path.basename(p))] == 1}
    seen, examples, matched = 0, [], []
    if todo:
        try:
            tar = tarfile.open(a.tgz, mode="r|gz") if a.tgz else tarfile.open(fileobj=sys.stdin.buffer, mode="r|gz")
            for m in tar:
                seen += 1
                if not m.isfile():
                    continue
                name = nfc(m.name)
                if len(examples) < 3 and name.endswith(".wav"):
                    examples.append(m.name)
                    if len(examples) == 3:
                        print(f"{lang}: archive path examples {examples}", flush=True)
                i = name.find("by_book/")
                key, how = (by_path.get(f"{lang}/{name[i:]}") if i >= 0 else None), "path"
                if key not in todo:
                    key, how = by_base.get(os.path.basename(name)), "file name"
                if key in todo:
                    dst = os.path.join(out, key)   # our own path, never the archive's
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    with open(dst + ".part", "wb") as g:
                        g.write(tar.extractfile(m).read())
                    os.replace(dst + ".part", dst)
                    todo.discard(key)
                    matched.append((key, m.name, how))
                    if not todo:
                        break
        except (tarfile.TarError, EOFError, OSError) as e:   # truncated download: report what was found
            print(f"{lang}: archive ended early ({type(e).__name__}: {e})", flush=True)
    with open(os.path.join(HERE, f"matched_{lang}.tsv"), "a") as f:
        f.writelines(f"{k}\t{n}\t{h}\n" for k, n, h in matched)
    print(f"{lang}: archive members read {seen}, matched {dict(collections.Counter(h for *_, h in matched))}, "
          f"missing {len(todo)} | archive path examples: {examples[:3]}", flush=True)
    if todo:
        open(os.path.join(HERE, f"missing_{lang}.txt"), "w").write("\n".join(sorted(todo)) + "\n")
        sys.exit(f"ERROR: {len(todo)} originals of {lang} not found in the archive (missing_{lang}.txt)")
    open(os.path.join(out, f".done_{lang}"), "w").write("ok\n")


def to16k(job):
    src, dst = job
    if os.path.isfile(dst):
        return dst, None
    try:
        y, sr = sf.read(src, dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        if sr != SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=SR, res_type="soxr_hq")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        sf.write(dst + ".part.wav", y, SR, subtype="PCM_16")
        os.replace(dst + ".part.wav", dst)
        return dst, sr
    except Exception as e:
        return dst, f"ERROR {src}: {e}"


def cmd_convert(a):
    from multiprocessing import Pool
    pairs = read_pairs()
    # a recording listed more than once in meta.csv: identical rows are kept once (count logged); the same
    # recording with different metadata stops the script
    rows = collections.defaultdict(set)
    for p in pairs:
        rows[p["recorded_file"]].add(tuple(sorted(p.items())))
    conflict = [k for k, v in rows.items() if len(v) > 1]
    if conflict:
        sys.exit(f"ERROR: {len(conflict)} recordings with conflicting meta.csv rows, e.g. {conflict[:3]}")
    n_rows = len(pairs)
    pairs = [dict(next(iter(v))) for v in rows.values()]
    print(f"meta.csv bona fide rows {n_rows}, distinct recordings {len(pairs)} (exact duplicate rows dropped: "
          f"{n_rows - len(pairs)})")
    jobs, items, meta = [], [], []
    for orig in sorted({p["original_file"] for p in pairs}):
        fid = "orig/" + orig[:-len(".wav")]
        jobs.append((os.path.join(a.out, "orig", orig), os.path.join(a.out, "16k", fid + ".wav")))
        items.append((fid, 1)); meta.append((fid, 1, "-", "-", "-", "-", fid))
    for p in pairs:
        fid = "replay/" + os.path.splitext(p["recorded_file"])[0].split("wav/", 1)[1]   # replay/<uid>/benign/<lang>/<name>
        jobs.append((os.path.join(a.replaydf, p["recorded_file"]), os.path.join(a.out, "16k", fid + ".wav")))
        items.append((fid, 0))
        meta.append((fid, 0, p["uid"], p["language"], p["mic"], p["speaker"], "orig/" + p["original_file"][:-4]))
    if len({i[0] for i in items}) != len(items):
        sys.exit("ERROR: duplicate file ids")
    with Pool(a.workers) as pool:
        res = pool.map(to16k, jobs, chunksize=64)
    errs = [r for _, r in res if isinstance(r, str)]
    if errs:
        sys.exit(f"ERROR: {len(errs)} files could not be converted, e.g. {errs[:3]}")
    print("source sample rates (converted now):", dict(collections.Counter(r for _, r in res if r is not None)))
    durs = []
    for fid, _ in items:
        info = sf.info(os.path.join(a.out, "16k", fid + ".wav"))
        if info.samplerate != SR or info.channels != 1 or info.frames == 0:
            sys.exit(f"ERROR: bad output {fid}: {info.samplerate} Hz, {info.channels} ch, {info.frames} frames")
        durs.append(info.frames / SR)
    durs = np.array(durs); lab = np.array([l for _, l in items])
    for l, name in ((1, "genuine (originals)"), (0, "replays")):
        d = durs[lab == l]
        print(f"{name}: {len(d)} clips, duration median {np.median(d):.2f} s (min {d.min():.2f}, max {d.max():.2f})")
    with open(os.path.join(HERE, "list.txt"), "w") as f:
        f.writelines(f"{fid} {l}\n" for fid, l in items)
    with open(os.path.join(HERE, "meta.tsv"), "w") as f:
        f.write("file_id\tlabel\tuid\tlanguage\tmic\tspeaker\toriginal\n")
        f.writelines("\t".join(map(str, m)) + "\n" for m in meta)
    print(f"list.txt: {len(items)} clips ({int(lab.sum())} genuine, {int((lab == 0).sum())} replays)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["plan", "extract", "convert"])
    p.add_argument("--replaydf", required=True, help="ReplayDF clone (stage 1)")
    p.add_argument("--out", required=True, help="output directory outside the repository")
    p.add_argument("--lang", help="extract: M-AILABS archive name, e.g. de_DE")
    p.add_argument("--tgz", help="extract: the archive file (default: read it from stdin)")
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    {"plan": cmd_plan, "extract": cmd_extract, "convert": cmd_convert}[a.cmd](a)


if __name__ == "__main__":
    main()
