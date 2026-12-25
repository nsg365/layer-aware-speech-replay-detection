"""
Stream ReMASC (Gong et al., Interspeech 2019) out of its 92 GB IEEE DataPort zip without
downloading the whole archive, keeping only what replay detection needs.

The zip is read with HTTP range requests through the (presigned, ~1 h) download link: its
central directory is parsed once, then each needed recording is fetched individually,
decompressed, reduced to one microphone channel, resampled from 44.1 kHz to 16 kHz and
written as 16-bit PCM. Only genuine (type 2) and replayed (type 3) recordings listed in
core/meta.csv and eval/meta.csv are kept; source recordings (type 1) were made on separate
recorders and are skipped. Set membership comes from the meta.csv files, because the zip's
eval/data folder is a copy of complete/data.

The link is read from --url_file. When it expires (HTTP 403) the script waits until that file
contains a new link and resumes; finished files are skipped, so it can be restarted at any time.

Output: OUT/{core,eval}/wav/<id>.wav and OUT/{core,eval}/meta.csv (original 9-column metadata).
"""
import io
import os
import sys
import time
import zlib
import struct
import zipfile
import argparse
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

GENUINE, REPLAYED = 2, 3


class LinkExpired(Exception):
    pass


def read_url(url_file):
    with open(os.path.expanduser(url_file)) as f:
        return f.read().strip()


def http_range(url, start, end, timeout=120):
    """Bytes [start, end] (inclusive) of url; raises LinkExpired on 403."""
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        if e.code == 403:
            raise LinkExpired() from e
        raise


class RangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP range requests, cached in 1 MB blocks (for the central directory)."""
    def __init__(self, url, block=1 << 20):
        self.url, self.pos, self.block, self.cache = url, 0, block, {}
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                self.size = int(r.headers["Content-Range"].split("/")[1])
        except urllib.error.HTTPError as e:
            if e.code == 403:
                raise LinkExpired() from e
            raise

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        out = bytearray()
        while n > 0 and self.pos < self.size:
            i, off = divmod(self.pos, self.block)
            if i not in self.cache:
                lo = i * self.block
                self.cache[i] = http_range(self.url, lo, min(lo + self.block, self.size) - 1)
            chunk = self.cache[i][off:off + n]
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def fetch_member(url, info):
    """Raw bytes of one zip member: one range request covering local header + data."""
    # Local header is 30 bytes + file name + extra field; the extra length is only known from the
    # local header itself, so over-read a little and re-fetch in the rare case it is not enough.
    slack = 30 + len(info.filename.encode()) + 256
    blob = http_range(url, info.header_offset, info.header_offset + slack + info.compress_size - 1)
    sig, name_len, extra_len = struct.unpack("<I22xHH", blob[:30])
    if sig != 0x04034B50:
        raise ValueError(f"Bad local header for {info.filename}")
    start = 30 + name_len + extra_len
    if start + info.compress_size > len(blob):
        blob = http_range(url, info.header_offset, info.header_offset + start + info.compress_size - 1)
    data = blob[start:start + info.compress_size]
    if info.compress_type == zipfile.ZIP_STORED:
        return data
    if info.compress_type == zipfile.ZIP_DEFLATED:
        return zlib.decompress(data, -15)
    raise ValueError(f"Unsupported compression {info.compress_type} for {info.filename}")


def convert(raw, channel, sr_out):
    """First (or chosen) channel, resampled to sr_out, as float32 in [-1, 1]."""
    audio, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    x = audio[:, min(channel, audio.shape[1] - 1)]
    if sr != sr_out:
        g = np.gcd(sr, sr_out)
        x = resample_poly(x, sr_out // g, sr // g).astype(np.float32)
    return np.clip(x, -1.0, 1.0), audio.shape[1], sr


def parse_meta(text):
    rows = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 9 and parts[0]:
            rows.append(parts)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Stream and convert ReMASC from its DataPort zip")
    parser.add_argument("--url_file", default="~/remasc_url.txt", help="File holding the current download link")
    parser.add_argument("--out_dir", default="~/nihar_sagar/ReMASC_16k")
    parser.add_argument("--sets", nargs="+", default=["core", "eval"])
    parser.add_argument("--channel", type=int, default=0, help="Microphone channel to keep")
    parser.add_argument("--sample_rate", type=int, default=16000)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0, help="Convert at most N files per set (testing)")
    args = parser.parse_args()
    out_dir = os.path.expanduser(args.out_dir)

    def wait_for_new_url(old):
        print("\n" + "=" * 70, flush=True)
        print(" The download link has expired. Copy a fresh link from the browser and put it in", flush=True)
        print(f"   {args.url_file}", flush=True)
        print(" (the script checks every 15 s and resumes automatically).", flush=True)
        print("=" * 70, flush=True)
        while True:
            time.sleep(15)
            new = read_url(args.url_file)
            if new and new != old:
                try:
                    http_range(new, 0, 0)
                    print(" New link accepted, resuming.", flush=True)
                    return new
                except LinkExpired:
                    print(" That link is also expired/invalid; waiting for another.", flush=True)

    url = read_url(args.url_file)
    while True:
        try:
            zf = zipfile.ZipFile(RangeFile(url))
            break
        except LinkExpired:
            url = wait_for_new_url(url)
    members = {i.filename: i for i in zf.infolist()}

    jobs = []
    for s in args.sets:
        meta_text = zf.read(f"{s}/meta.csv").decode()
        os.makedirs(os.path.join(out_dir, s, "wav"), exist_ok=True)
        with open(os.path.join(out_dir, s, "meta.csv"), "w") as f:
            f.write(meta_text)
        rows = [r for r in parse_meta(meta_text) if int(r[1]) in (GENUINE, REPLAYED)]
        if args.limit:
            rows = rows[:args.limit]
        for r in rows:
            jobs.append((s, r[0], members[f"{s}/data/{r[0]}.wav"]))
        print(f"{s}: {len(rows)} genuine/replayed recordings to convert", flush=True)

    def out_path(s, fid):
        return os.path.join(out_dir, s, "wav", f"{fid}.wav")

    lock, stats = threading.Lock(), {"done": 0, "bytes": 0, "channels": {}, "rates": set()}

    def work(job, link):
        s, fid, info = job
        raw = fetch_member(link, info)
        x, n_ch, sr = convert(raw, args.channel, args.sample_rate)
        tmp = out_path(s, fid) + ".tmp"
        sf.write(tmp, x, args.sample_rate, subtype="PCM_16", format="WAV")
        os.replace(tmp, out_path(s, fid))
        with lock:
            stats["done"] += 1
            stats["bytes"] += info.compress_size
            stats["channels"][n_ch] = stats["channels"].get(n_ch, 0) + 1
            stats["rates"].add(sr)

    t0, retries = time.time(), 0
    while True:
        pending = [j for j in jobs if not os.path.exists(out_path(j[0], j[1]))]
        print(f"Pending: {len(pending)} of {len(jobs)}", flush=True)
        if not pending:
            break
        expired = False
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(work, j, url) for j in pending]
            for k, fut in enumerate(as_completed(futures)):
                try:
                    fut.result()
                except LinkExpired:
                    expired = True
                    for f in futures:
                        f.cancel()
                    break
                except Exception as e:
                    print(f"  failed: {e}", flush=True)
                if stats["done"] and stats["done"] % 500 == 0:
                    el = time.time() - t0
                    rate = stats["bytes"] / el / 1e6
                    left = sum(j[2].compress_size for j in pending) / 1e6 - stats["bytes"] / 1e6
                    print(f"  converted {stats['done']} | {rate:.1f} MB/s | ~{max(left, 0) / max(rate, 1e-6) / 60:.0f} min left",
                          flush=True)
        if expired:
            url = wait_for_new_url(url)
        elif all(os.path.exists(out_path(j[0], j[1])) for j in pending):
            break
        else:
            retries += 1
            if retries > 3:
                failed = [j[1] for j in pending if not os.path.exists(out_path(j[0], j[1]))]
                print(f"Giving up on {len(failed)} files after 3 retries: {failed[:20]}", flush=True)
                break
            print("Some files failed; retrying them in 30 s.", flush=True)
            time.sleep(30)

    for s in args.sets:
        n = len([f for f in os.listdir(os.path.join(out_dir, s, "wav")) if f.endswith(".wav")])
        print(f"{s}: {n} wav files in {os.path.join(out_dir, s, 'wav')}")
    print(f"Source channel counts seen: {stats['channels']} | source sample rates: {sorted(stats['rates'])}")
    print(f"Done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
