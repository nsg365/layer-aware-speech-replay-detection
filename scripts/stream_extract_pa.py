"""Stream-extract the train+dev partitions of ASVspoof 2019 PA.

The archive stores dev then train contiguously at the front, so a single
ranged GET covers both. Local file headers carry their own sizes
(flag bit 3 clear), so entries can be decompressed on the fly without
staging the 6 GB range on disk first.

Resumable: entries already present on disk are skipped, and the ranged
request restarts from the first missing entry's header offset, so an
interrupted run continues rather than refetching from zero.
"""
import os
import struct
import sys
import zlib

import requests
from remotezip import RemoteZip

URL = ("https://datashare.ed.ac.uk/server/api/core/bitstreams/"
       "852ec9ad-fe51-48e7-93bd-5259b94e25d6/content")
END = 6_272_361_504          # last byte of PA/README.PA.txt
WANT = ("PA/ASVspoof2019_PA_train/", "PA/ASVspoof2019_PA_dev/")
SIG = b"PK\x03\x04"
MAX_ATTEMPTS = 40


class RangeReader:
    """Buffered forward-only reader over a ranged HTTP response."""

    def __init__(self, url, start, end):
        self.resp = requests.get(url, headers={"Range": f"bytes={start}-{end}"},
                                 stream=True, timeout=(30, 300))
        self.resp.raise_for_status()
        self.it = self.resp.iter_content(chunk_size=1 << 20)
        self.buf = b""

    def read(self, n):
        while len(self.buf) < n:
            try:
                chunk = next(self.it)
            except StopIteration:
                break
            self.buf += chunk
        out, self.buf = self.buf[:n], self.buf[n:]
        return out


def first_missing_offset(out):
    """Header offset of the earliest wanted entry not yet on disk."""
    with RemoteZip(URL) as z:
        entries = [i for i in z.infolist()
                   if i.filename.startswith(WANT) and not i.filename.endswith("/")]
    missing = [i for i in entries
               if not os.path.exists(os.path.join(out, i.filename))]
    if not missing:
        return None, 0, len(entries)
    return min(i.header_offset for i in missing), len(missing), len(entries)


def extract_from(out, start):
    """Walk local file headers from `start`, writing any entry not present."""
    r = RangeReader(URL, start, END)
    new = 0
    while True:
        head = r.read(30)
        if len(head) < 30 or head[:4] != SIG:
            break
        (_, _, flags, method, _, _, _crc,
         csize, usize, nlen, elen) = struct.unpack("<IHHHHHIIIHH", head)
        name = r.read(nlen).decode("utf-8", "replace")
        r.read(elen)
        data = r.read(csize)
        if len(data) < csize:
            raise ConnectionError(f"short read on {name}")

        if name.endswith("/") or not name.startswith(WANT):
            continue
        path = os.path.join(out, name)
        if os.path.exists(path):
            continue
        raw = zlib.decompress(data, -15) if method == 8 else data
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(raw)
        new += 1
        if new % 2000 == 0:
            print(f"  +{new} new files", flush=True)
    return new


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "ASVspoof2019_PA"
    for attempt in range(1, MAX_ATTEMPTS + 1):
        start, missing, total = first_missing_offset(out)
        if start is None:
            print(f"COMPLETE: all {total} train+dev entries present", flush=True)
            return 0
        print(f"[attempt {attempt}] {missing}/{total} missing, "
              f"resuming at byte {start:,}", flush=True)
        try:
            extract_from(out, start)
        except (requests.exceptions.RequestException, ConnectionError) as e:
            print(f"  interrupted: {type(e).__name__}: {e}", flush=True)
    print("GAVE UP after retries; rerun to continue", flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
