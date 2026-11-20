#!/usr/bin/env bash
# Mean / median GPU utilisation of each revision3/gpu_*.csv (samples every 30 s)
python3 - revision3/gpu_*.csv <<'PY'
import sys, statistics
for f in sys.argv[1:]:
    v = [float(l.split(",")[1].strip().rstrip(" %")) for l in open(f) if l.count(",") >= 3]
    if v: print(f"{f}: {len(v)} samples, mean {statistics.mean(v):.0f}%, median {statistics.median(v):.0f}%")
PY
