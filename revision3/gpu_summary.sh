#!/usr/bin/env bash
# Mean / median GPU utilisation of each revision3/gpu_*.csv (samples every 30 s; zeros between runs included)
for f in revision3/gpu_*.csv; do
  awk -F', ' -v f="$f" '{gsub(/ %/,"",$2); v[NR]=$2; s+=$2} END {n=asort(v); printf "%s: %d samples, mean %.0f%%, median %s%%\n", f, NR, s/NR, v[int((n+1)/2)]}' "$f"
done
