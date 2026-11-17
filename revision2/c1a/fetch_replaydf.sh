#!/usr/bin/env bash
# ==============================================================================
# Round 2, C1a, stage 1 (server, CPU, network): fetch the bona fide half of ReplayDF (Hugging Face
# mueller91/ReplayDF, CC BY-NC 4.0, Mueller et al. Interspeech 2025) OUTSIDE the repository, and record what it
# contains so that the protocol (original M-AILABS clip <-> its replays) can be built in stage 2.
# Fetched: README.md, aux/ (setup info, sweep, RIR per setup), wav/*/meta.csv, wav/*/benign/ (the replayed bona
# fide speech). The spoof/ halves (replayed TTS) are not fetched.
#   EXT_DIR=~/nihar_sagar/external ./revision2/c1a/fetch_replaydf.sh 2>&1 | tee revision2/c1a/fetch.log
# ==============================================================================
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EXT_DIR="${EXT_DIR:-$(cd "${ROOT}/.." && pwd)/external}"
mkdir -p "${EXT_DIR}" "${ROOT}/revision2/c1a/listing"
cd "${EXT_DIR}"
git lfs version >/dev/null 2>&1 || { echo "ERROR: git-lfs not installed (conda install -c conda-forge git-lfs; git lfs install)"; exit 1; }
if [ ! -d ReplayDF/.git ]; then
    GIT_LFS_SKIP_SMUDGE=1 git clone --filter=blob:none https://huggingface.co/datasets/mueller91/ReplayDF
fi
cd ReplayDF
git lfs install --local >/dev/null
echo "ReplayDF commit: $(git rev-parse --short HEAD)"
# small text files first, copied into the repo for inspection (no audio is copied)
set +o pipefail   # the listing pipelines below end in head/grep -c; an early-closed pipe is not an error here
git lfs pull --include="README.md,aux/**,wav/*/meta.csv" || true
cp README.md "${ROOT}/revision2/c1a/listing/README.md"
ls wav | head -200 > "${ROOT}/revision2/c1a/listing/uids.txt"
ls aux | head -200 > "${ROOT}/revision2/c1a/listing/aux_uids.txt"
first="$(ls wav | head -1)"
ls "aux/${first}" > "${ROOT}/revision2/c1a/listing/aux_example_files.txt" 2>/dev/null || true
head -5 "wav/${first}/meta.csv" > "${ROOT}/revision2/c1a/listing/meta_example.csv"
head -1 "wav/${first}/meta.csv" > "${ROOT}/revision2/c1a/listing/meta_header.txt"
cat wav/*/meta.csv | wc -l > "${ROOT}/revision2/c1a/listing/meta_rows.txt"
git lfs ls-files | awk '{print $3}' | grep "/benign/" | sed 's#wav/\([^/]*\)/benign/##' | head -20 > "${ROOT}/revision2/c1a/listing/benign_names_example.txt"
git lfs ls-files | awk '{print $3}' | grep -c "/benign/" > "${ROOT}/revision2/c1a/listing/benign_count.txt"
git lfs ls-files -s | grep "/benign/" | awk '{s+=$4} END {print s/1e9 " GB (approx)"}' > "${ROOT}/revision2/c1a/listing/benign_size.txt" || true
echo "benign files: $(cat "${ROOT}/revision2/c1a/listing/benign_count.txt") | meta rows: $(cat "${ROOT}/revision2/c1a/listing/meta_rows.txt")"
# the audio itself (bona fide replays only)
set -o pipefail
git lfs pull --include="wav/*/benign/**"
du -sh wav | tee -a "${ROOT}/revision2/c1a/listing/benign_size.txt"
echo "Done: C1a stage 1 ($(date '+%F %T'))"
