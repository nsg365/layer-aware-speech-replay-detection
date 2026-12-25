#!/usr/bin/env bash
# ==============================================================================
# Script to cache CQT features for ASVspoof 2019 PA Train and Dev splits
# Requires Conda environment: nihar_sagar (or local btp7thSem as fallback)
# ==============================================================================
set -euo pipefail

# Check and enforce environment
if [ "${CONDA_DEFAULT_ENV:-}" = "${CONDA_ENV:-nihar_sagar}" ]; then
    echo "Using active Conda environment: ${CONDA_DEFAULT_ENV}"
elif [ -d "../btp7thSem" ]; then
    echo "Using local Mac environment: ../btp7thSem"
    source ../btp7thSem/bin/activate
else
    echo "ERROR: Activate the nihar_sagar Conda environment first."
    echo "Run: conda activate nihar_sagar"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."

# Locate dataset root
if [ -d "ASVspoof2019_PA/PA" ]; then
    DATA_ROOT="ASVspoof2019_PA/PA"
elif [ -d "../ASVspoof2019_PA/PA" ]; then
    DATA_ROOT="../ASVspoof2019_PA/PA"
elif [ -d "${HOME}/nihar_sagar/ASVspoof2019_PA/PA" ]; then
    DATA_ROOT="${HOME}/nihar_sagar/ASVspoof2019_PA/PA"
else
    echo "ERROR: Could not find ASVspoof2019_PA directory."
    exit 1
fi

TRAIN_AUDIO="${DATA_ROOT}/ASVspoof2019_PA_train/flac"
DEV_AUDIO="${DATA_ROOT}/ASVspoof2019_PA_dev/flac"
TRAIN_PROTO="${DATA_ROOT}/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.train.trn.txt"
DEV_PROTO="${DATA_ROOT}/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.dev.trl.txt"

mkdir -p outputs/cqt_cache/train outputs/cqt_cache/dev

echo "Caching Train Split..."
python scripts/cache_cqt.py \
    --audio_dir "${TRAIN_AUDIO}" \
    --protocol "${TRAIN_PROTO}" \
    --out_dir outputs/cqt_cache/train \
    --workers 8

echo "Caching Dev Split..."
python scripts/cache_cqt.py \
    --audio_dir "${DEV_AUDIO}" \
    --protocol "${DEV_PROTO}" \
    --out_dir outputs/cqt_cache/dev \
    --workers 8

echo "CQT Caching Done!"
