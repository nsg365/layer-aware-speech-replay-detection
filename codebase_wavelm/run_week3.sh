#!/usr/bin/env bash
# ==============================================================================
# WavLM Caching & Probing Pipeline Script (Week 3)
# Requires Conda environment: nihar_sagar (or local btp7thSem as fallback)
# ==============================================================================
set -euo pipefail

# Check and enforce environment
if [ "${CONDA_DEFAULT_ENV:-}" = "nihar_sagar" ]; then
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
cd "${SCRIPT_DIR}"

# Locate dataset root
if [ -d "${SCRIPT_DIR}/../ASVspoof2019_PA/PA" ]; then
    DATA_ROOT="${SCRIPT_DIR}/../ASVspoof2019_PA/PA"
elif [ -d "${HOME}/nihar_sagar/ASVspoof2019_PA/PA" ]; then
    DATA_ROOT="${HOME}/nihar_sagar/ASVspoof2019_PA/PA"
elif [ -d "${SCRIPT_DIR}/../ASVspoof2019_PA" ]; then
    DATA_ROOT="${SCRIPT_DIR}/../ASVspoof2019_PA"
elif [ -d "${HOME}/nihar_sagar/ASVspoof2019_PA" ]; then
    DATA_ROOT="${HOME}/nihar_sagar/ASVspoof2019_PA"
else
    echo "ERROR: Could not find ASVspoof2019_PA directory."
    exit 1
fi

DEV_AUDIO="${DATA_ROOT}/ASVspoof2019_PA_dev/flac"
DEV_PROTO="${DATA_ROOT}/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.dev.trl.txt"
TRAIN_AUDIO="${DATA_ROOT}/ASVspoof2019_PA_train/flac"
TRAIN_PROTO="${DATA_ROOT}/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.train.trn.txt"

mkdir -p outputs/wavlm_cache/dev outputs/wavlm_cache/train outputs/logs

echo "Starting WavLM caching for Dev set..."
python scripts/cache_wavlm_pooled.py \
    --audio_dir "${DEV_AUDIO}" \
    --protocol "${DEV_PROTO}" \
    --out_dir outputs/wavlm_cache/dev

echo "Starting WavLM caching for Train set..."
python scripts/cache_wavlm_pooled.py \
    --audio_dir "${TRAIN_AUDIO}" \
    --protocol "${TRAIN_PROTO}" \
    --out_dir outputs/wavlm_cache/train

echo "Running Layer-wise probes..."
python probe_layers.py \
    --train_dir outputs/wavlm_cache/train \
    --train_proto "${TRAIN_PROTO}" \
    --dev_dir outputs/wavlm_cache/dev \
    --dev_proto "${DEV_PROTO}" \
    --out_file outputs/layer_probe_results.json \
    2>&1 | tee outputs/layer_probe_results.txt

echo "Week 3 Execution Complete! Check outputs/layer_probe_results.json for EER per layer."
