#!/usr/bin/env bash
# ==============================================================================
# Pipeline Execution Script for Lab GPU
# Runs in sequence:
#   1. Train LCNN-CQT Baseline (20 epochs)
#   2. Cache WavLM Pooled Features (Dev split)
#   3. Cache WavLM Pooled Features (Train split)
#   4. Run Layer-wise Probing (Outputs layer-vs-EER)
# ==============================================================================
set -euo pipefail

# Require the existing Conda environment; never activate a separate venv
if [ "${CONDA_DEFAULT_ENV:-}" != "nihar_sagar" ]; then
    echo "ERROR: Activate the nihar_sagar Conda environment first."
    echo "Run: conda activate nihar_sagar"
    exit 1
fi

echo "============================================================"
echo " Environment Information"
echo "============================================================"
echo "Active Conda Environment : ${CONDA_DEFAULT_ENV}"
echo "Python Executable        : $(which python)"
echo "Python Version           : $(python --version 2>&1)"

# Check PyTorch, CUDA, and GPU device using python
python -c "
import torch
print(f'PyTorch Version          : {torch.__version__}')
print(f'CUDA Available           : {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA Device Count        : {torch.cuda.device_count()}')
    print(f'Current GPU Device       : {torch.cuda.get_device_name(0)}')
else:
    print('WARNING: CUDA is NOT available. Running on CPU will be extremely slow!')
"
echo "============================================================"

# Resolve project root relative to script's directory so it works from anywhere
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# Locate dataset root (check relative to project parent first, fallback to ~/nihar_sagar/ASVspoof2019_PA)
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
    echo "Checked: ${SCRIPT_DIR}/../ASVspoof2019_PA and ${HOME}/nihar_sagar/ASVspoof2019_PA"
    exit 1
fi

TRAIN_AUDIO="${DATA_ROOT}/ASVspoof2019_PA_train/flac"
DEV_AUDIO="${DATA_ROOT}/ASVspoof2019_PA_dev/flac"
TRAIN_PROTO="${DATA_ROOT}/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.train.trn.txt"
DEV_PROTO="${DATA_ROOT}/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.dev.trl.txt"

CQT_TRAIN_DIR="outputs/cqt_cache/train"
CQT_DEV_DIR="outputs/cqt_cache/dev"
WAVLM_TRAIN_DIR="outputs/wavlm_cache/train"
WAVLM_DEV_DIR="outputs/wavlm_cache/dev"
LOG_DIR="outputs/logs"
CHECKPOINT_DIR="outputs/checkpoints"

# Ensure output directories exist
mkdir -p "${LOG_DIR}" "${CHECKPOINT_DIR}" "${WAVLM_TRAIN_DIR}" "${WAVLM_DEV_DIR}"

# --- Pre-run Safety Validations ---
echo "Validating dataset and protocol files..."
for req_path in "${TRAIN_AUDIO}" "${DEV_AUDIO}" "${TRAIN_PROTO}" "${DEV_PROTO}"; do
    if [ ! -e "${req_path}" ]; then
        echo "ERROR: Required path does not exist: ${req_path}"
        exit 1
    fi
done

echo "Validating existing CQT caches..."
if [ ! -d "${CQT_TRAIN_DIR}" ] || [ -z "$(ls -A "${CQT_TRAIN_DIR}" 2>/dev/null)" ]; then
    echo "ERROR: CQT training cache directory is missing or empty: ${CQT_TRAIN_DIR}"
    exit 1
fi
if [ ! -d "${CQT_DEV_DIR}" ] || [ -z "$(ls -A "${CQT_DEV_DIR}" 2>/dev/null)" ]; then
    echo "ERROR: CQT dev cache directory is missing or empty: ${CQT_DEV_DIR}"
    exit 1
fi
echo "CQT caches verified successfully."

# Check available disk space (warn if less than 20 GB)
FREE_DISK_KB=$(df -k . | awk 'NR==2 {print $4}')
if [ -n "${FREE_DISK_KB}" ]; then
    FREE_DISK_GB=$((FREE_DISK_KB / 1024 / 1024))
    echo "Available disk space: ${FREE_DISK_GB} GB"
    if [ "${FREE_DISK_GB}" -lt 20 ]; then
        echo "WARNING: Low disk space detected (${FREE_DISK_GB} GB remaining). WavLM cache requires space."
    fi
fi

# ============================================================
# STEP 1: Train LCNN-CQT Baseline (Week 2)
# ============================================================
echo "============================================================"
echo " STEP 1: Training LCNN-CQT Baseline (Week 2)"
echo "============================================================"
python train.py \
    --train_dir "${CQT_TRAIN_DIR}" \
    --train_proto "${TRAIN_PROTO}" \
    --dev_dir "${CQT_DEV_DIR}" \
    --dev_proto "${DEV_PROTO}" \
    --epochs 20 \
    --batch_size 128 \
    --lr 0.0001 \
    --save_dir "${CHECKPOINT_DIR}" \
    2>&1 | tee "${LOG_DIR}/lcnn_training.log"

echo "LCNN-CQT Training completed! Log: ${LOG_DIR}/lcnn_training.log"

# ============================================================
# STEP 2: Cache WavLM Pooled Features (Week 3)
# ============================================================
echo "============================================================"
echo " STEP 2: Caching WavLM Pooled Features (Week 3)"
echo "============================================================"
echo "--- 2a. Caching Dev Set ---"
python scripts/cache_wavlm_pooled.py \
    --audio_dir "${DEV_AUDIO}" \
    --protocol "${DEV_PROTO}" \
    --out_dir "${WAVLM_DEV_DIR}" \
    2>&1 | tee "${LOG_DIR}/wavlm_cache_dev.log"

echo "--- 2b. Caching Train Set ---"
python scripts/cache_wavlm_pooled.py \
    --audio_dir "${TRAIN_AUDIO}" \
    --protocol "${TRAIN_PROTO}" \
    --out_dir "${WAVLM_TRAIN_DIR}" \
    2>&1 | tee "${LOG_DIR}/wavlm_cache_train.log"

echo "WavLM Caching completed!"

# ============================================================
# STEP 3: Layer-wise Probing (Week 3)
# ============================================================
echo "============================================================"
echo " STEP 3: Layer-wise Probing (Week 3)"
echo "============================================================"
python probe_layers.py \
    --train_dir "${WAVLM_TRAIN_DIR}" \
    --train_proto "${TRAIN_PROTO}" \
    --dev_dir "${WAVLM_DEV_DIR}" \
    --dev_proto "${DEV_PROTO}" \
    --out_file "outputs/layer_probe_results.json" \
    2>&1 | tee "${LOG_DIR}/layer_probing.log"

echo "============================================================"
echo " ALL BASELINES AND PROBING COMPLETE!"
echo " Check outputs/layer_probe_results.json for Layer-vs-EER!"
echo "============================================================"
