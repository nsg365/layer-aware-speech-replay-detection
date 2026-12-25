#!/usr/bin/env bash
# ==============================================================================
# Week 4: Feature Fusion Experiments Script
# Trains:
#   1. Early Concatenation Fusion (concat)
#   2. Gated Fusion (gated)
#   3. Cross-Attention Fusion (cross_attention)
# Compares against LCNN baseline (5.45% EER)
# ==============================================================================
set -euo pipefail

# Require nihar_sagar Conda environment
if [ "${CONDA_DEFAULT_ENV:-}" != "${CONDA_ENV:-nihar_sagar}" ]; then
    echo "ERROR: Activate the nihar_sagar Conda environment first."
    echo "Run: conda activate nihar_sagar"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

echo "============================================================"
echo " Week 4: Training Layer-Aware Feature Fusion Models"
echo "============================================================"
echo "Active Conda Environment : ${CONDA_DEFAULT_ENV}"
echo "Python Executable        : $(which python)"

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

TRAIN_PROTO="${DATA_ROOT}/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.train.trn.txt"
DEV_PROTO="${DATA_ROOT}/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.dev.trl.txt"

CQT_TRAIN="outputs/cqt_cache/train"
CQT_DEV="outputs/cqt_cache/dev"
WAVLM_TRAIN="outputs/wavlm_cache/train"
WAVLM_DEV="outputs/wavlm_cache/dev"
LOG_DIR="outputs/logs"
CHECKPOINT_DIR="outputs/checkpoints"

mkdir -p "${LOG_DIR}" "${CHECKPOINT_DIR}"

# Pre-checks
for d in "${CQT_TRAIN}" "${CQT_DEV}" "${WAVLM_TRAIN}" "${WAVLM_DEV}"; do
    if [ ! -d "$d" ] || [ -z "$(ls -A "$d" 2>/dev/null)" ]; then
        echo "ERROR: Required feature cache directory is missing or empty: $d"
        exit 1
    fi
done

echo "All CQT and WavLM caches verified!"

# ------------------------------------------------------------
# 1. Early Concatenation Fusion
# ------------------------------------------------------------
echo "============================================================"
echo " [1/3] Training Early Concatenation Fusion..."
echo "============================================================"
python train_fusion.py \
    --fusion_type concat \
    --cqt_train "${CQT_TRAIN}" \
    --cqt_dev "${CQT_DEV}" \
    --wavlm_train "${WAVLM_TRAIN}" \
    --wavlm_dev "${WAVLM_DEV}" \
    --train_proto "${TRAIN_PROTO}" \
    --dev_proto "${DEV_PROTO}" \
    --epochs 15 \
    --batch_size 128 \
    --lr 0.0001 \
    2>&1 | tee "${LOG_DIR}/fusion_concat.log"

# ------------------------------------------------------------
# 2. Gated Fusion
# ------------------------------------------------------------
echo "============================================================"
echo " [2/3] Training Gated Fusion..."
echo "============================================================"
python train_fusion.py \
    --fusion_type gated \
    --cqt_train "${CQT_TRAIN}" \
    --cqt_dev "${CQT_DEV}" \
    --wavlm_train "${WAVLM_TRAIN}" \
    --wavlm_dev "${WAVLM_DEV}" \
    --train_proto "${TRAIN_PROTO}" \
    --dev_proto "${DEV_PROTO}" \
    --epochs 15 \
    --batch_size 128 \
    --lr 0.0001 \
    2>&1 | tee "${LOG_DIR}/fusion_gated.log"

# ------------------------------------------------------------
# 3. Cross-Attention Fusion
# ------------------------------------------------------------
echo "============================================================"
echo " [3/3] Training Cross-Attention Fusion..."
echo "============================================================"
python train_fusion.py \
    --fusion_type cross_attention \
    --cqt_train "${CQT_TRAIN}" \
    --cqt_dev "${CQT_DEV}" \
    --wavlm_train "${WAVLM_TRAIN}" \
    --wavlm_dev "${WAVLM_DEV}" \
    --train_proto "${TRAIN_PROTO}" \
    --dev_proto "${DEV_PROTO}" \
    --epochs 15 \
    --batch_size 128 \
    --lr 0.0001 \
    2>&1 | tee "${LOG_DIR}/fusion_cross_attention.log"

echo "============================================================"
echo " ALL FUSION EXPERIMENTS COMPLETED!"
echo " Summary results saved to outputs/fusion_results.json"
echo "============================================================"
