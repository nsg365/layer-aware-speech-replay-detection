#!/usr/bin/env bash
# ==============================================================================
# Plan Step 0: Bi-resolution LCNN on CQT with within-sample similarity loss (WSSL)
#
# Adapts Muralikrishna's bi-resolution processing (Ch. 4) and WSSL (Ch. 5) to replay
# detection. Two LCNN branches see the CQT at full and half temporal resolution.
#   none      cross-entropy only
#   maximize  reversed WSSL: keep what both resolutions share (the channel / replay cue)
#   minimize  thesis WSSL: suppress what both share (negative control; expected to hurt)
# Each variant: 2019 PA train, best epoch on 2019 dev, zero-shot 2017 V2 eval.
#
# Usage (from the repo root on the lab server):
#   ./codebase_wavelm/run_biresolution.sh 2>&1 | tee outputs/logs/biresolution.out          # all three
#   ./codebase_wavelm/run_biresolution.sh maximize 2>&1 | tee outputs/logs/biresolution.out # one variant
#   EPOCHS=10 ./codebase_wavelm/run_biresolution.sh ...                                      # shorter runs
#   SKIP=0 ./codebase_wavelm/run_biresolution.sh none ...   # control: both branches at full resolution
#   SEED=1 ./codebase_wavelm/run_biresolution.sh none ...   # repeat with another random seed
# ==============================================================================
set -euo pipefail

VARIANTS="${1:-none maximize minimize}"
for v in ${VARIANTS}; do
    if [ "${v}" != "none" ] && [ "${v}" != "maximize" ] && [ "${v}" != "minimize" ]; then
        echo "Usage: $0 [none|maximize|minimize]   (no argument runs all three)"
        exit 1
    fi
done
EPOCHS="${EPOCHS:-20}"
WSS_WEIGHT="${WSS_WEIGHT:-0.3}"
SKIP="${SKIP:-1}"
SEED="${SEED:-0}"
# Defaults keep the original run names; other values get _skipN / _seedN suffixes
TAG=""
if [ "${SKIP}" != "1" ]; then
    TAG="_skip${SKIP}"
fi
if [ "${SEED}" != "0" ]; then
    TAG="${TAG}_seed${SEED}"
fi

if [ "${CONDA_DEFAULT_ENV:-}" != "${CONDA_ENV:-nihar_sagar}" ]; then
    echo "ERROR: Activate the nihar_sagar Conda environment first."
    echo "Run: conda activate nihar_sagar"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Work in whichever directory holds outputs/cqt_cache (next to the code, or the
# repo root one level up). Override with WORK_DIR=/path if needed.
if [ -z "${WORK_DIR:-}" ]; then
    if [ -d "${SCRIPT_DIR}/outputs/cqt_cache" ]; then
        WORK_DIR="${SCRIPT_DIR}"
    elif [ -d "${SCRIPT_DIR}/../outputs/cqt_cache" ]; then
        WORK_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
    else
        echo "ERROR: Could not find outputs/cqt_cache next to or above ${SCRIPT_DIR}. Set WORK_DIR."
        exit 1
    fi
fi
cd "${WORK_DIR}"
echo "Working directory (outputs/ root): ${WORK_DIR}"

# ── Locate protocols ─────────────────────────────────────────
for candidate in \
    "${WORK_DIR}/../ASVspoof2019_PA/PA" \
    "${SCRIPT_DIR}/../ASVspoof2019_PA/PA" \
    "${HOME}/nihar_sagar/ASVspoof2019_PA/PA" \
    "${SCRIPT_DIR}/../ASVspoof2019_PA" \
    "${HOME}/nihar_sagar/ASVspoof2019_PA"; do
    if [ -d "$candidate/ASVspoof2019_PA_cm_protocols" ]; then
        DATA_ROOT="$candidate"
        break
    fi
done
if [ -z "${DATA_ROOT:-}" ]; then
    echo "ERROR: Could not find ASVspoof2019_PA protocols."
    exit 1
fi

for candidate in \
    "${WORK_DIR}/../protocol_V2/ASVspoof2017_V2_eval.trl.txt" \
    "${SCRIPT_DIR}/../protocol_V2/ASVspoof2017_V2_eval.trl.txt" \
    "${HOME}/nihar_sagar/protocol_V2/ASVspoof2017_V2_eval.trl.txt"; do
    if [ -f "$candidate" ]; then
        PROTO_2017="$candidate"
        break
    fi
done
if [ -z "${PROTO_2017:-}" ]; then
    echo "ERROR: Could not find ASVspoof2017_V2_eval.trl.txt protocol file."
    exit 1
fi

TRAIN_PROTO="${DATA_ROOT}/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.train.trn.txt"
DEV_PROTO="${DATA_ROOT}/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.dev.trl.txt"

CQT_TRAIN="outputs/cqt_cache/train"
CQT_DEV="outputs/cqt_cache/dev"
CQT_2017="outputs/cqt_cache/2017_eval"
WAVLM_TRAIN="outputs/wavlm_cache/train"
WAVLM_DEV="outputs/wavlm_cache/dev"
WAVLM_2017="outputs/wavlm_cache/2017_eval"
LOG_DIR="outputs/logs"
CHECKPOINT_DIR="outputs/checkpoints"

mkdir -p "${LOG_DIR}" "${CHECKPOINT_DIR}"

for d in "${CQT_TRAIN}" "${CQT_DEV}" "${CQT_2017}" "${WAVLM_TRAIN}" "${WAVLM_DEV}" "${WAVLM_2017}"; do
    if [ ! -d "$d" ] || [ -z "$(ls -A "$d" 2>/dev/null)" ]; then
        echo "ERROR: Required feature cache directory is missing or empty: $d"
        exit 1
    fi
done

echo "============================================================"
echo " Bi-resolution LCNN + WSSL | variants: ${VARIANTS} | epochs: ${EPOCHS} | wss_weight: ${WSS_WEIGHT} | skip: ${SKIP} | seed: ${SEED}"
echo " Python: $(which python)"
echo "============================================================"

for MODE in ${VARIANTS}; do
    echo ""
    echo "============================================================"
    echo " Training bi-resolution LCNN, wss_mode=${MODE}, skip=${SKIP}"
    echo "============================================================"
    python "${SCRIPT_DIR}/train_biresolution.py" \
        --train_dir "${CQT_TRAIN}" \
        --train_proto "${TRAIN_PROTO}" \
        --dev_dir "${CQT_DEV}" \
        --dev_proto "${DEV_PROTO}" \
        --cqt_2017 "${CQT_2017}" \
        --protocol_2017 "${PROTO_2017}" \
        --wss_mode "${MODE}" \
        --wss_weight "${WSS_WEIGHT}" \
        --skip "${SKIP}" \
        --seed "${SEED}" \
        --tag "${TAG}" \
        --epochs "${EPOCHS}" \
        --save_dir "${CHECKPOINT_DIR}" \
        --out_json "${BIRES_OUT_JSON:-outputs/biresolution_results.json}" \
        2>&1 | tee "${LOG_DIR}/biresolution_${MODE}${TAG}.log"
done

echo ""
echo "============================================================"
echo " Bi-resolution Experiments Complete!"
echo "  Results: outputs/biresolution_results.json"
echo "  Reference single-branch LCNN: 2019 dev 6.61% | 2017 eval 49.08%"
echo "============================================================"
