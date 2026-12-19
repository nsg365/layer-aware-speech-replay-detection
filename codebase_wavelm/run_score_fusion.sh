#!/usr/bin/env bash
# ==============================================================================
# Week 6: Score-Level Fusion Sweep (WavLM-only + LCNN-CQT)
#
# Diagnostic: does the CQT branch add any complementary information on 2017 V2?
# Uses the trained lcnn_wrap_best.pt and wavlm_only_best.pt; no training, ~5 min.
#
# Usage (from the repo root on the lab server):
#   ./codebase_wavelm/run_score_fusion.sh 2>&1 | tee outputs/logs/score_fusion.out
# ==============================================================================
set -euo pipefail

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

for ckpt in lcnn_wrap_best.pt wavlm_only_best.pt; do
    if [ ! -f "${CHECKPOINT_DIR}/${ckpt}" ]; then
        echo "ERROR: ${CHECKPOINT_DIR}/${ckpt} not found (run run_padding_experiment.sh all and run_wavlm_baseline.sh first)."
        exit 1
    fi
done

echo "============================================================"
echo " Score-Level Fusion Sweep (WavLM-only + LCNN-CQT)"
echo " Python: $(which python)"
echo "============================================================"
python "${SCRIPT_DIR}/score_fusion_sweep.py" \
    --dev_proto "${DEV_PROTO}" \
    --cqt_dev "${CQT_DEV}" \
    --wavlm_dev "${WAVLM_DEV}" \
    --protocol_2017 "${PROTO_2017}" \
    --cqt_2017 "${CQT_2017}" \
    --wavlm_2017 "${WAVLM_2017}" \
    --checkpoint_dir "${CHECKPOINT_DIR}" \
    --lcnn_ckpt lcnn_wrap_best.pt \
    --wavlm_ckpt wavlm_only_best.pt \
    --pad_mode wrap \
    --out_json "outputs/score_fusion_sweep.json" \
    2>&1 | tee "${LOG_DIR}/score_fusion_sweep.log"
