#!/usr/bin/env bash
# ==============================================================================
# Week 6: WavLM-only Baseline + In-Domain Layer Probe
#
# Completes the CQT-only vs WavLM-only vs Fusion comparison:
#   Step 1: layer probe (2019 train -> 2019 dev and 2017 eval), fills the in-domain cell
#   Step 2: WavLM-only baseline (same layer-weighted branch and head as the fusion
#           models, no CQT), raw and standardized input, each evaluated on 2017
# Uses cached WavLM features only; no CQT is loaded, so training is fast.
#
# Usage (from the repo root on the lab server):
#   ./codebase_wavelm/run_wavlm_baseline.sh 2>&1 | tee outputs/logs/wavlm_baseline.out
# ==============================================================================
set -euo pipefail

EPOCHS="${EPOCHS:-15}"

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

RESULTS_2017="outputs/cross_dataset_results_wavlm_only.json"

echo "============================================================"
echo " WavLM-only Baseline + In-Domain Layer Probe"
echo " Python: $(which python)"
echo "============================================================"

# ── Step 1: Layer probe with 2019 dev ────────────────────────
echo ""
echo "============================================================"
echo " Step 1: Layer probing (2019 train -> 2019 dev, 2017 eval)"
echo "============================================================"
python "${SCRIPT_DIR}/probe_layers_cross.py" \
    --train_dir "${WAVLM_TRAIN}" \
    --train_proto "${TRAIN_PROTO}" \
    --dev_dir "${WAVLM_DEV}" \
    --dev_proto "${DEV_PROTO}" \
    --target_dir "${WAVLM_2017}" \
    --target_proto "${PROTO_2017}" \
    --out_file "outputs/layer_probe_cross_results.json" \
    2>&1 | tee "${LOG_DIR}/layer_probe_cross.log"

# ── Step 2: WavLM-only baseline, raw and standardized input ──
for TAG in "" "_std"; do
    EXTRA=()
    if [ "${TAG}" = "_std" ]; then
        EXTRA=(--standardize_wavlm)
    fi
    echo ""
    echo "============================================================"
    echo " Step 2: Training WavLM-only baseline${TAG:+ (standardized input)}"
    echo "============================================================"
    python "${SCRIPT_DIR}/train_fusion.py" \
        --fusion_type wavlm_only \
        --cqt_train "${CQT_TRAIN}" \
        --cqt_dev "${CQT_DEV}" \
        --wavlm_train "${WAVLM_TRAIN}" \
        --wavlm_dev "${WAVLM_DEV}" \
        --train_proto "${TRAIN_PROTO}" \
        --dev_proto "${DEV_PROTO}" \
        --epochs "${EPOCHS}" \
        --batch_size 128 \
        --lr 0.0001 \
        --tag "${TAG}" \
        --save_dir "${CHECKPOINT_DIR}" \
        ${EXTRA[@]+"${EXTRA[@]}"} \
        2>&1 | tee "${LOG_DIR}/wavlm_only${TAG}.log"

    echo " Zero-shot 2017 eval for wavlm_only${TAG}"
    python "${SCRIPT_DIR}/eval_cross_dataset.py" \
        --protocol "${PROTO_2017}" \
        --cqt_dir "${CQT_2017}" \
        --wavlm_dir "${WAVLM_2017}" \
        --checkpoint_dir "${CHECKPOINT_DIR}" \
        --models wavlm_only \
        --tag "${TAG}" \
        --out_json "${RESULTS_2017}" \
        --append_json \
        2>&1 | tee "${LOG_DIR}/cross_dataset_wavlm_only${TAG}.log"
done

echo ""
echo "============================================================"
echo " WavLM-only Baseline Complete!"
echo "  Layer probe (2019 dev + 2017) : outputs/layer_probe_cross_results.json"
echo "  2019 dev (in-domain)          : outputs/fusion_results.json (wavlm_only, wavlm_only_std)"
echo "  2017 eval (zero-shot)         : ${RESULTS_2017}"
echo "============================================================"
