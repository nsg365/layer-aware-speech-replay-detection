#!/usr/bin/env bash
# ==============================================================================
# Week 6: Branch-Balanced Fusion (against modality laziness)
#
# The cross-domain probe showed a linear probe on WavLM alone reaches 34.11% EER
# on 2017 V2, while the fusion models sit at 41-44%: the fusion leans on the CQT
# branch, which does not transfer. This script retrains Concat/Gated fusion with:
#   --aux_weight 0.5         per-branch auxiliary losses
#   --modality_dropout 0.3   one branch zeroed for 30% of training samples
#   --standardize_wavlm      WavLM input z-scored with 2019 train statistics
#
# Usage:
#   ./run_fusion_balance.sh main       # Gated + Concat with all three changes (~1-1.5 h)
#   ./run_fusion_balance.sh ablation   # Gated with each change alone (~1.5-2 h)
#   ./run_fusion_balance.sh all        # main, then ablation
#   PAD_MODE=constant ./run_fusion_balance.sh main   # legacy padding (default: wrap)
#
# Background run on the lab server (from the repo root):
#   nohup ./codebase_wavelm/run_fusion_balance.sh main > outputs/logs/fusion_balance.out 2>&1 &
# ==============================================================================
set -euo pipefail

MODE="${1:-main}"
if [ "${MODE}" != "main" ] && [ "${MODE}" != "ablation" ] && [ "${MODE}" != "all" ]; then
    echo "Usage: $0 [main|ablation|all]"
    exit 1
fi
PAD_MODE="${PAD_MODE:-wrap}"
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

RESULTS_2017="outputs/cross_dataset_results_balance.json"

echo "============================================================"
echo " Branch-Balanced Fusion (mode: ${MODE} | pad_mode: ${PAD_MODE})"
echo " Python: $(which python)"
echo "============================================================"

# train_and_eval <fusion_type> <tag> [extra train_fusion.py flags...]
train_and_eval() {
    local fusion="$1" tag="$2"
    shift 2
    echo ""
    echo "============================================================"
    echo " Training ${fusion} fusion, tag ${tag}: $*"
    echo "============================================================"
    python "${SCRIPT_DIR}/train_fusion.py" \
        --fusion_type "${fusion}" \
        --cqt_train "${CQT_TRAIN}" \
        --cqt_dev "${CQT_DEV}" \
        --wavlm_train "${WAVLM_TRAIN}" \
        --wavlm_dev "${WAVLM_DEV}" \
        --train_proto "${TRAIN_PROTO}" \
        --dev_proto "${DEV_PROTO}" \
        --epochs "${EPOCHS}" \
        --batch_size 128 \
        --lr 0.0001 \
        --pad_mode "${PAD_MODE}" \
        --random_crop \
        --tag "${tag}" \
        --save_dir "${CHECKPOINT_DIR}" \
        "$@" \
        2>&1 | tee "${LOG_DIR}/fusion_${fusion}${tag}.log"

    echo " Zero-shot 2017 eval for tag ${tag}"
    python "${SCRIPT_DIR}/eval_cross_dataset.py" \
        --protocol "${PROTO_2017}" \
        --cqt_dir "${CQT_2017}" \
        --wavlm_dir "${WAVLM_2017}" \
        --checkpoint_dir "${CHECKPOINT_DIR}" \
        --pad_mode "${PAD_MODE}" \
        --tag "${tag}" \
        --out_json "${RESULTS_2017}" \
        --append_json \
        2>&1 | tee "${LOG_DIR}/cross_dataset${tag}.log"
}

if [ "${MODE}" = "main" ] || [ "${MODE}" = "all" ]; then
    ALL_FLAGS=(--aux_weight 0.5 --modality_dropout 0.3 --standardize_wavlm)
    train_and_eval gated  "_${PAD_MODE}_balanced" "${ALL_FLAGS[@]}"
    train_and_eval concat "_${PAD_MODE}_balanced" "${ALL_FLAGS[@]}"
fi

if [ "${MODE}" = "ablation" ] || [ "${MODE}" = "all" ]; then
    train_and_eval gated "_${PAD_MODE}_aux"   --aux_weight 0.5
    train_and_eval gated "_${PAD_MODE}_mdrop" --modality_dropout 0.3
    train_and_eval gated "_${PAD_MODE}_std"   --standardize_wavlm
fi

echo ""
echo "============================================================"
echo " Branch-Balanced Fusion Complete!"
echo "  2019 dev (in-domain)    : outputs/fusion_results.json (keys *_${PAD_MODE}_*)"
echo "  2017 eval (zero-shot)   : ${RESULTS_2017}"
echo "============================================================"
