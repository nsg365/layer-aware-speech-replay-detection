#!/usr/bin/env bash
# ==============================================================================
# Week 6: CQT Padding Shortcut Experiment + Cross-Domain Layer Probing
#
# Legacy CQT loading pads short utterances with 0 dB (the per-utterance maximum
# after amplitude_to_db(ref=np.max)). In 2019 PA, bonafide utterances are padded
# more often than spoofs, so the pad width is a class shortcut that does not
# transfer to 2017 V2. This script tests that hypothesis using cached features only.
#
# Usage:
#   ./run_padding_experiment.sh quick   # Steps 1-2 only (~minutes, no training)
#   ./run_padding_experiment.sh all     # Steps 1-4 (retrains LCNN, Concat, Gated)
#   ./run_padding_experiment.sh cross_attention   # Same comparison for Cross-Attention fusion only
#
# Background run on the lab server:
#   nohup ./run_padding_experiment.sh all > outputs/logs/padding_experiment.out 2>&1 &
# ==============================================================================
set -euo pipefail

MODE="${1:-all}"
if [ "${MODE}" != "quick" ] && [ "${MODE}" != "all" ] && [ "${MODE}" != "cross_attention" ]; then
    echo "Usage: $0 [quick|all|cross_attention]"
    exit 1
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
echo " Padding Shortcut Experiment (mode: ${MODE})"
echo " Python: $(which python)"
echo "============================================================"

# ── Cross-Attention mode: legacy 2017 eval (both paddings), retrain, eval ──
if [ "${MODE}" = "cross_attention" ]; then
    for PAD in constant wrap; do
        if [ "${PAD}" = "constant" ]; then
            OUT_JSON="outputs/cross_dataset_results.json"
        else
            OUT_JSON="outputs/cross_dataset_results_legacy_evalwrap.json"
        fi
        echo ""
        echo "============================================================"
        echo " CA Step 1: Legacy Cross-Attention checkpoint, 2017 eval (${PAD} padding)"
        echo "============================================================"
        python "${SCRIPT_DIR}/eval_cross_dataset.py" \
            --protocol "${PROTO_2017}" \
            --cqt_dir "${CQT_2017}" \
            --wavlm_dir "${WAVLM_2017}" \
            --checkpoint_dir "${CHECKPOINT_DIR}" \
            --models cross_attention \
            --pad_mode "${PAD}" \
            --out_json "${OUT_JSON}" \
            --append_json \
            2>&1 | tee "${LOG_DIR}/cross_dataset_cross_attention_legacy_${PAD}.log"
    done

    echo ""
    echo "============================================================"
    echo " CA Step 2: Training Cross-Attention Fusion (wrap padding, random crop)"
    echo "============================================================"
    python "${SCRIPT_DIR}/train_fusion.py" \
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
        --pad_mode wrap \
        --random_crop \
        --tag _wrap \
        --save_dir "${CHECKPOINT_DIR}" \
        2>&1 | tee "${LOG_DIR}/fusion_cross_attention_wrap.log"

    echo ""
    echo "============================================================"
    echo " CA Step 3: Retrained Cross-Attention, 2017 eval with wrap padding"
    echo "============================================================"
    python "${SCRIPT_DIR}/eval_cross_dataset.py" \
        --protocol "${PROTO_2017}" \
        --cqt_dir "${CQT_2017}" \
        --wavlm_dir "${WAVLM_2017}" \
        --checkpoint_dir "${CHECKPOINT_DIR}" \
        --models cross_attention \
        --pad_mode wrap \
        --tag _wrap \
        --out_json "outputs/cross_dataset_results_wrap.json" \
        --append_json \
        2>&1 | tee "${LOG_DIR}/cross_dataset_cross_attention_wrap.log"

    echo ""
    echo "============================================================"
    echo " Cross-Attention Padding Experiment Complete!"
    echo "  Legacy, 0 dB padding   : outputs/cross_dataset_results.json (fusion_cross_attention)"
    echo "  Legacy, wrap eval      : outputs/cross_dataset_results_legacy_evalwrap.json"
    echo "  2019 dev (retrained)   : outputs/fusion_results.json (cross_attention_wrap)"
    echo "  2017 eval (retrained)  : outputs/cross_dataset_results_wrap.json (fusion_cross_attention_wrap)"
    echo "============================================================"
    exit 0
fi

# ── Step 1: Re-score existing checkpoints with wrap padding (no training) ──
echo ""
echo "============================================================"
echo " Step 1: Legacy checkpoints, 2017 eval with wrap padding"
echo "============================================================"
python "${SCRIPT_DIR}/eval_cross_dataset.py" \
    --protocol "${PROTO_2017}" \
    --cqt_dir "${CQT_2017}" \
    --wavlm_dir "${WAVLM_2017}" \
    --checkpoint_dir "${CHECKPOINT_DIR}" \
    --pad_mode wrap \
    --out_json "outputs/cross_dataset_results_legacy_evalwrap.json" \
    --append_json \
    2>&1 | tee "${LOG_DIR}/cross_dataset_legacy_evalwrap.log"

# ── Step 2: Cross-domain WavLM layer probing ─────────────────
echo ""
echo "============================================================"
echo " Step 2: Cross-domain layer probing (2019 train -> 2017 eval)"
echo "============================================================"
python "${SCRIPT_DIR}/probe_layers_cross.py" \
    --train_dir "${WAVLM_TRAIN}" \
    --train_proto "${TRAIN_PROTO}" \
    --target_dir "${WAVLM_2017}" \
    --target_proto "${PROTO_2017}" \
    --out_file "outputs/layer_probe_cross_results.json" \
    2>&1 | tee "${LOG_DIR}/layer_probe_cross.log"

if [ "${MODE}" = "quick" ]; then
    echo ""
    echo "Quick mode finished. Results:"
    echo "  outputs/cross_dataset_results_legacy_evalwrap.json"
    echo "  outputs/layer_probe_cross_results.json"
    exit 0
fi

# ── Step 3: Retrain with wrap padding + random crop ──────────
echo ""
echo "============================================================"
echo " Step 3a: Training LCNN-CQT (wrap padding, random crop)"
echo "============================================================"
python "${SCRIPT_DIR}/train.py" \
    --train_dir "${CQT_TRAIN}" \
    --train_proto "${TRAIN_PROTO}" \
    --dev_dir "${CQT_DEV}" \
    --dev_proto "${DEV_PROTO}" \
    --epochs 20 \
    --batch_size 128 \
    --lr 0.0001 \
    --save_dir "${CHECKPOINT_DIR}" \
    --pad_mode wrap \
    --random_crop \
    --ckpt_name lcnn_wrap_best.pt \
    2>&1 | tee "${LOG_DIR}/lcnn_wrap.log"

for FUSION in concat gated; do
    echo ""
    echo "============================================================"
    echo " Step 3: Training ${FUSION} Fusion (wrap padding, random crop)"
    echo "============================================================"
    python "${SCRIPT_DIR}/train_fusion.py" \
        --fusion_type "${FUSION}" \
        --cqt_train "${CQT_TRAIN}" \
        --cqt_dev "${CQT_DEV}" \
        --wavlm_train "${WAVLM_TRAIN}" \
        --wavlm_dev "${WAVLM_DEV}" \
        --train_proto "${TRAIN_PROTO}" \
        --dev_proto "${DEV_PROTO}" \
        --epochs 15 \
        --batch_size 128 \
        --lr 0.0001 \
        --pad_mode wrap \
        --random_crop \
        --tag _wrap \
        --save_dir "${CHECKPOINT_DIR}" \
        2>&1 | tee "${LOG_DIR}/fusion_${FUSION}_wrap.log"
done

# ── Step 4: Zero-shot evaluation of the retrained models ─────
echo ""
echo "============================================================"
echo " Step 4: Retrained models, 2017 eval with wrap padding"
echo "============================================================"
python "${SCRIPT_DIR}/eval_cross_dataset.py" \
    --protocol "${PROTO_2017}" \
    --cqt_dir "${CQT_2017}" \
    --wavlm_dir "${WAVLM_2017}" \
    --checkpoint_dir "${CHECKPOINT_DIR}" \
    --pad_mode wrap \
    --tag _wrap \
    --out_json "outputs/cross_dataset_results_wrap.json" \
    --append_json \
    2>&1 | tee "${LOG_DIR}/cross_dataset_wrap.log"

echo ""
echo "============================================================"
echo " Padding Experiment Complete!"
echo "  Legacy ckpts, wrap eval : outputs/cross_dataset_results_legacy_evalwrap.json"
echo "  Layer probe (cross)     : outputs/layer_probe_cross_results.json"
echo "  2019 dev (retrained)    : outputs/fusion_results.json (keys *_wrap)"
echo "  2017 eval (retrained)   : outputs/cross_dataset_results_wrap.json"
echo "============================================================"
