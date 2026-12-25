#!/usr/bin/env bash
# ==============================================================================
# Week 5: Cross-Dataset Generalization Evaluation
# Caches features for ASVspoof 2017 V2 Eval, then runs zero-shot evaluation
# using models trained on ASVspoof 2019 PA.
# ==============================================================================
set -euo pipefail

if [ "${CONDA_DEFAULT_ENV:-}" != "${CONDA_ENV:-nihar_sagar}" ]; then
    echo "ERROR: Activate the nihar_sagar Conda environment first."
    echo "Run: conda activate nihar_sagar"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

echo "============================================================"
echo " Cross-Dataset Generalization Evaluation"
echo " Train: ASVspoof 2019 PA  →  Test: ASVspoof 2017 V2 Eval"
echo "============================================================"
echo "Python: $(which python)"
echo ""

# ── Locate ASVspoof 2017 V2 dataset ──────────────────────────
# Try multiple possible locations
for candidate in \
    "${SCRIPT_DIR}/../ASVspoof2017_V2_eval" \
    "${HOME}/nihar_sagar/ASVspoof2017_V2_eval" \
    "${SCRIPT_DIR}/../../ASVspoof2017_V2_eval"; do
    if [ -d "$candidate" ]; then
        DATA_2017="$candidate"
        break
    fi
done

if [ -z "${DATA_2017:-}" ]; then
    echo "ERROR: Could not find ASVspoof2017_V2_eval directory."
    echo "Checked relative to script and ~/nihar_sagar/"
    exit 1
fi

# Protocol file
for candidate in \
    "${SCRIPT_DIR}/../protocol_V2/ASVspoof2017_V2_eval.trl.txt" \
    "${HOME}/nihar_sagar/protocol_V2/ASVspoof2017_V2_eval.trl.txt" \
    "${SCRIPT_DIR}/../../protocol_V2/ASVspoof2017_V2_eval.trl.txt"; do
    if [ -f "$candidate" ]; then
        PROTO_2017="$candidate"
        break
    fi
done

if [ -z "${PROTO_2017:-}" ]; then
    echo "ERROR: Could not find ASVspoof2017_V2_eval.trl.txt protocol file."
    exit 1
fi

echo "2017 Audio Dir : ${DATA_2017}"
echo "2017 Protocol  : ${PROTO_2017}"

CQT_2017="outputs/cqt_cache/2017_eval"
WAVLM_2017="outputs/wavlm_cache/2017_eval"
LOG_DIR="outputs/logs"

mkdir -p "${CQT_2017}" "${WAVLM_2017}" "${LOG_DIR}"

# ── Step 1: Cache CQT for 2017 V2 Eval ──────────────────────
echo ""
echo "============================================================"
echo " Step 1/3: Caching CQT for ASVspoof 2017 V2 Eval (13,306 files)"
echo "============================================================"
python scripts/cache_cqt_2017.py \
    --audio_dir "${DATA_2017}" \
    --protocol "${PROTO_2017}" \
    --out_dir "${CQT_2017}" \
    --workers 16 \
    2>&1 | tee "${LOG_DIR}/cache_cqt_2017.log"

# ── Step 2: Cache WavLM for 2017 V2 Eval ────────────────────
echo ""
echo "============================================================"
echo " Step 2/3: Caching WavLM for ASVspoof 2017 V2 Eval"
echo "============================================================"
python scripts/cache_wavlm_2017.py \
    --audio_dir "${DATA_2017}" \
    --protocol "${PROTO_2017}" \
    --out_dir "${WAVLM_2017}" \
    2>&1 | tee "${LOG_DIR}/cache_wavlm_2017.log"

# ── Step 3: Zero-Shot Evaluation ─────────────────────────────
echo ""
echo "============================================================"
echo " Step 3/3: Zero-Shot Cross-Dataset Evaluation"
echo "============================================================"
python eval_cross_dataset.py \
    --protocol "${PROTO_2017}" \
    --cqt_dir "${CQT_2017}" \
    --wavlm_dir "${WAVLM_2017}" \
    --checkpoint_dir "outputs/checkpoints" \
    --out_json "outputs/cross_dataset_results.json" \
    2>&1 | tee "${LOG_DIR}/cross_dataset_eval.log"

echo ""
echo "============================================================"
echo " Cross-Dataset Evaluation Complete!"
echo " Results: outputs/cross_dataset_results.json"
echo " Log:     outputs/logs/cross_dataset_eval.log"
echo "============================================================"
