#!/usr/bin/env bash
# ==============================================================================
# Teacher-student domain adaptation (mean teacher) for ECAPA-TDNN on early WavLM layers
#
# Student trained on labeled 2019 PA (same recipe as run_ecapa.sh); teacher = EMA of the
# student; consistency on UNLABELED 2017 V2 train+dev audio (labels never read).
# Epoch selected on the teacher's 2019 dev EER; 2017 V2 eval is never used in training.
# Unsupervised domain adaptation (uses unlabeled target audio), not zero-shot.
#
# Usage (from the repo root on the lab server):
#   ./codebase_wavelm/run_mean_teacher.sh 2>&1 | tee outputs/logs/mean_teacher.out
# Options (environment): SEED (0), CONS (10), EPOCHS (10), LAYERS (0-4), TRIM (40),
#   BACKEND (speechbrain), BATCH (64)
# ==============================================================================
set -euo pipefail

SEED="${SEED:-0}"
CONS="${CONS:-10}"
EPOCHS="${EPOCHS:-10}"
LAYERS="${LAYERS:-0-4}"
TRIM="${TRIM:-40}"
BACKEND="${BACKEND:-speechbrain}"
BATCH="${BATCH:-64}"
TAG=""
if [ "${SEED}" != "0" ]; then
    TAG="_seed${SEED}"
fi

if [ "${CONDA_DEFAULT_ENV:-}" != "nihar_sagar" ]; then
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

# ── Locate raw audio ─────────────────────────────────────────
TRAIN_AUDIO="${DATA_ROOT}/ASVspoof2019_PA_train/flac"
DEV_AUDIO="${DATA_ROOT}/ASVspoof2019_PA_dev/flac"
for candidate in \
    "${WORK_DIR}/../ASVspoof2017_V2_eval" \
    "${SCRIPT_DIR}/../ASVspoof2017_V2_eval" \
    "${HOME}/nihar_sagar/ASVspoof2017_V2_eval"; do
    if [ -d "$candidate" ]; then
        AUDIO_2017="$candidate"
        break
    fi
done
if [ -z "${AUDIO_2017:-}" ]; then
    echo "ERROR: Could not find ASVspoof2017_V2_eval."
    exit 1
fi
DIR_2017="$(dirname "${AUDIO_2017}")"
PROTO_DIR_2017="$(dirname "${PROTO_2017}")"
for f in "${TRAIN_AUDIO}" "${DEV_AUDIO}" \
         "${DIR_2017}/ASVspoof2017_V2_train" "${DIR_2017}/ASVspoof2017_V2_dev" \
         "${PROTO_DIR_2017}/ASVspoof2017_V2_train.trn.txt" "${PROTO_DIR_2017}/ASVspoof2017_V2_dev.trl.txt"; do
    if [ ! -e "$f" ]; then
        echo "ERROR: Not found: $f"
        exit 1
    fi
done

echo "============================================================"
echo " Mean-teacher domain adaptation | layers ${LAYERS} | cons ${CONS} | epochs ${EPOCHS} | trim ${TRIM} | seed ${SEED}"
echo " Python: $(which python)"
echo "============================================================"

python "${SCRIPT_DIR}/train_mean_teacher.py" \
    --train_audio "${TRAIN_AUDIO}" \
    --train_proto "${TRAIN_PROTO}" \
    --dev_audio "${DEV_AUDIO}" \
    --dev_proto "${DEV_PROTO}" \
    --audio_2017 "${AUDIO_2017}" \
    --protocol_2017 "${PROTO_2017}" \
    --unlabeled_audio_2017 "${DIR_2017}/ASVspoof2017_V2_train" "${DIR_2017}/ASVspoof2017_V2_dev" \
    --unlabeled_proto_2017 "${PROTO_DIR_2017}/ASVspoof2017_V2_train.trn.txt" "${PROTO_DIR_2017}/ASVspoof2017_V2_dev.trl.txt" \
    --layers "${LAYERS}" \
    --backend "${BACKEND}" \
    --trim_db "${TRIM}" \
    --cons_weight "${CONS}" \
    --epochs "${EPOCHS}" \
    --batch_size "${BATCH}" \
    --seed "${SEED}" \
    --tag "${TAG}" \
    --save_dir "${CHECKPOINT_DIR}" \
    --out_json "outputs/mean_teacher_results.json" \
    2>&1 | tee "${LOG_DIR}/mean_teacher_cons${CONS}${TAG}.log"
