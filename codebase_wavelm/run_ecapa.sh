#!/usr/bin/env bash
# ==============================================================================
# Plan Step 1: ECAPA-TDNN on frame-level features from early WavLM layers
#
# Frozen WavLM-Base+ runs on the fly (only transformer blocks up to the highest
# requested layer are kept); a learnable softmax weighting over the layers feeds
# ECAPA-TDNN with attentive statistics pooling. Train 2019 PA, select on 2019 dev,
# zero-shot 2017 V2 eval. Needs the raw audio (2019 PA flac, 2017 V2 wav).
#
# Usage (from the repo root on the lab server):
#   ./codebase_wavelm/run_ecapa.sh timing 2>&1 | tee outputs/logs/ecapa_timing.out   # speed test, ~5 min
#   ./codebase_wavelm/run_ecapa.sh train  2>&1 | tee outputs/logs/ecapa.out          # full run
# Options (environment): EPOCHS (10), LAYERS (0-4), CHANNELS (512), BATCH (64), SEED (0),
#   BACKEND (ours | speechbrain: SpeechBrain's reference ECAPA_TDNN, needs `pip install speechbrain`),
#   ARCH (single | bires: two ECAPA branches at full and half frame rate), SKIP (1; 0 = capacity control),
#   TRIM (0; e.g. 40 = trim leading/trailing silence more than 40 dB below the peak),
#   ADV (0; e.g. 0.3 = domain-adversarial training against the 27 2019 PA environments),
#   TRAIN_ON (2019pa | 2017v2: train on 2017 V2 train, select on 2017 dev, test 2017 eval + 2019 dev),
#   INIT (checkpoint file name in outputs/checkpoints to fine-tune from), FRAC (1.0), LR (0.001),
#   TRAIN_ON=remasc (train on converted ReMASC core; test 2017 eval, ReMASC eval, 2019 dev),
#   REMASC_EVAL=1 (also test any run on ReMASC eval). ReMASC is looked up as ReMASC_16k next to the datasets.
#   With TRAIN_ON=remasc (diversity ablation): PLAYBACK / RECORDERS / ENVS (ids to keep, e.g. 1,3),
#   PER_CLASS (replayed and genuine training clips each; 0 = all), NO_2019=1 (skip the 2019 dev test),
#   SELECT_LAST=1 (keep the final epoch instead of selecting on held-out ReMASC speakers),
#   OUT_JSON_OVERRIDE (results file).
# ==============================================================================
set -euo pipefail

MODE="${1:-timing}"
if [ "${MODE}" != "timing" ] && [ "${MODE}" != "train" ]; then
    echo "Usage: $0 [timing|train]"
    exit 1
fi
EPOCHS="${EPOCHS:-10}"
LAYERS="${LAYERS:-0-4}"
CHANNELS="${CHANNELS:-512}"
BATCH="${BATCH:-64}"
SEED="${SEED:-0}"
BACKEND="${BACKEND:-ours}"
ARCH="${ARCH:-single}"
SKIP="${SKIP:-1}"
TRIM="${TRIM:-0}"
ADV="${ADV:-0}"
TRAIN_ON="${TRAIN_ON:-2019pa}"
INIT="${INIT:-}"
FRAC="${FRAC:-1.0}"
LR="${LR:-0.001}"
REMASC_EVAL="${REMASC_EVAL:-0}"
PLAYBACK="${PLAYBACK:-}"
RECORDERS="${RECORDERS:-}"
ENVS="${ENVS:-}"
PER_CLASS="${PER_CLASS:-0}"
NO_2019="${NO_2019:-0}"
SELECT_LAST="${SELECT_LAST:-0}"
ADV_TAG=""
if [ "${ADV}" != "0" ]; then
    ADV_TAG="_advenv${ADV}"
fi
TRIM_TAG=""
if [ "${TRIM}" != "0" ]; then
    TRIM_TAG="_trim${TRIM}"
fi
SKIP_TAG=""
if [ "${ARCH}" = "bires" ] && [ "${SKIP}" != "1" ]; then
    SKIP_TAG="_skip${SKIP}"
fi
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
for d in "${TRAIN_AUDIO}" "${DEV_AUDIO}" "${AUDIO_2017:-}"; do
    if [ -z "$d" ] || [ ! -d "$d" ]; then
        echo "ERROR: Audio directory not found: ${d:-ASVspoof2017_V2_eval}"
        exit 1
    fi
done

# 2017 V2 train/dev (only needed with TRAIN_ON=2017v2), next to the eval set
EXTRA_ARGS=()
OUT_JSON="outputs/ecapa_results.json"
if [ "${TRAIN_ON}" = "2017v2" ]; then
    DIR_2017="$(dirname "${AUDIO_2017}")"
    PROTO_DIR_2017="$(dirname "${PROTO_2017}")"
    for f in "${DIR_2017}/ASVspoof2017_V2_train" "${DIR_2017}/ASVspoof2017_V2_dev" \
             "${PROTO_DIR_2017}/ASVspoof2017_V2_train.trn.txt" "${PROTO_DIR_2017}/ASVspoof2017_V2_dev.trl.txt"; do
        if [ ! -e "$f" ]; then
            echo "ERROR: Needed for TRAIN_ON=2017v2 but not found: $f"
            exit 1
        fi
    done
    EXTRA_ARGS+=(--train_on 2017v2
                 --train_audio_2017 "${DIR_2017}/ASVspoof2017_V2_train"
                 --train_proto_2017 "${PROTO_DIR_2017}/ASVspoof2017_V2_train.trn.txt"
                 --dev_audio_2017 "${DIR_2017}/ASVspoof2017_V2_dev"
                 --dev_proto_2017 "${PROTO_DIR_2017}/ASVspoof2017_V2_dev.trl.txt")
    OUT_JSON="outputs/ecapa_2017_results.json"
fi
if [ "${TRAIN_ON}" = "remasc" ] || [ "${REMASC_EVAL}" = "1" ]; then
    REMASC_DIR=""
    for candidate in "${WORK_DIR}/../ReMASC_16k" "${HOME}/nihar_sagar/ReMASC_16k"; do
        if [ -f "${candidate}/core/meta.csv" ] && [ -f "${candidate}/eval/meta.csv" ]; then
            REMASC_DIR="$(cd "${candidate}" && pwd)"
            break
        fi
    done
    if [ -z "${REMASC_DIR}" ]; then
        echo "ERROR: Converted ReMASC (ReMASC_16k with core/ and eval/) not found. Run scripts/prepare_remasc.py first."
        exit 1
    fi
    EXTRA_ARGS+=(--remasc_dir "${REMASC_DIR}")
    if [ "${TRAIN_ON}" = "remasc" ]; then
        EXTRA_ARGS+=(--train_on remasc --remasc_per_class "${PER_CLASS}")
        OUT_JSON="outputs/ecapa_remasc_results.json"
        ABL_TAG=""
        if [ -n "${PLAYBACK}" ]; then EXTRA_ARGS+=(--remasc_playback "${PLAYBACK}"); ABL_TAG+="_pb${PLAYBACK//,/}"; fi
        if [ -n "${RECORDERS}" ]; then EXTRA_ARGS+=(--remasc_recorders "${RECORDERS}"); ABL_TAG+="_rec${RECORDERS//,/}"; fi
        if [ -n "${ENVS}" ]; then EXTRA_ARGS+=(--remasc_envs "${ENVS}"); ABL_TAG+="_env${ENVS//,/}"; fi
        if [ "${PER_CLASS}" != "0" ]; then ABL_TAG+="_n${PER_CLASS}"; fi
        if [ "${NO_2019}" = "1" ]; then EXTRA_ARGS+=(--skip_2019_test); fi
        if [ "${SELECT_LAST}" = "1" ]; then EXTRA_ARGS+=(--select_last); fi
    fi
fi
if [ -n "${INIT}" ]; then
    if [ ! -f "${CHECKPOINT_DIR}/${INIT}" ]; then
        echo "ERROR: Checkpoint to fine-tune from not found: ${CHECKPOINT_DIR}/${INIT}"
        exit 1
    fi
    EXTRA_ARGS+=(--init_ckpt "${CHECKPOINT_DIR}/${INIT}")
fi
RUN_TAG="${TAG}"
if [ "${TRAIN_ON}" = "2017v2" ]; then
    RUN_TAG="_train2017${INIT:+_ft}_frac${FRAC}${TAG}"
elif [ "${TRAIN_ON}" = "remasc" ]; then
    RUN_TAG="_trainremasc${INIT:+_ft}_frac${FRAC}${ABL_TAG}${TAG}"
fi

OUT_JSON="${OUT_JSON_OVERRIDE:-${OUT_JSON}}"

TIMING_ARGS=()
if [ "${MODE}" = "timing" ]; then
    TIMING_ARGS=(--timing_batches 30)
fi

echo "============================================================"
echo " ECAPA-TDNN on WavLM layers ${LAYERS} | mode: ${MODE} | epochs: ${EPOCHS} | channels: ${CHANNELS} | batch: ${BATCH} | seed: ${SEED} | backend: ${BACKEND} | arch: ${ARCH} | skip: ${SKIP} | trim: ${TRIM} | adv: ${ADV} | train_on: ${TRAIN_ON} | init: ${INIT:-none} | frac: ${FRAC} | lr: ${LR}${PLAYBACK:+ | playback: ${PLAYBACK}}${RECORDERS:+ | recorders: ${RECORDERS}}${ENVS:+ | envs: ${ENVS}} | per class: ${PER_CLASS}"
echo " Python: $(which python)"
echo " Audio: ${TRAIN_AUDIO} | ${DEV_AUDIO} | ${AUDIO_2017}"
echo "============================================================"

python "${SCRIPT_DIR}/train_ecapa.py" \
    --train_audio "${TRAIN_AUDIO}" \
    --train_proto "${TRAIN_PROTO}" \
    --dev_audio "${DEV_AUDIO}" \
    --dev_proto "${DEV_PROTO}" \
    --audio_2017 "${AUDIO_2017}" \
    --protocol_2017 "${PROTO_2017}" \
    --layers "${LAYERS}" \
    --channels "${CHANNELS}" \
    --backend "${BACKEND}" \
    --arch "${ARCH}" \
    --skip "${SKIP}" \
    --trim_db "${TRIM}" \
    --adv_env_weight "${ADV}" \
    --train_fraction "${FRAC}" \
    --lr "${LR}" \
    --batch_size "${BATCH}" \
    --epochs "${EPOCHS}" \
    --seed "${SEED}" \
    --tag "${TAG}" \
    --save_dir "${CHECKPOINT_DIR}" \
    --out_json "${OUT_JSON}" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
    ${TIMING_ARGS[@]+"${TIMING_ARGS[@]}"} \
    2>&1 | tee "${LOG_DIR}/ecapa_${MODE}_${BACKEND}_${ARCH}${SKIP_TAG}_L${LAYERS}${TRIM_TAG}${ADV_TAG}${RUN_TAG}.log"
