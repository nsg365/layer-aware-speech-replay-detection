#!/usr/bin/env bash
# ==============================================================================
# Other detector architectures on the same training corpora as the main ECAPA model, to check whether
# the effect of the training data depends on the model. Every run tests on 2017 V2 Eval, ReMASC Eval,
# 2019 PA Dev and the two ASVspoof 2021 PA hidden subsets, and writes per-clip log-odds scores to
# outputs/cm_scores_logit/ and EERs to outputs/baselines.json.
#
#   timing   a few batches of LCNN and AASIST on 2019 PA and ReMASC: projected hours per run (minutes)
#   lcnn     LCNN-9 on log-CQT          for every corpus and seed
#   aasist   AASIST on the raw waveform for every corpus and seed
#   gmm      CQCC-GMM (512 components): fit every corpus and seed, then score all test sets in one pass
#
# Corpora: 2019pa (2019 PA train, selected on 2019 PA Dev), 2017v2 (2017 V2 train / dev), remasc (ReMASC
# Core, 8 held-out speakers for selection), remasc_n1507 (ReMASC, 1,507 clips per class = 2017 V2 train size).
# Finished runs (already in outputs/baselines.json) are skipped, so a stopped step can be restarted.
#
# Usage (repo root on the lab server, nihar_sagar env active):
#   ./codebase_wavelm/run_baselines.sh timing 2>&1 | tee outputs/logs/baselines_timing.out
#   ./codebase_wavelm/run_baselines.sh lcnn   2>&1 | tee outputs/logs/baselines_lcnn.out
# Environment: SEEDS (default "0 1 2"), CORPORA (default "2017v2 remasc_n1507 remasc 2019pa"),
# NUM_WORKERS (default 16), TRIM (default 40), EPOCHS (default 10), MIN_SAMPLES (default 360000: at least
# that many training examples, i.e. ~120 epochs of 2017 V2 train, ~19 of ReMASC Core; 2019 PA keeps 10 epochs;
# 0 = plain epochs), and the data paths of run_phase0_server.sh.
# ==============================================================================
set -euo pipefail

STEP="${1:-}"
case "${STEP}" in timing|lcnn|aasist|gmm) ;; *) echo "Usage: $0 timing|lcnn|aasist|gmm"; exit 1 ;; esac
if [ "${CONDA_DEFAULT_ENV:-}" != "${CONDA_ENV:-nihar_sagar}" ]; then
    echo "ERROR: Activate the nihar_sagar Conda environment first (conda activate nihar_sagar)."
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
find_dir() {  # first existing candidate
    for c in "$@"; do if [ -e "$c" ]; then (cd "$(dirname "$c")" && echo "$(pwd)/$(basename "$c")"); return; fi; done
}
REMASC_DIR="${REMASC_DIR:-$(find_dir "${ROOT}/../ReMASC_16k" "${ROOT}/ReMASC_16k" "${HOME}/nihar_sagar/ReMASC_16k")}"
AUDIO_2017="${AUDIO_2017:-$(find_dir "${ROOT}/ASVspoof2017_V2_eval" "${ROOT}/../ASVspoof2017_V2_eval" "${HOME}/nihar_sagar/ASVspoof2017_V2_eval")}"
PA2019_DIR="${PA2019_DIR:-$(find_dir "${ROOT}/ASVspoof2019_PA/PA" "${ROOT}/../ASVspoof2019_PA/PA" "${HOME}/nihar_sagar/ASVspoof2019_PA/PA")}"
PA2021_DIR="${PA2021_DIR:-$(find_dir "${ROOT}/../ASVspoof2021_PA" "${ROOT}/ASVspoof2021_PA" "${HOME}/nihar_sagar/ASVspoof2021_PA")}"
PROTO_DIR="${PROTO_DIR:-$(find_dir "${ROOT}/protocol_V2" "${ROOT}/../protocol_V2" "${HOME}/nihar_sagar/protocol_V2")}"
DIR_2017="$(dirname "${AUDIO_2017}")"
for p in "${REMASC_DIR}" "${AUDIO_2017}" "${PA2019_DIR}" "${PROTO_DIR}" "${DIR_2017}/ASVspoof2017_V2_train"; do
    [ -n "$p" ] && [ -e "$p" ] || { echo "ERROR: data not found (${p:-empty path}); set the path variables"; exit 1; }
done
[ -f "${PA2021_DIR}/keys/PA/CM/trial_metadata.txt" ] || { echo "ERROR: ASVspoof 2021 PA keys not found under ${PA2021_DIR}"; exit 1; }
SEEDS="${SEEDS:-0 1 2}"
CORPORA="${CORPORA:-2017v2 remasc_n1507 remasc 2019pa}"
NUM_WORKERS="${NUM_WORKERS:-16}"
TRIM="${TRIM:-40}"
EPOCHS="${EPOCHS:-10}"
MIN_SAMPLES="${MIN_SAMPLES:-360000}"
MIN_TAG="$([ "${MIN_SAMPLES}" = "0" ] && echo "" || echo "_min$((MIN_SAMPLES / 1000))k")"
TRIM_TAG="$([ "${TRIM}" = "0" ] && echo "" || echo "_trim${TRIM}")"  # run names, as in the Python scripts
OUT_JSON=outputs/baselines.json
echo "ReMASC: ${REMASC_DIR} | 2017: ${DIR_2017} | 2019 PA: ${PA2019_DIR} | 2021 PA: ${PA2021_DIR}"
echo "Step: ${STEP} | corpora: ${CORPORA} | seeds: ${SEEDS} | trim: ${TRIM} dB | epochs: ${EPOCHS} | workers: ${NUM_WORKERS}"
echo "GPU: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
cd "${ROOT}"
mkdir -p outputs/logs outputs/checkpoints
export PYTHONPATH="${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 'ERROR: no CUDA GPU visible (CUDA_VISIBLE_DEVICES 0?)')"

DATA_ARGS=(--train_audio "${PA2019_DIR}/ASVspoof2019_PA_train/flac"
           --train_proto "${PA2019_DIR}/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.train.trn.txt"
           --dev_audio "${PA2019_DIR}/ASVspoof2019_PA_dev/flac"
           --dev_proto "${PA2019_DIR}/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.dev.trl.txt"
           --audio_2017 "${AUDIO_2017}" --protocol_2017 "${PROTO_DIR}/ASVspoof2017_V2_eval.trl.txt"
           --train_audio_2017 "${DIR_2017}/ASVspoof2017_V2_train" --train_proto_2017 "${PROTO_DIR}/ASVspoof2017_V2_train.trn.txt"
           --dev_audio_2017 "${DIR_2017}/ASVspoof2017_V2_dev" --dev_proto_2017 "${PROTO_DIR}/ASVspoof2017_V2_dev.trl.txt"
           --remasc_dir "${REMASC_DIR}" --trim_db "${TRIM}")

corpus_args() {  # corpus -> training arguments and run-name prefix/suffix, into CARGS, PREFIX, SUFFIX
    case "$1" in
        2019pa)       CARGS=(--train_on 2019pa);                                 PREFIX="";             SUFFIX="" ;;
        2017v2)       CARGS=(--train_on 2017v2);                                 PREFIX="train2017_";   SUFFIX="" ;;
        remasc)       CARGS=(--train_on remasc);                                 PREFIX="trainremasc_"; SUFFIX="" ;;
        remasc_n1507) CARGS=(--train_on remasc --remasc_per_class 1507);         PREFIX="trainremasc_"; SUFFIX="_n1507" ;;
        *) echo "unknown corpus $1"; exit 1 ;;
    esac
}
done_run() {  # is this run in outputs/baselines.json with its 2021 PA results?
    python - "$1" "${OUT_JSON}" <<'EOF'
import json, os, sys
run, path = sys.argv[1], sys.argv[2]
r = json.load(open(path)).get(run, {}) if os.path.exists(path) else {}
sys.exit(0 if "eer_2021pa_hidden_notrim" in r else 1)
EOF
}
seed_tag() { [ "$1" = "0" ] && echo "" || echo "_seed$1"; }

if [ "${STEP}" = "timing" ]; then
    for model in lcnn aasist; do
        for corpus in 2019pa remasc; do
            corpus_args "${corpus}"
            python "${SCRIPT_DIR}/train_baseline.py" --model "${model}" "${DATA_ARGS[@]}" "${CARGS[@]}" \
                --pa2021_dir "${PA2021_DIR}" --epochs "${EPOCHS}" --num_workers "${NUM_WORKERS}" --timing_batches 30 \
                2>&1 | grep -v "it/s" | tail -5
        done
    done
fi

if [ "${STEP}" = "lcnn" ] || [ "${STEP}" = "aasist" ]; then
    for corpus in ${CORPORA}; do
        corpus_args "${corpus}"
        for seed in ${SEEDS}; do
            run="${PREFIX}${STEP}${TRIM_TAG}${MIN_TAG}${SUFFIX}$(seed_tag "${seed}")"
            if done_run "${run}"; then echo "=== ${run}: done, skipping"; continue; fi
            echo "=== ${run} ($(date '+%F %T'))"
            python "${SCRIPT_DIR}/train_baseline.py" --model "${STEP}" "${DATA_ARGS[@]}" "${CARGS[@]}" \
                --pa2021_dir "${PA2021_DIR}" --epochs "${EPOCHS}" --min_samples "${MIN_SAMPLES}" --seed "${seed}" --tag "$(seed_tag "${seed}")" \
                --num_workers "${NUM_WORKERS}" --out_json "${OUT_JSON}" --scores_dir outputs/cm_scores_logit
        done
    done
fi

if [ "${STEP}" = "gmm" ]; then
    GMMS=()
    for corpus in ${CORPORA}; do
        corpus_args "${corpus}"
        missing=0
        for seed in ${SEEDS}; do
            f="outputs/checkpoints/${PREFIX}cqccgmm${TRIM_TAG}${SUFFIX}$(seed_tag "${seed}")_gmm.pt"
            GMMS+=("$f")
            [ -f "$f" ] || missing=1
        done
        if [ "${missing}" = "1" ]; then
            echo "=== fitting CQCC-GMM on ${corpus} ($(date '+%F %T'))"
            if [ "${corpus}" = "remasc_n1507" ]; then  # one training sample per seed, as for ECAPA
                for seed in ${SEEDS}; do
                    python "${SCRIPT_DIR}/train_gmm.py" "${DATA_ARGS[@]}" "${CARGS[@]}" --seeds "${seed}" \
                        --num_workers "${NUM_WORKERS}"
                done
            else
                python "${SCRIPT_DIR}/train_gmm.py" "${DATA_ARGS[@]}" "${CARGS[@]}" --seeds "$(echo ${SEEDS} | tr ' ' ',')" \
                    --num_workers "${NUM_WORKERS}"
            fi
        fi
    done
    echo "=== scoring ${#GMMS[@]} GMMs ($(date '+%F %T'))"
    python "${SCRIPT_DIR}/train_gmm.py" --score --gmms "${GMMS[@]}" --audio_2017 "${AUDIO_2017}" \
        --protocol_2017 "${PROTO_DIR}/ASVspoof2017_V2_eval.trl.txt" --remasc_dir "${REMASC_DIR}" \
        --pa2019_dir "${PA2019_DIR}" --pa2021_dir "${PA2021_DIR}" --num_workers "${NUM_WORKERS}" \
        --scores_dir outputs/cm_scores_logit --out_json "${OUT_JSON}"
fi
echo "Done: ${STEP} ($(date '+%F %T'))"
