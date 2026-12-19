#!/usr/bin/env bash
# ==============================================================================
# Revision P8 (~9 GPU h alone): single-seed results to 3 seeds.
#   part a  (~3 h)  Table 3 rows and the layer sentence, 2019 PA, untrimmed, SpeechBrain ECAPA, 10 epochs,
#                   selected on 2019 PA Dev, seeds 1 and 2 (seed 0 exists): layers 0-12, layer 0 alone;
#                   bi-resolution LCNN + WSSL (minimize), seeds 1 and 2 (needs the old CQT/WavLM caches;
#                   reported as failed, not retried, if they are gone)
#   part b  (~6 h)  ReMASC device ablation (run_remasc_ablation.sh, unchanged recipe): seeds 1 and 2 for the 37
#                   single-seed subsets (9 playback, 14 recorder, 14 environment), and the recorder and
#                   environment pairs {1,2} that the planner dropped, seeds 0-2 (80 runs)
# New results go to revision/p8 only; nothing in outputs/*.json is touched.
#
#   ./revision/p8/run_p8.sh a 2>&1 | tee revision/p8/run_p8a.log
#   ./revision/p8/run_p8.sh b 2>&1 | tee revision/p8/run_p8b.log
# ==============================================================================
set -euo pipefail
[ "${CONDA_DEFAULT_ENV:-}" = "${CONDA_ENV:-nihar_sagar}" ] || { echo "ERROR: conda activate nihar_sagar first"; exit 1; }
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRIPT_DIR="${ROOT}/codebase_wavelm"
find_dir() { for c in "$@"; do if [ -e "$c" ]; then (cd "$(dirname "$c")" && echo "$(pwd)/$(basename "$c")"); return; fi; done; }
REMASC_DIR="${REMASC_DIR:-$(find_dir "${ROOT}/../ReMASC_16k" "${ROOT}/ReMASC_16k" "${HOME}/nihar_sagar/ReMASC_16k")}"
AUDIO_2017="${AUDIO_2017:-$(find_dir "${ROOT}/ASVspoof2017_V2_eval" "${ROOT}/../ASVspoof2017_V2_eval" "${HOME}/nihar_sagar/ASVspoof2017_V2_eval")}"
PA2019_DIR="${PA2019_DIR:-$(find_dir "${ROOT}/ASVspoof2019_PA/PA" "${ROOT}/../ASVspoof2019_PA/PA" "${HOME}/nihar_sagar/ASVspoof2019_PA/PA")}"
PA2021_DIR="${PA2021_DIR:-$(find_dir "${ROOT}/../ASVspoof2021_PA" "${ROOT}/ASVspoof2021_PA" "${HOME}/nihar_sagar/ASVspoof2021_PA")}"
PROTO_DIR="${PROTO_DIR:-$(find_dir "${ROOT}/protocol_V2" "${ROOT}/../protocol_V2" "${HOME}/nihar_sagar/protocol_V2")}"
DIR_2017="$(dirname "${AUDIO_2017}")"
for p in "${REMASC_DIR}" "${AUDIO_2017}" "${PA2019_DIR}" "${PROTO_DIR}" "${DIR_2017}/ASVspoof2017_V2_train"; do
    [ -n "$p" ] && [ -e "$p" ] || { echo "ERROR: data not found (${p:-empty path}); set the path variables"; exit 1; }
done
SEEDS="${SEEDS:-0 1 2}"
NUM_WORKERS="${NUM_WORKERS:-12}"
cd "${ROOT}"
echo "P8 | seeds: ${SEEDS} | commit $(git rev-parse --short HEAD)"
mkdir -p revision/p8 outputs/logs outputs/checkpoints
export PYTHONPATH="${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 'ERROR: no CUDA GPU visible')"
COMMON=(--train_audio "${PA2019_DIR}/ASVspoof2019_PA_train/flac"
        --train_proto "${PA2019_DIR}/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.train.trn.txt"
        --dev_audio "${PA2019_DIR}/ASVspoof2019_PA_dev/flac"
        --dev_proto "${PA2019_DIR}/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.dev.trl.txt"
        --audio_2017 "${AUDIO_2017}" --protocol_2017 "${PROTO_DIR}/ASVspoof2017_V2_eval.trl.txt"
        --train_audio_2017 "${DIR_2017}/ASVspoof2017_V2_train" --train_proto_2017 "${PROTO_DIR}/ASVspoof2017_V2_train.trn.txt"
        --dev_audio_2017 "${DIR_2017}/ASVspoof2017_V2_dev" --dev_proto_2017 "${PROTO_DIR}/ASVspoof2017_V2_dev.trl.txt"
        --remasc_dir "${REMASC_DIR}" --pa2021_dir "${PA2021_DIR}" --trim_db 40 --rls_channel 0.5
        --num_workers "${NUM_WORKERS}" --out_json revision/p8/results.json --scores_dir revision/p8/scores)
PART="${1:-}"
case "${PART}" in a|b) ;; *) echo "Usage: $0 a|b"; exit 1 ;; esac
if [ "${PART}" = "a" ]; then
    for layers in 0-12 0-0; do
        for seed in 1 2; do
            echo "=== P8a 2019 PA untrimmed layers ${layers} seed ${seed} ($(date '+%F %T'))"
            python "${SCRIPT_DIR}/train_ecapa.py" "${COMMON[@]}" --train_on 2019pa --backend speechbrain --layers "${layers}" \
                --trim_db 0 --epochs 10 --seed "${seed}" --tag "_seed${seed}"
        done
    done
    for seed in 1 2; do
        echo "=== P8a bi-resolution LCNN + WSSL minimize seed ${seed} ($(date '+%F %T'))"
        SEED="${seed}" BIRES_OUT_JSON="${ROOT}/revision/p8/biresolution_results.json" \
            "${SCRIPT_DIR}/run_biresolution.sh" minimize || echo "!!! bi-resolution seed ${seed} failed (see above)"
    done
else
    ABL="${ROOT}/revision/p8/ablation_results.json"
    run_abl() { ABL_OUT_JSON="${ABL}" "${SCRIPT_DIR}/run_remasc_ablation.sh" "$@" || echo "!!! ablation $* reported failures"; }
    echo "=== P8b playback, seeds 1 2 ($(date '+%F %T'))"
    PER_CLASS=1300 IDS=1,2,3,4 SEEDS="1 2" run_abl playback
    echo "=== P8b recorder, seeds 1 2 ($(date '+%F %T'))"
    PER_CLASS=850 SEEDS="1 2" run_abl recorder
    echo "=== P8b environment, seeds 1 2 ($(date '+%F %T'))"
    PER_CLASS=500 SEEDS="1 2" run_abl env
    echo "=== P8b recorder and environment pair {1,2}, seeds 0 1 2 ($(date '+%F %T'))"
    PER_CLASS=850 SEEDS="0 1 2" SUBSETS_OVERRIDE="1,2" run_abl recorder
    PER_CLASS=500 SEEDS="0 1 2" SUBSETS_OVERRIDE="1,2" run_abl env
fi
echo "Done: P8${PART} ($(date '+%F %T'))"
