#!/usr/bin/env bash
# ==============================================================================
# Revision P7 (~4.5 GPU h alone, 12 runs): does the choice of WavLM layers matter once training data transfer?
# Layers 0-12 and layer 0 alone, 3 seeds each, in the two settings the paper's main results use:
#   ReMASC Core  SpeechBrain ECAPA, 40 dB trim, 10 epochs, selection on the 8 held-out ReMASC speakers
#                (as trainremasc_ecapa_sb_wavlm_L0-4_c512_trim40, Table 4)
#   RLS only     our ECAPA, simulation only as RLS step B (30 epochs, final epoch; as ..._rlsonly, Table 6)
# References (layers 0-4, 3 seeds) already exist. Every run is also scored on 2021 PA, with score files.
#
#   ./revision/p7/run_p7.sh 2>&1 | tee revision/p7/run_p7.log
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
echo "P7 | seeds: ${SEEDS} | commit $(git rev-parse --short HEAD)"
mkdir -p revision/p7 outputs/logs outputs/checkpoints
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
        --num_workers "${NUM_WORKERS}" --out_json revision/p7/results.json --scores_dir revision/p7/scores)
for layers in 0-12 0-0; do
    for seed in ${SEEDS}; do
        st="$([ "${seed}" = "0" ] && echo "" || echo "_seed${seed}")"
        echo "=== P7 ReMASC Core layers ${layers} seed ${seed} ($(date '+%F %T'))"
        python "${SCRIPT_DIR}/train_ecapa.py" "${COMMON[@]}" --train_on remasc --backend speechbrain --layers "${layers}" \
            --epochs 10 --seed "${seed}" --tag "${st}"
        echo "=== P7 RLS only layers ${layers} seed ${seed} ($(date '+%F %T'))"
        python "${SCRIPT_DIR}/train_ecapa.py" "${COMMON[@]}" --train_on 2019pa --rls only --select_last --layers "${layers}" \
            --epochs 30 --seed "${seed}" --tag "${st}"
    done
done
echo "Done: P7 ($(date '+%F %T'))"
