#!/usr/bin/env bash
# ==============================================================================
# Revision P9 (~2 GPU h alone, 6 runs): wider RLS, settings fixed before any run (revision/STEP2_PLAN.md).
# Simulation only as RLS step B (30 epochs, final epoch), 3 seeds each:
#   wide       bass cut-off 40-500 Hz (instead of 80-500) and a treble rise: first-order high shelf at 3 kHz,
#              gain Uniform(0, 10) dB, on every simulated loudspeaker
#   wide_far   as wide, plus a far-field room: RT60 0.3-1.0 s (instead of 0.15-0.7), direct-to-reverberant
#              ratio -6 to +6 dB (instead of 0-12), for the second hop AND the control channel on all clips,
#              so that reverberation does not reveal the class
# Blindness: the treble rise and the missing bass roll-off follow the ReMASC Core response estimates (Step 1g),
# so ReMASC Eval is not blind for P9; 2021 PA is.
#
#   ./revision/p9/run_p9.sh 2>&1 | tee revision/p9/run_p9.log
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
echo "P9 | seeds: ${SEEDS} | commit $(git rev-parse --short HEAD)"
mkdir -p revision/p9 outputs/logs outputs/checkpoints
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
        --num_workers "${NUM_WORKERS}" --out_json revision/p9/results.json --scores_dir revision/p9/scores)
CONFIGS=(
    "wide|hp_fc=40:500,treble_rise=10"
    "wide_far|hp_fc=40:500,treble_rise=10,hop_rt60=0.3:1.0,hop_drr=-6:6"
)
for cfg in "${CONFIGS[@]}"; do
    name="${cfg%%|*}"; ranges="${cfg#*|}"
    for seed in ${SEEDS}; do
        st="$([ "${seed}" = "0" ] && echo "" || echo "_seed${seed}")"
        echo "=== P9 ${name} (${ranges}) seed ${seed} ($(date '+%F %T'))"
        python "${SCRIPT_DIR}/train_ecapa.py" "${COMMON[@]}" --train_on 2019pa --rls only --select_last \
            --epochs 30 --rls_ranges "${ranges}" --seed "${seed}" --tag "_p9${name}${st}"
    done
done
echo "Done: P9 ($(date '+%F %T'))"
