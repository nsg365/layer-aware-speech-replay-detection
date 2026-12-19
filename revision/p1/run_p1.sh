#!/usr/bin/env bash
# ==============================================================================
# Revision P1 (~8 GPU h alone, 24 runs): sensitivity of RLS to its parameter ranges. Simulation only as
# RLS step B (2019 PA genuine + pseudo-replays, full RLS, 30 epochs, final epoch), 3 seeds each.
# Rule fixed before any run (revision/STEP2_PLAN.md): one range at a time, its width halved or doubled
# around its centre on the log scale; no selection, the main configuration stays as it is.
#   bass cut-off   80-500 Hz      -> 126.5-316.2 / 32.0-1250
#   treble cut-off 4000-7800 Hz   -> 4726.8-6600.6 / 2864.5-7900 (doubled upper end 10892 clipped below Nyquist)
#   resonance gain +-12 dB        -> +-6 / +-24
#   non-linearity  g 1-10, |a|<0.3 -> g 1.778-5.623, |a|<0.15 / g 0.3162-31.62, |a|<0.6
#
#   ./revision/p1/run_p1.sh 2>&1 | tee revision/p1/run_p1.log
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
echo "P1 | seeds: ${SEEDS} | commit $(git rev-parse --short HEAD)"
mkdir -p revision/p1 outputs/logs outputs/checkpoints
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
        --num_workers "${NUM_WORKERS}" --out_json revision/p1/results.json --scores_dir revision/p1/scores)
CONFIGS=(
    "bass_half|hp_fc=126.5:316.2"
    "bass_double|hp_fc=32.0:1250.0"
    "treble_half|lp_fc=4726.8:6600.6"
    "treble_double|lp_fc=2864.5:7900"
    "peaks_half|pk_gain=6"
    "peaks_double|pk_gain=24"
    "nonlin_half|nl_g=1.778:5.623,nl_a=0.15"
    "nonlin_double|nl_g=0.3162:31.62,nl_a=0.6"
)
for cfg in "${CONFIGS[@]}"; do
    name="${cfg%%|*}"; ranges="${cfg#*|}"
    for seed in ${SEEDS}; do
        st="$([ "${seed}" = "0" ] && echo "" || echo "_seed${seed}")"
        echo "=== P1 ${name} (${ranges}) seed ${seed} ($(date '+%F %T'))"
        python "${SCRIPT_DIR}/train_ecapa.py" "${COMMON[@]}" --train_on 2019pa --rls only --select_last \
            --epochs 30 --rls_ranges "${ranges}" --seed "${seed}" --tag "_p1${name}${st}"
    done
done
echo "Done: P1 ($(date '+%F %T'))"
