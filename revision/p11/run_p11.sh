#!/usr/bin/env bash
# ==============================================================================
# Revision P11 (~2 GPU h alone): RLS with measured headphone responses in the linear part.
#   1. fetch AutoEq's oratory1990 over-ear measurements (sparse clone, ~6 MB) into ${EXT_DIR}
#      (outside the repository: the measurements are used, not redistributed)
#   2. build the bank (revision/p11/build_bank.py; test-corpus headphone models excluded)
#   3. simulation-only training as RLS step B (2019 PA genuine + pseudo-replays, 30 epochs, final epoch),
#      3 seeds each:  meas1    every pseudo-replay through a measured headphone
#                     meas0.5  half measured headphones, half parametric loudspeakers
# Blind test sets: 2021 PA (both subsets). 2017 V2 Eval is not blind (headphones were chosen after its
# per-attack failures), ReMASC Eval only partly (its headphone model is excluded, but the device type was
# seen in the ReMASC Core response estimates of Step 1g).
#
#   ./revision/p11/run_p11.sh 2>&1 | tee revision/p11/run_p11.log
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
EXT_DIR="${EXT_DIR:-$(cd "${ROOT}/.." && pwd)/external}"
BANK="${EXT_DIR}/p11_headphones.npz"
SEEDS="${SEEDS:-0 1 2}"
NUM_WORKERS="${NUM_WORKERS:-12}"
cd "${ROOT}"
echo "P11 | seeds: ${SEEDS} | commit $(git rev-parse --short HEAD) | external data: ${EXT_DIR}"

mkdir -p "${EXT_DIR}" revision/p11 outputs/logs outputs/checkpoints
if [ ! -d "${EXT_DIR}/AutoEq/measurements/oratory1990/data/over-ear" ]; then
    git clone -q --depth 1 --filter=blob:none --sparse https://github.com/jaakkopasanen/AutoEq.git "${EXT_DIR}/AutoEq"
    git -C "${EXT_DIR}/AutoEq" sparse-checkout set "measurements/oratory1990/data/over-ear"
fi
[ -f "${BANK}" ] || python revision/p11/build_bank.py --autoeq_dir "${EXT_DIR}/AutoEq" --out "${BANK}"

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
        --num_workers "${NUM_WORKERS}" --out_json revision/p11/results.json --scores_dir revision/p11/scores)
for p in 1 0.5; do
    for seed in ${SEEDS}; do
        st="$([ "${seed}" = "0" ] && echo "" || echo "_seed${seed}")"
        echo "=== P11 p_measured ${p} seed ${seed} ($(date '+%F %T'))"
        python "${SCRIPT_DIR}/train_ecapa.py" "${COMMON[@]}" --train_on 2019pa --rls only --select_last \
            --epochs 30 --rls_bank "${BANK}" --rls_p_measured "${p}" --seed "${seed}" --tag "${st}"
    done
done
echo "Done: P11 ($(date '+%F %T'))"
