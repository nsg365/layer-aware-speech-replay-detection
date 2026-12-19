#!/usr/bin/env bash
# ==============================================================================
# Revision P5: matched-budget in-domain reference. Main model (our ECAPA, as in the RLS rows of Table 6),
# trained on 2017 V2 with the baselines' example budget (360,000 examples, batch 64 with drop_last):
#   ep120          2017 V2 train (47 batches/epoch x 120 = 360,960), best epoch on 2017 V2 Dev, scored
#                  every 4 epochs
#   trainplusdev   2017 V2 train + dev (73 batches/epoch x 77 = 359,744), final epoch (no 2017 data left
#                  for selection)
# Results: revision/p5/results.json, scores revision/p5/scores/. Same data paths as run_rls.sh.
#
# Usage (repo root on the lab server, nihar_sagar env active):
#   ./revision/p5/run_p5.sh 2>&1 | tee revision/p5/run_p5.log
# ==============================================================================
set -euo pipefail
if [ "${CONDA_DEFAULT_ENV:-}" != "${CONDA_ENV:-nihar_sagar}" ]; then
    echo "ERROR: Activate the nihar_sagar Conda environment first (conda activate nihar_sagar)."
    exit 1
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SCRIPT_DIR="${ROOT}/codebase_wavelm"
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
EPOCHS="${EPOCHS:-10}"
EPOCHS_SIM="${EPOCHS_SIM:-30}"
KS="${KS:-1 2 4 8 16 64 256}"
CHANNEL="${CHANNEL:-0.5}"
NUM_WORKERS="${NUM_WORKERS:-12}"
TRIM="${TRIM:-40}"
OUT_JSON=revision/p5/results.json
echo "ReMASC: ${REMASC_DIR} | 2017: ${DIR_2017} | 2019 PA: ${PA2019_DIR} | 2021 PA: ${PA2021_DIR}"
echo "P5 | seeds: ${SEEDS} | commit $(git -C "${ROOT}" rev-parse --short HEAD)"
echo "GPU: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
cd "${ROOT}"
mkdir -p outputs/logs outputs/checkpoints
export PYTHONPATH="${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 'ERROR: no CUDA GPU visible (CUDA_VISIBLE_DEVICES 0?)')"

COMMON=(--train_audio "${PA2019_DIR}/ASVspoof2019_PA_train/flac"
        --train_proto "${PA2019_DIR}/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.train.trn.txt"
        --dev_audio "${PA2019_DIR}/ASVspoof2019_PA_dev/flac"
        --dev_proto "${PA2019_DIR}/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.dev.trl.txt"
        --audio_2017 "${AUDIO_2017}" --protocol_2017 "${PROTO_DIR}/ASVspoof2017_V2_eval.trl.txt"
        --train_audio_2017 "${DIR_2017}/ASVspoof2017_V2_train" --train_proto_2017 "${PROTO_DIR}/ASVspoof2017_V2_train.trn.txt"
        --dev_audio_2017 "${DIR_2017}/ASVspoof2017_V2_dev" --dev_proto_2017 "${PROTO_DIR}/ASVspoof2017_V2_dev.trl.txt"
        --remasc_dir "${REMASC_DIR}" --pa2021_dir "${PA2021_DIR}" --trim_db "${TRIM}" --rls_channel "${CHANNEL}"
        --num_workers "${NUM_WORKERS}" --out_json "${OUT_JSON}" --scores_dir revision/p5/scores)
TRIM_TAG="$([ "${TRIM}" = "0" ] && echo "" || echo "_trim${TRIM}")"
CH_TAG="$(python -c "import sys; c = float(sys.argv[1]); print('' if c == 0.5 else f'_ch{c:g}')" "${CHANNEL}")"


mkdir -p revision/p5
for seed in ${SEEDS}; do
    st="$([ "${seed}" = "0" ] && echo "" || echo "_seed${seed}")"
    echo "=== train2017 ep120 seed ${seed} ($(date '+%F %T'))"
    python "${SCRIPT_DIR}/train_ecapa.py" "${COMMON[@]}" --train_on 2017v2 --epochs 120 --select_every 4 \
        --seed "${seed}" --tag "_ep120${st}"
    echo "=== train2017 train+dev ep77 seed ${seed} ($(date '+%F %T'))"
    python "${SCRIPT_DIR}/train_ecapa.py" "${COMMON[@]}" --train_on 2017v2 --train_2017_with_dev --select_last \
        --epochs 77 --seed "${seed}" --tag "_trainplusdev_ep77${st}"
done
echo "Done: P5 ($(date '+%F %T'))"
