#!/usr/bin/env bash
# ==============================================================================
# Revision P6: does the 2019 PA silence shortcut matter once silence durations are equalised between the
# classes without removing audio? Main model with SpeechBrain's ECAPA (as Table 3), untrimmed, 10 epochs:
#   silmatch   2019 PA train/dev restricted to a silence-matched subset (revision/p6/silence_subsets.py)
#   silrandom  control: a random subset with the same clips per class and environment
# 3 seeds each; then every checkpoint is also scored on the full (unrestricted) 2019 PA Dev.
# Compare with the existing untrimmed (Table 3, 3 seeds) and trimmed (5 seeds) baselines.
#
# Usage (repo root on the lab server, nihar_sagar env active):
#   ./revision/p6/run_p6.sh 2>&1 | tee revision/p6/run_p6.log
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
TRIM=0  # P6 trains and tests untrimmed, like the untrimmed baseline of Table 3
OUT_JSON=revision/p6/results.json
echo "ReMASC: ${REMASC_DIR} | 2017: ${DIR_2017} | 2019 PA: ${PA2019_DIR} | 2021 PA: ${PA2021_DIR}"
echo "P6 | seeds: ${SEEDS} | commit $(git -C "${ROOT}" rev-parse --short HEAD)"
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
        --num_workers "${NUM_WORKERS}" --out_json "${OUT_JSON}" --scores_dir revision/p6/scores)
TRIM_TAG="$([ "${TRIM}" = "0" ] && echo "" || echo "_trim${TRIM}")"
CH_TAG="$(python -c "import sys; c = float(sys.argv[1]); print('' if c == 0.5 else f'_ch{c:g}')" "${CHANNEL}")"


mkdir -p revision/p6
[ -f revision/p6/keep_train_matched.txt ] || python revision/p6/silence_subsets.py --pa2019_dir "${PA2019_DIR}" \
    --out revision/p6 --workers "${NUM_WORKERS}"
CKPTS=()
for kind in matched random; do
    for seed in ${SEEDS}; do
        st="$([ "${seed}" = "0" ] && echo "" || echo "_seed${seed}")"
        echo "=== P6 ${kind} seed ${seed} ($(date '+%F %T'))"
        python "${SCRIPT_DIR}/train_ecapa.py" "${COMMON[@]}" --train_on 2019pa --backend speechbrain \
            --epochs "${EPOCHS}" --train_subset "revision/p6/keep_train_${kind}.txt" \
            --sel_subset "revision/p6/keep_dev_${kind}.txt" --seed "${seed}" --tag "_sil${kind}${st}"
        CKPTS+=("outputs/checkpoints/ecapa_sb_wavlm_L0-4_c512_sil${kind}${st}_best.pt")
    done
done
python "${SCRIPT_DIR}/eval_ecapa.py" --checkpoints "${CKPTS[@]}" --logits --pa2019_dir "${PA2019_DIR}" \
    --scores_dir revision/p6/scores --out_json revision/p6/eval_2019dev_full.json
echo "Done: P6 ($(date '+%F %T'))"
