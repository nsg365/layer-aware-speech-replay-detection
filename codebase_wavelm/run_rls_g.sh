#!/usr/bin/env bash
# ==============================================================================
# RLS step G: the controls a reviewer will ask for, in this order.
#   1. Same-implementation baselines. The RLS runs use our ECAPA (backend "ours"); the reference rows in the
#      paper used SpeechBrain's. Train ours without RLS on 2019 PA and on ReMASC Core (the RLS reference rows).
#   2. RawBoost (Tak et al. 2022, algorithm 1) in place of the simulated loudspeaker: genuine 2019 PA clips +
#      RawBoost pseudo-replays, everything else as RLS step B (same channel control, final epoch kept).
#   3. RawBoost as plain augmentation of 2019 PA training (its usual use), selected on 2019 PA Dev.
# Same tests, outputs and environment variables as run_rls.sh; own results file.
#
# Usage (repo root on the lab server, nihar_sagar env active):
#   ./codebase_wavelm/run_rls_g.sh 2>&1 | tee outputs/logs/rls_G.out
# ==============================================================================
set -euo pipefail

STEP=G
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
EPOCHS="${EPOCHS:-10}"
EPOCHS_SIM="${EPOCHS_SIM:-30}"
KS="${KS:-1 2 4 8 16 64 256}"
CHANNEL="${CHANNEL:-0.5}"
NUM_WORKERS="${NUM_WORKERS:-12}"
TRIM="${TRIM:-40}"
OUT_JSON=outputs/rls_results_g.json  # own file: runs next to run_rls.sh, which writes rls_results.json
echo "ReMASC: ${REMASC_DIR} | 2017: ${DIR_2017} | 2019 PA: ${PA2019_DIR} | 2021 PA: ${PA2021_DIR}"
echo "Step: ${STEP} | seeds: ${SEEDS} | epochs: ${EPOCHS} (simulation only: ${EPOCHS_SIM}) | channel: ${CHANNEL} | trim: ${TRIM} dB"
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
        --num_workers "${NUM_WORKERS}" --out_json "${OUT_JSON}" --scores_dir outputs/cm_scores_logit)
TRIM_TAG="$([ "${TRIM}" = "0" ] && echo "" || echo "_trim${TRIM}")"
CH_TAG="$(python -c "import sys; c = float(sys.argv[1]); print('' if c == 0.5 else f'_ch{c:g}')" "${CHANNEL}")"

done_run() {  # is this run in outputs/rls_results.json with its 2021 PA results?
    python - "$1" "${OUT_JSON}" <<'EOF'
import json, os, sys
run, path = sys.argv[1], sys.argv[2]
r = json.load(open(path)).get(run, {}) if os.path.exists(path) else {}
sys.exit(0 if "eer_2021pa_hidden_notrim" in r else 1)
EOF
}
seed_tag() { [ "$1" = "0" ] && echo "" || echo "_seed$1"; }

# run <run-name prefix> <run-name RLS tag> <args...>: every seed, skipping finished ones
run() {
    local prefix="$1" tag="$2"; shift 2
    for seed in ${SEEDS}; do
        local name="${prefix}ecapa_wavlm_L0-4_c512${TRIM_TAG}${tag}${CH_TAG}$(seed_tag "${seed}")"
        if done_run "${name}"; then echo "=== ${name}: done, skipping"; continue; fi
        echo "=== ${name} ($(date '+%F %T'))"
        python "${SCRIPT_DIR}/train_ecapa.py" "${COMMON[@]}" "$@" --seed "${seed}" --tag "$(seed_tag "${seed}")"
    done
}
SIM=(--train_on 2019pa --rls only --select_last --epochs "${EPOCHS_SIM}")

run "" "" --train_on 2019pa --epochs "${EPOCHS}"
run "trainremasc_" "" --train_on remasc --epochs "${EPOCHS}"
run "" "_rlsonly_rawboost" "${SIM[@]}" --rls_model rawboost
run "" "_rawboostaug" --train_on 2019pa --rawboost_aug 1 --epochs "${EPOCHS}"
echo "Done: ${STEP} ($(date '+%F %T'))"
