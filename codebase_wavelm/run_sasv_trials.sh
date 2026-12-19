#!/usr/bin/env bash
# ==============================================================================
# Per-trial speaker-verification (ASV) scores for the per-attack analysis: the pretrained SpeechBrain
# ECAPA ASV of sasv_eval.py on ReMASC Core held-out speakers (threshold calibration), ReMASC Eval,
# 2017 V2 Eval and 2019 PA Dev, written to outputs/asv_trial_scores/<test>.txt (model, clip, kind,
# score). Speaker embeddings are cached in outputs/spk_emb/, so this takes minutes. Combined locally
# with the detector score files in outputs/cm_scores_logit/.
#
# Usage (repo root on the lab server, nihar_sagar env active):
#   ./codebase_wavelm/run_sasv_trials.sh 2>&1 | tee outputs/logs/sasv_trials.out
# ==============================================================================
set -euo pipefail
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
PROTO_DIR="${PROTO_DIR:-$(find_dir "${ROOT}/protocol_V2" "${ROOT}/../protocol_V2" "${HOME}/nihar_sagar/protocol_V2")}"
for p in "${REMASC_DIR}" "${AUDIO_2017}" "${PA2019_DIR}" "${PROTO_DIR}"; do
    [ -n "$p" ] && [ -e "$p" ] || { echo "ERROR: data not found (${p:-empty path}); set the path variables"; exit 1; }
done
cd "${ROOT}"
mkdir -p outputs/logs
export PYTHONPATH="${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
python "${SCRIPT_DIR}/sasv_eval.py" --calibrate --remasc_dir "${REMASC_DIR}" --audio_2017 "${AUDIO_2017}" \
    --protocol_2017 "${PROTO_DIR}/ASVspoof2017_V2_eval.trl.txt" --pa2019_dir "${PA2019_DIR}" \
    --trial_scores_dir outputs/asv_trial_scores --out_json outputs/sasv_asv_only.json
ls -l outputs/asv_trial_scores
