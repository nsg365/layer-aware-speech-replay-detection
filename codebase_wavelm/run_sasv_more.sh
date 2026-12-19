#!/usr/bin/env bash
# ==============================================================================
# Inputs for the per-attack analysis on ReMASC Eval (by environment, playback device, recorder) and on the
# two ASVspoof 2021 PA hidden subsets (by attack condition):
#   1. per-trial ASV scores on the 2021 PA hidden subsets (speakers enrolled with 10 genuine clips, as for
#      2017 V2) -> outputs/asv_trial_scores/2021pa_hidden_{trim,notrim}.txt
#   2. slim metadata files (clip id and condition codes only, no audio) -> outputs/meta/
# Combined locally with the detector score files already in outputs/cm_scores_logit/. Takes minutes.
#
# Usage (repo root on the lab server, nihar_sagar env active; can run next to other jobs):
#   ./codebase_wavelm/run_sasv_more.sh 2>&1 | tee outputs/logs/sasv_more.out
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
PA2021_DIR="${PA2021_DIR:-$(find_dir "${ROOT}/../ASVspoof2021_PA" "${ROOT}/ASVspoof2021_PA" "${HOME}/nihar_sagar/ASVspoof2021_PA")}"
META_2021="${PA2021_DIR}/keys/PA/CM/trial_metadata.txt"
[ -f "${REMASC_DIR}/eval/meta.csv" ] || { echo "ERROR: ReMASC eval meta.csv not found under ${REMASC_DIR}"; exit 1; }
[ -f "${META_2021}" ] || { echo "ERROR: 2021 PA CM keys not found: ${META_2021}"; exit 1; }
cd "${ROOT}"
mkdir -p outputs/logs outputs/meta
# ReMASC eval: id type speaker environment playback recorder (meta.csv columns 0, 1, 2, 3, 6, 7)
awk -F, 'NF >= 9 && $1 != "" {gsub(/ /, ""); print $1, $2, $3, $4, $7, $8}' "${REMASC_DIR}/eval/meta.csv" \
    > outputs/meta/remasc_eval_meta.txt
# 2021 PA hidden subsets: all CM metadata columns of those rows
awk '$12 == "hidden"' "${META_2021}" > outputs/meta/pa2021_hidden_meta.txt
wc -l outputs/meta/*.txt
export PYTHONPATH="${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
python "${SCRIPT_DIR}/sasv_eval.py" --pa2021_dir "${PA2021_DIR}" \
    --trial_scores_dir outputs/asv_trial_scores --out_json outputs/sasv_asv_only_2021.json
ls -l outputs/asv_trial_scores
