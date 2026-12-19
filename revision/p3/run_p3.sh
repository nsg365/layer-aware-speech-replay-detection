#!/usr/bin/env bash
# ==============================================================================
# Revision P3 (inference only, ~30 min on the GPU): scores needed to fix each CM threshold without test
# data, for the four detectors of Table 8 (3 seeds each):
#   1. 2017 V2 Dev (log-odds)                     -> revision/p3/scores/<run>__2017_dev.txt
#   2. RLS calibration set (2019 PA Dev genuine + -> revision/p3/scores/<run>__rls_calibration.txt
#      one RLS pseudo-replay each, seed 999)
# The cascade analysis itself runs locally on these files.
#
# Usage (repo root on the lab server, nihar_sagar env active):
#   ./revision/p3/run_p3.sh 2>&1 | tee revision/p3/run_p3.log
# ==============================================================================
set -euo pipefail
[ "${CONDA_DEFAULT_ENV:-}" = "${CONDA_ENV:-nihar_sagar}" ] || { echo "ERROR: conda activate nihar_sagar first"; exit 1; }
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
find_dir() { for c in "$@"; do if [ -e "$c" ]; then (cd "$(dirname "$c")" && echo "$(pwd)/$(basename "$c")"); return; fi; done; }
AUDIO_2017="${AUDIO_2017:-$(find_dir "${ROOT}/ASVspoof2017_V2_eval" "${ROOT}/../ASVspoof2017_V2_eval" "${HOME}/nihar_sagar/ASVspoof2017_V2_eval")}"
PA2019_DIR="${PA2019_DIR:-$(find_dir "${ROOT}/ASVspoof2019_PA/PA" "${ROOT}/../ASVspoof2019_PA/PA" "${HOME}/nihar_sagar/ASVspoof2019_PA/PA")}"
PROTO_DIR="${PROTO_DIR:-$(find_dir "${ROOT}/protocol_V2" "${ROOT}/../protocol_V2" "${HOME}/nihar_sagar/protocol_V2")}"
DEV_2017="$(dirname "${AUDIO_2017}")/ASVspoof2017_V2_dev"
for p in "${PA2019_DIR}" "${PROTO_DIR}" "${DEV_2017}"; do [ -n "$p" ] && [ -e "$p" ] || { echo "ERROR: not found: ${p:-empty}"; exit 1; }; done
cd "${ROOT}"
SB=ecapa_sb_wavlm_L0-4_c512_trim40
CKPTS=()
for base in "${SB}" "train2017_${SB}" "trainremasc_${SB}" ecapa_wavlm_L0-4_c512_trim40_rlsonly; do
    for st in "" _seed1 _seed2; do
        c="outputs/checkpoints/${base}${st}_best.pt"
        [ -f "$c" ] || { echo "ERROR: missing checkpoint $c"; exit 1; }
        CKPTS+=("$c")
    done
done
mkdir -p revision/p3/scores
echo "P3 | commit $(git rev-parse --short HEAD) | ${#CKPTS[@]} checkpoints"
export PYTHONPATH="${ROOT}/codebase_wavelm${PYTHONPATH:+:${PYTHONPATH}}"
python codebase_wavelm/eval_ecapa.py --checkpoints "${CKPTS[@]}" --logits --no_remasc_eval \
    --audio_2017_dev "${DEV_2017}" --protocol_2017_dev "${PROTO_DIR}/ASVspoof2017_V2_dev.trl.txt" \
    --scores_dir revision/p3/scores --out_json revision/p3/eval_2017dev.json
python revision/p3/score_calibration.py --pa2019_dir "${PA2019_DIR}" --checkpoints "${CKPTS[@]}" --out revision/p3/scores
ls revision/p3/scores | wc -l
echo "Done: P3 ($(date '+%F %T'))"
