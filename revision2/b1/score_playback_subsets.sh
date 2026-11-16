#!/usr/bin/env bash
# ==============================================================================
# Round 2, B1 (server, inference only, ~10 min): 2017 V2 Eval log-odds score files for the single-device ReMASC
# detectors of Table 4 (headphones pb1, iPod pb2, SRS-X11 pb3, SRS-X5 pb4; 1,300 clips per class; 3 seeds each),
# which were trained before score files were saved. Checkpoints are used as they are: no retraining, no tuning.
#   ./revision2/b1/score_playback_subsets.sh 2>&1 | tee revision2/b1/score.log
# ==============================================================================
set -euo pipefail
[ "${CONDA_DEFAULT_ENV:-}" = "nihar_sagar" ] || { echo "ERROR: conda activate nihar_sagar first"; exit 1; }
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
find_dir() { for c in "$@"; do if [ -e "$c" ]; then (cd "$(dirname "$c")" && echo "$(pwd)/$(basename "$c")"); return; fi; done; }
AUDIO_2017="${AUDIO_2017:-$(find_dir "${ROOT}/ASVspoof2017_V2_eval" "${ROOT}/../ASVspoof2017_V2_eval" "${HOME}/nihar_sagar/ASVspoof2017_V2_eval")}"
PROTO_DIR="${PROTO_DIR:-$(find_dir "${ROOT}/protocol_V2" "${ROOT}/../protocol_V2" "${HOME}/nihar_sagar/protocol_V2")}"
[ -n "${AUDIO_2017}" ] && [ -n "${PROTO_DIR}" ] || { echo "ERROR: 2017 V2 data not found"; exit 1; }
cd "${ROOT}"
CKPTS=()
for pb in 1 2 3 4; do for st in "" _seed1 _seed2; do
    c="outputs/checkpoints/trainremasc_ecapa_sb_wavlm_L0-4_c512_trim40_pb${pb}_n1300${st}_best.pt"
    [ -f "$c" ] || { echo "ERROR: missing checkpoint $c"; exit 1; }
    CKPTS+=("$c")
done; done
mkdir -p revision2/b1/scores
echo "B1 | commit $(git rev-parse --short HEAD) | ${#CKPTS[@]} checkpoints | $(date '+%F %T')"
export PYTHONPATH="${ROOT}/codebase_wavelm${PYTHONPATH:+:${PYTHONPATH}}"
python codebase_wavelm/eval_ecapa.py --checkpoints "${CKPTS[@]}" --logits --no_remasc_eval \
    --audio_2017 "${AUDIO_2017}" --protocol_2017 "${PROTO_DIR}/ASVspoof2017_V2_eval.trl.txt" \
    --scores_dir revision2/b1/scores --out_json revision2/b1/eval_2017.json
ls revision2/b1/scores | wc -l
echo "Done: B1 scoring ($(date '+%F %T'))"
