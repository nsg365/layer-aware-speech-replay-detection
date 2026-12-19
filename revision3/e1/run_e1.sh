#!/usr/bin/env bash
# ==============================================================================
# Round 3, E1 (server; no training; est. ~5 min CPU + ~20 min GPU): ReplayDF with acoustic genuine clips.
# The genuine originals go through the RLS second hop only (make_acoustic_genuine.py); the replays are the C1a
# recordings, unchanged. Scored with the 12 checkpoints of C1a and the 3 second-hop-only control checkpoints, as
# they are. The replays are rescored too (same files): their scores must equal C1a's, which is checked in the
# analysis.
#   env EXT_DIR=$HOME/nihar_sagar/external ./revision3/e1/run_e1.sh 2>&1 | tee revision3/e1/run_e1.log
# ==============================================================================
set -euo pipefail
[ "${CONDA_DEFAULT_ENV:-}" = "${CONDA_ENV:-nihar_sagar}" ] || { echo "ERROR: conda activate nihar_sagar first"; exit 1; }
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EXT_DIR="${EXT_DIR:-$(cd "${ROOT}/.." && pwd)/external}"
cd "${ROOT}"
START=$(date +%s)
echo "E1 | commit $(git rev-parse --short HEAD) | $(date '+%F %T')"
export PYTHONPATH="${ROOT}/codebase_wavelm${PYTHONPATH:+:${PYTHONPATH}}"
python revision3/e1/make_acoustic_genuine.py --c1a_dir "${EXT_DIR}/replaydf_c1a" --out "${EXT_DIR}/replaydf_e1"
SB=ecapa_sb_wavlm_L0-4_c512_trim40
CKPTS=()
for base in "${SB}" "train2017_${SB}" "trainremasc_${SB}" ecapa_wavlm_L0-4_c512_trim40_rlsonly ecapa_wavlm_L0-4_c512_trim40_rlsonly_hop; do
    for st in "" _seed1 _seed2; do c="outputs/checkpoints/${base}${st}_best.pt"; [ -f "$c" ] || { echo "ERROR: missing $c"; exit 1; }; CKPTS+=("$c"); done
done
mkdir -p revision3/e1/scores
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv
python codebase_wavelm/eval_ecapa.py --checkpoints "${CKPTS[@]}" --logits --no_remasc_eval \
    --extra_test "replaydf_acoustic:${EXT_DIR}/replaydf_e1/16k:revision3/e1/list.txt:wav" \
    --scores_dir revision3/e1/scores --out_json revision3/e1/eval.json
ls revision3/e1/scores | wc -l
echo "Done: E1 ($(date '+%F %T'), wall $(( ($(date +%s) - START) / 60 )) min)"
