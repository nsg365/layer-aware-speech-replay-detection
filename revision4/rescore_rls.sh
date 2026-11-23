#!/usr/bin/env bash
# ==============================================================================
# Round 4 (server, inference only, ~1 GPU h): the scores of the SpeechBrain RLS checkpoints (3 seeds) that
# run_sb.sh does not write, for the tables that used RLS checkpoints of round 3:
#   1. 2017 V2 Dev (CM thresholds of the cascade, Tables 8-9 / tandem, sweep figure) -> <run>__2017_dev.txt
#   2. RLS calibration set (revision/p3/score_calibration.py)                       -> <run>__rls_calibration.txt
#   3. 2021 PA full evaluation set, the fixed 10 % draw of C1b (revision2/c1b/list.txt) -> <run>__2021pa_eval10.txt
# All into revision4/scores. Can run next to run_sb.sh (needs ~7 GB of GPU memory).
#   ./revision4/rescore_rls.sh 2>&1 | tee revision4/rescore_rls.log
# ==============================================================================
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../revision3/common.sh"
OUT=revision4
mkdir -p "${OUT}/scores"
R=ecapa_sb_wavlm_L0-4_c512_trim40_rlsonly
CKPTS=()
for seed in ${SEEDS}; do
    c="outputs/checkpoints/${R}$(seed_tag "${seed}")_best.pt"
    [ -f "$c" ] || { echo "ERROR: missing checkpoint $c"; exit 1; }
    CKPTS+=("$c")
done
echo "Round 4 RLS rescoring | commit $(git rev-parse --short HEAD) | ${#CKPTS[@]} checkpoints | $(date '+%F %T')"
AUDIO_2021="$(python -c "import sys; sys.path.insert(0, 'codebase_wavelm'); from eval_ecapa import pa2021_audio_dir; print(pa2021_audio_dir('${PA2021_DIR}'))")"
python codebase_wavelm/eval_ecapa.py --checkpoints "${CKPTS[@]}" --logits --no_remasc_eval \
    --audio_2017_dev "${DIR_2017}/ASVspoof2017_V2_dev" --protocol_2017_dev "${PROTO_DIR}/ASVspoof2017_V2_dev.trl.txt" \
    --extra_test "2021pa_eval10:${AUDIO_2021}:revision2/c1b/list.txt:flac" \
    --scores_dir "${OUT}/scores" --out_json "${OUT}/eval_rescore_rls.json"
python revision/p3/score_calibration.py --pa2019_dir "${PA2019_DIR}" --checkpoints "${CKPTS[@]}" --out "${OUT}/scores"
ls "${OUT}/scores" | grep -c "2017_dev\|rls_calibration\|2021pa_eval10"
echo "Done: round 4 RLS rescoring ($(date '+%F %T'))"
