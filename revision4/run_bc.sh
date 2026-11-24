#!/usr/bin/env bash
# ==============================================================================
# Round 5 (server, 3 runs, ~40 min each): 2019 PA training without the perfect-quality (A) replays, i.e. all 5,400
# genuine clips + the high- (B) and low-quality (C) replays (37,800 clips; revision4/keep_train_qBC.txt, the union
# of revision3/e2/keep_train_qB.txt and keep_train_qC.txt). Same setup as the quality-class rows of Table 6
# (run_sb.sh block C: SpeechBrain ECAPA, epoch selected on the full 2019 PA Dev) and the same budget of about
# 540,000 examples (14 epochs x 37,800 = 529,200). Scored on 2017 V2 Eval, ReMASC Eval and 2021 PA.
#   tmux new -s bc
#   conda activate nihar_sagar
#   ./revision4/run_bc.sh 2>&1 | tee -a revision4/run_bc.log
#   ./scripts/push_results.sh
# ==============================================================================
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../revision3/common.sh"
OUT=revision4
mkdir -p "${OUT}/scores"
WITH_2021=1 data_args "${OUT}"
R="ecapa_sb_wavlm_L0-4_c512_trim40_e2qBC"
echo "Round 5 B+C | commit $(git rev-parse --short HEAD) | seeds ${SEEDS} | $(date '+%F %T')"
for seed in ${SEEDS}; do
    run="${R}$(seed_tag "${seed}")"
    if done_run "${run}" "${OUT}/results.json"; then echo "=== ${run}: done, skipping"; continue; fi
    echo "=== ${run} ($(date '+%F %T'))"; t0=$(date +%s)
    python codebase_wavelm/train_ecapa.py "${DATA[@]}" --backend speechbrain --train_on 2019pa --epochs 14 \
        --train_subset "${OUT}/keep_train_qBC.txt" --seed "${seed}" --tag "_e2qBC$(seed_tag "${seed}")"
    done_run "${run}" "${OUT}/results.json" || { echo "ERROR: expected run name ${run} not in results.json"; exit 1; }
    echo "| $(date '+%F') | R5-BC | \`${run}\` | $(git rev-parse --short HEAD) | ${seed} | $(( ($(date +%s) - t0) / 60 )) min | revision4/ |" >> "${OUT}/RUNLOG.md"
    gpu_check
done
echo "Done: round 5 B+C ($(date '+%F %T'))"
