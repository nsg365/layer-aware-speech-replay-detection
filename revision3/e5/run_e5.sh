#!/usr/bin/env bash
# ==============================================================================
# Round 3, E5 (server; AASIST ~85 min, LCNN ~50-60 min per run): RLS with other front-ends. As the RLS-only ECAPA
# rows (simulation only: 2019 PA genuine clips + one pseudo-replay each, all RLS parts, room/microphone channel on 50 %
# of all clips, 30 epochs, final epoch kept), with train_baseline.py's AASIST / LCNN and their default optimiser
# settings (as in Table 3). Budget: 30 epochs = 450 x 24 x 30 = 324,000 examples for AASIST (batch 24),
# 168 x 64 x 30 = 322,560 for the LCNN. Tests: 2017 V2 Eval, ReMASC Eval, both 2021 PA hidden subsets (decision 4),
# ReplayDF. The existing 2019 PA-trained AASIST / LCNN checkpoints (Table 3) are scored on ReplayDF first.
#   MODELS="lcnn" ./revision3/e5/run_e5.sh 2>&1 | tee -a revision3/e5/run_e5_lcnn.log
#   MODELS="aasist" SEEDS="0" ./revision3/e5/run_e5.sh 2>&1 | tee -a revision3/e5/run_e5_aasist.log
# ==============================================================================
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
OUT=revision3/e5
WITH_2021=1 data_args "${OUT}"
echo "E5 | commit $(git rev-parse --short HEAD) | models ${MODELS:-aasist lcnn} | seeds ${SEEDS} | $(date '+%F %T')"
for model in ${MODELS:-aasist lcnn}; do
    for st in "" _seed1 _seed2; do   # reference checkpoints (2019 PA, Table 3) on ReplayDF
        ref="outputs/checkpoints/${model}_trim40_min360k${st}_best.pt"
        if [ -f "${OUT}/scores/${model}_trim40_min360k${st}__replaydf_bonafide.txt" ]; then continue; fi
        [ -f "${ref}" ] || { echo "ERROR: missing ${ref}"; exit 1; }
        python codebase_wavelm/train_baseline.py --model "${model}" "${DATA[@]}" --train_on 2019pa \
            --score_only "${ref}" --extra_test "${REPLAYDF}" --out_json "${OUT}/reference_replaydf.json"
    done
    for seed in ${SEEDS}; do
        run="${model}_trim40_rlsonly$(seed_tag "${seed}")"
        if done_run "${run}" "${OUT}/results.json"; then echo "=== ${run}: done, skipping"; continue; fi
        echo "=== ${run} ($(date '+%F %T'))"; t0=$(date +%s)
        python codebase_wavelm/train_baseline.py --model "${model}" "${DATA[@]}" --train_on 2019pa --rls only \
            --select_last --epochs 30 --extra_test "${REPLAYDF}" --seed "${seed}" --tag "$(seed_tag "${seed}")"
        gpu_check
        log_run E5 "${run}" "${seed}" "${t0}"
    done
done
echo "Done: E5 ($(date '+%F %T'))"
