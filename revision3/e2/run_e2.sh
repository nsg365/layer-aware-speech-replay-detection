#!/usr/bin/env bash
# ==============================================================================
# Round 3, E2 (server, 9 runs, est. ~37 min each): 2019 PA training restricted to one replay-device quality class.
# README.PA.txt: ATTACK_ID = (attacker-to-talker distance, replay device quality Q), Q in A perfect, B high, C low.
# keep_train_q{A,B,C}.txt: all 5,400 genuine + the 16,200 replays of that class (all 3 distances).
# As the Table 6 reference "2019 PA" (run_rls_g.sh: our ECAPA, --train_on 2019pa, unweighted cross-entropy,
# epoch selected on the full 2019 PA Dev), with the same budget of 540,000 examples = 25 epochs of 21,600 clips.
# Tests: 2017 V2 Eval, ReMASC Eval (by train_ecapa.py), ReplayDF (eval_ecapa.py). No 2021 PA (ablation).
#   ./revision3/e2/run_e2.sh 2>&1 | tee -a revision3/e2/run_e2.log
# ==============================================================================
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
OUT=revision3/e2
data_args "${OUT}"
echo "E2 | commit $(git rev-parse --short HEAD) | seeds ${SEEDS} | $(date '+%F %T')"
for q in ${CLASSES:-C B A}; do
    for seed in ${SEEDS}; do
        run="ecapa_wavlm_L0-4_c512_trim40_e2q${q}$(seed_tag "${seed}")"
        if done_run "${run}" "${OUT}/results.json"; then echo "=== ${run}: done, skipping"; continue; fi
        echo "=== ${run} ($(date '+%F %T'))"; t0=$(date +%s)
        python codebase_wavelm/train_ecapa.py "${DATA[@]}" --train_on 2019pa --epochs 25 \
            --train_subset "${OUT}/keep_train_q${q}.txt" --seed "${seed}" --tag "_e2q${q}$(seed_tag "${seed}")"
        gpu_check
        score_replaydf "${OUT}" "outputs/checkpoints/${run}_best.pt"
        log_run E2 "${run}" "${seed}" "${t0}"
    done
done
echo "Done: E2 ($(date '+%F %T'))"
