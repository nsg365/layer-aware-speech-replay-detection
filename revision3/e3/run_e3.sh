#!/usr/bin/env bash
# ==============================================================================
# Round 3, E3 (server; a: CPU seconds; b: 3 runs, est. ~15 min each).
#  a. deviation.py: spectral-deviation distributions of every simulation-only variant (1,000 draws, seed 20261119);
#     writes rls_linear_deviations.npy, the targets of the control.
#  b. Strength-matched control: as "Linear response only" in Table 6 (simulation only, 2019 PA genuine clips + one
#     pseudo-replay each, room/microphone channel on 50 % of all clips of both classes, RMS rescaled, 30 epochs,
#     322,560 examples, final epoch kept), with the loudspeaker's linear response replaced by a random smooth
#     filter (augment.rls.spline_logmag) whose deviation is drawn from (a). Tests: 2017 V2 Eval, ReMASC Eval,
#     ReplayDF (no 2021 PA: ablation).
#   env EXT_DIR=$HOME/nihar_sagar/external ./revision3/e3/run_e3.sh 2>&1 | tee -a revision3/e3/run_e3.log
# ==============================================================================
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
OUT=revision3/e3
data_args "${OUT}"
echo "E3 | commit $(git rev-parse --short HEAD) | seeds ${SEEDS} | $(date '+%F %T')"
BANK="${EXT_DIR}/p11_headphones.npz"
[ -f "${BANK}" ] || { echo "ERROR: ${BANK} not found (revision P11 bank)"; exit 1; }
python revision3/e3/deviation.py --bank "${BANK}"
for seed in ${SEEDS}; do
    run="ecapa_wavlm_L0-4_c512_trim40_rlsonly_spl$(seed_tag "${seed}")"
    if done_run "${run}" "${OUT}/results.json"; then echo "=== ${run}: done, skipping"; continue; fi
    echo "=== ${run} ($(date '+%F %T'))"; t0=$(date +%s)
    python codebase_wavelm/train_ecapa.py "${DATA[@]}" --train_on 2019pa --rls only --select_last --epochs 30 \
        --rls_parts spline --rls_spline_targets "${OUT}/rls_linear_deviations.npy" --seed "${seed}" --tag "$(seed_tag "${seed}")"
    gpu_check
    score_replaydf "${OUT}" "outputs/checkpoints/${run}_best.pt"
    log_run E3 "${run}" "${seed}" "${t0}"
done
echo "Done: E3 ($(date '+%F %T'))"
