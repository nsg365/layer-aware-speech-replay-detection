#!/usr/bin/env bash
# ==============================================================================
# Round 3, E4 (server). a: 8 runs, a few minutes each: seeds 1 and 2 of the four single-device ReMASC detectors
# (Table 5), with the settings of seed 0 (run_remasc_ablation.sh -> run_ecapa.sh: SpeechBrain ECAPA, 1,300 clips per
# class class-matched within every environment-recorder cell, 10 epochs, final epoch kept, no 2019 PA test); the
# earlier seed-1/2 checkpoints are gone, so these are retrained; checkpoints kept, log-odds scores saved.
# b: CPU, the 2017 V2 Eval group responses (estimate_2017_groups.py).
#   ./revision3/e4/run_e4.sh 2>&1 | tee -a revision3/e4/run_e4.log
# ==============================================================================
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
OUT=revision3/e4
data_args "${OUT}"
echo "E4 | commit $(git rev-parse --short HEAD) | $(date '+%F %T')"
for pb in 1 2 3 4; do
    for seed in ${E4_SEEDS:-1 2}; do
        run="trainremasc_ecapa_sb_wavlm_L0-4_c512_trim40_pb${pb}_n1300_seed${seed}"
        if done_run "${run}" "${OUT}/results.json"; then echo "=== ${run}: done, skipping"; continue; fi
        echo "=== ${run} ($(date '+%F %T'))"; t0=$(date +%s)
        python codebase_wavelm/train_ecapa.py "${DATA[@]}" --train_on remasc --backend speechbrain \
            --remasc_per_class 1300 --remasc_playback "${pb}" --skip_2019_test --select_last --epochs 10 \
            --seed "${seed}" --tag "_seed${seed}"
        log_run E4 "${run}" "${seed}" "${t0}"
    done
done
gpu_check
python revision3/e4/estimate_2017_groups.py --audio_2017 "${AUDIO_2017}" --protocol "${PROTO_DIR}/ASVspoof2017_V2_eval.trl.txt"
echo "Done: E4 ($(date '+%F %T'))"
