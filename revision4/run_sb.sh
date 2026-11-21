#!/usr/bin/env bash
# ==============================================================================
# Round 4 (server): every experiment that used our own ECAPA implementation, rerun with SpeechBrain's ECAPA
# (--backend speechbrain), so the paper uses one implementation throughout. Settings are copied from the original
# scripts (codebase_wavelm/run_rls*.sh, revision/p1, p2, p4, p5, p7, p9, p11, p12, revision3/e2, e3); the only
# change is the backend (run names get "_sb"). Plus one new control: the spline filter matched over 80-7000 Hz
# (RLS_DEV_BAND=80:7000) instead of 300-7000 Hz. Every training run is scored on 2017 V2 Eval, ReMASC Eval and
# 2021 PA; blocks A-C are then scored on ReplayDF (studio and with room + mic).
# Blocks in priority order (rough GPU time): A Table 6 headline (21 runs, ~6 h), B rest of the simulation-only
# rows (21, ~6 h), C references and added rows (30, ~14 h), D Table 7 variations (36, ~11 h), E K sweep and
# layers (24, ~7 h). Finished runs are skipped, so the script can be stopped and restarted at any time.
#   tmux new -s sb
#   conda activate nihar_sagar
#   ./revision4/run_sb.sh 2>&1 | tee -a revision4/run_sb.log                 # all blocks
#   BLOCKS="A B" ./revision4/run_sb.sh 2>&1 | tee -a revision4/run_sb.log     # only some
# ==============================================================================
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../revision3/common.sh"
OUT=revision4
mkdir -p "${OUT}/scores"
WITH_2021=1 data_args "${OUT}"
BLOCKS="${BLOCKS:-A B C D E}"
SB=(--backend speechbrain)
SIM=(--train_on 2019pa --rls only --select_last --epochs 30)
echo "Round 4 SpeechBrain rerun | blocks ${BLOCKS} | commit $(git rev-parse --short HEAD) | seeds ${SEEDS} | $(date '+%F %T')"

# train <expected run name without seed tag> <extra tag> <args...>: every seed, skipping finished ones
train() {
    local name="$1" tag="$2"; shift 2
    for seed in ${SEEDS}; do
        local run="${name}$(seed_tag "${seed}")"
        if done_run "${run}" "${OUT}/results.json"; then echo "=== ${run}: done, skipping"; continue; fi
        echo "=== ${run} ($(date '+%F %T'))"; local t0; t0=$(date +%s)
        python codebase_wavelm/train_ecapa.py "${DATA[@]}" "${SB[@]}" "$@" --seed "${seed}" --tag "${tag}$(seed_tag "${seed}")"
        done_run "${run}" "${OUT}/results.json" || { echo "ERROR: expected run name ${run} not in results.json"; exit 1; }
        echo "| $(date '+%F') | R4-SB | \`${run}\` | $(git rev-parse --short HEAD) | ${seed} | $(( ($(date +%s) - t0) / 60 )) min | revision4/ |" >> "${OUT}/RUNLOG.md"
        gpu_check
    done
}
B="ecapa_sb_wavlm_L0-4_c512_trim40"
P="${B}_rlsonly"
has() { [[ " ${BLOCKS} " == *" $1 "* ]]; }

if has A; then  # Table 6 headline: full RLS, its parts, the two spline controls
    train "${P}" "" "${SIM[@]}"
    train "${P}_lin" "" "${SIM[@]}" --rls_parts linear
    train "${P}_hop" "" "${SIM[@]}" --rls_parts hop
    train "${P}_non" "" "${SIM[@]}" --rls_parts nonlinear
    train "${P}_linnon" "" "${SIM[@]}" --rls_parts linear,nonlinear
    train "${P}_spl" "" "${SIM[@]}" --rls_parts spline --rls_spline_targets revision3/e3/rls_linear_deviations.npy
    # new control: deviation measured and matched over 80-7000 Hz (targets written by deviation.py --suffix _80)
    [ -f revision3/e3/rls_linear_deviations_80.npy ] || RLS_DEV_BAND=80:7000 python revision3/e3/deviation.py \
        --bank "${EXT_DIR}/p11_headphones.npz" --suffix _80
    RLS_DEV_BAND=80:7000 train "${P}_spl_b80" "_b80" "${SIM[@]}" --rls_parts spline \
        --rls_spline_targets revision3/e3/rls_linear_deviations_80.npy
fi
if has B; then  # Table 6: remaining simulation-only rows
    train "${P}_bas" "" "${SIM[@]}" --rls_parts bass
    train "${P}_tre" "" "${SIM[@]}" --rls_parts treble
    train "${P}_pea" "" "${SIM[@]}" --rls_parts peaks
    train "${P}_bastre" "" "${SIM[@]}" --rls_parts bass,treble
    train "${P}_hig" "" "${SIM[@]}" --rls_parts highpass
    train "${P}_rawboost" "" "${SIM[@]}" --rls_model rawboost
    train "${P}_p4small" "_p4small" "${SIM[@]}" --rls_ranges "hp_fc=250:600,pk_gain=12,pk_q=2:6"
    train "${P}_p4large" "_p4large" "${SIM[@]}" --rls_ranges "hp_fc=40:120,pk_gain=4,pk_q=0.7:2"
fi
if has C; then  # Table 6: references in the same implementation, quality classes, added rows, ReMASC genuine
    train "train2017_${B}_ep120" "_ep120" --train_on 2017v2 --epochs 120 --select_every 4
    train "train2017_${B}_trainplusdev_ep77" "_trainplusdev_ep77" --train_on 2017v2 --train_2017_with_dev --select_last --epochs 77
    for q in C B A; do
        train "${B}_e2q${q}" "_e2q${q}" --train_on 2019pa --epochs 25 --train_subset "revision3/e2/keep_train_q${q}.txt"
    done
    train "${B}_rlsadd" "" --train_on 2019pa --rls add --epochs 10
    train "trainremasc_${B}_rlsadd" "" --train_on remasc --rls add --epochs 10
    train "${B}_rawboostaug" "" --train_on 2019pa --rawboost_aug 1 --epochs 10
    train "trainremasc_${B}_rlsonly" "" --train_on remasc --rls only --select_last --epochs 30
fi
if has D; then  # Table 7: halved / doubled ranges, worst case, wider, measured headphones
    for cfg in "bass_half|hp_fc=126.5:316.2" "bass_double|hp_fc=32.0:1250.0" "treble_half|lp_fc=4726.8:6600.6" \
               "treble_double|lp_fc=2864.5:7900" "peaks_half|pk_gain=6" "peaks_double|pk_gain=24" \
               "nonlin_half|nl_g=1.778:5.623,nl_a=0.15" "nonlin_double|nl_g=0.3162:31.62,nl_a=0.6"; do
        train "${P}_p1${cfg%%|*}" "_p1${cfg%%|*}" "${SIM[@]}" --rls_ranges "${cfg#*|}"
    done
    train "${P}_worst0.5" "" "${SIM[@]}" --rls_worst 0.5 --rls_worst_steps 2 --rls_worst_step 0.1 --rls_worst_warmup 3
    train "${P}_p9wide" "_p9wide" "${SIM[@]}" --rls_ranges "hp_fc=40:500,treble_rise=10"
    train "${P}_p9wide_far" "_p9wide_far" "${SIM[@]}" --rls_ranges "hp_fc=40:500,treble_rise=10,hop_rt60=0.3:1.0,hop_drr=-6:6"
    for pm in 1 0.5; do
        train "${P}_meas${pm}" "" "${SIM[@]}" --rls_bank "${EXT_DIR}/p11_headphones.npz" --rls_p_measured "${pm}"
    done
fi
if has E; then  # K sweep (fixed sets of loudspeakers) and layers 0-12
    for k in 1 2 4 8 16 64 256; do train "${P}_K${k}" "" "${SIM[@]}" --rls_devices "${k}"; done
    train "ecapa_sb_wavlm_L0-12_c512_trim40_rlsonly" "" "${SIM[@]}" --layers 0-12
fi

# ReplayDF (studio originals and with room + mic) for the simulation-only detectors of blocks A-C
CK=()
for r in "${P}" "${P}_lin" "${P}_hop" "${P}_non" "${P}_spl" "${P}_spl_b80"; do
    for seed in ${SEEDS}; do c="outputs/checkpoints/${r}$(seed_tag "${seed}")_best.pt"; [ -f "${c}" ] && CK+=("${c}"); done
done
if [ ${#CK[@]} -gt 0 ]; then
    echo "=== ReplayDF scoring: ${#CK[@]} checkpoints ($(date '+%F %T'))"
    python codebase_wavelm/eval_ecapa.py --checkpoints "${CK[@]}" --logits --no_remasc_eval --extra_test "${REPLAYDF}" \
        --extra_test "replaydf_acoustic:${EXT_DIR}/replaydf_e1/16k:revision3/e1/list.txt:wav" \
        --scores_dir "${OUT}/scores" --out_json "${OUT}/eval_replaydf.json"
fi
echo "Done: round 4 SpeechBrain rerun, blocks ${BLOCKS} ($(date '+%F %T'))"
