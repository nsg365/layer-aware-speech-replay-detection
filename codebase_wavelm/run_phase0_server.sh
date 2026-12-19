#!/usr/bin/env bash
# ==============================================================================
# Phase 0 jobs that need the lab server (ReMASC audio/metadata, checkpoints, GPU):
#   scores     per-clip scores for every main-table checkpoint (all seeds) on 2017 V2 Eval,
#              ReMASC Eval and 2019 PA Dev, for bootstrap intervals (inference only)
#   remasc     ReMASC Eval composition and EER with/without the TTS speaker (0.2), SASV trial
#              lists (0.3); CPU only, needs only meta.csv and outputs/cm_scores
#   playback   the playback-device pair never trained (ATH-AD700X + iPod Touch, no Sony speaker)
#              with 3 seeds, and seeds 1-2 for the k=1 and k=4 cells (0.4); about 13 runs
#   logits     the scores step plus both 2021 PA hidden subsets for every main-table checkpoint, scored
#              with log-odds instead of probabilities (outputs/cm_scores_logit/): the 2017-trained models
#              give many clips a probability of exactly 1.0, so their EER is not defined on probabilities
#   pa2021     ASVspoof 2021 PA (0.7, inference only): the seed-0 model of each training corpus on the
#              two hidden subsets (real-replayed trimmed, simulated untrimmed; 67k trials each).
#              PA2021_ALL=1 adds the other seeds; PA2021_EVAL=1 runs the seed-0 models on the full eval
#              subset (721k trials, roughly 10x the time of the hidden subsets)
#
# Usage (from the repo root on the lab server, nihar_sagar env active):
#   ./codebase_wavelm/run_phase0_server.sh scores   2>&1 | tee outputs/logs/phase0_scores.out
#   ./codebase_wavelm/run_phase0_server.sh remasc   2>&1 | tee outputs/logs/phase0_remasc.out
#   ./codebase_wavelm/run_phase0_server.sh playback 2>&1 | tee outputs/logs/phase0_playback.out
#   ./codebase_wavelm/run_phase0_server.sh pa2021   2>&1 | tee outputs/logs/phase0_pa2021.out
#   ./codebase_wavelm/run_phase0_server.sh logits   2>&1 | tee outputs/logs/phase0_logits.out
# Then copy back: outputs/cm_scores/, outputs/phase0/, protocols/sasv/, outputs/ecapa_remasc_ablation.json,
# outputs/ecapa_crosseval.json, outputs/ecapa_2021pa.json.
# Paths: REMASC_DIR, AUDIO_2017, AUDIO_2017_DEV, PA2019_DIR, PA2021_DIR (defaults: next to the repo or in ~/nihar_sagar).
# ==============================================================================
set -euo pipefail

STEP="${1:-}"
case "${STEP}" in scores|remasc|playback|pa2021|logits) ;; *) echo "Usage: $0 scores|remasc|playback|pa2021|logits"; exit 1 ;; esac
if [ "${CONDA_DEFAULT_ENV:-}" != "${CONDA_ENV:-nihar_sagar}" ]; then
    echo "ERROR: Activate the nihar_sagar Conda environment first (conda activate nihar_sagar)."
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
find_dir() {  # first existing candidate
    for c in "$@"; do if [ -e "$c" ]; then (cd "$(dirname "$c")" && echo "$(pwd)/$(basename "$c")"); return; fi; done
}
REMASC_DIR="${REMASC_DIR:-$(find_dir "${ROOT}/../ReMASC_16k" "${ROOT}/ReMASC_16k" "${HOME}/nihar_sagar/ReMASC_16k")}"
AUDIO_2017="${AUDIO_2017:-$(find_dir "${ROOT}/ASVspoof2017_V2_eval" "${ROOT}/../ASVspoof2017_V2_eval" "${HOME}/nihar_sagar/ASVspoof2017_V2_eval")}"
AUDIO_2017_DEV="${AUDIO_2017_DEV:-$(find_dir "${ROOT}/ASVspoof2017_V2_dev" "${ROOT}/../ASVspoof2017_V2_dev" "${HOME}/nihar_sagar/ASVspoof2017_V2_dev")}"
PA2019_DIR="${PA2019_DIR:-$(find_dir "${ROOT}/ASVspoof2019_PA/PA" "${ROOT}/../ASVspoof2019_PA/PA" "${HOME}/nihar_sagar/ASVspoof2019_PA/PA")}"
PA2021_DIR="${PA2021_DIR:-$(find_dir "${ROOT}/../ASVspoof2021_PA" "${ROOT}/ASVspoof2021_PA" "${HOME}/nihar_sagar/ASVspoof2021_PA")}"
PROTO_DIR="${PROTO_DIR:-$(find_dir "${ROOT}/protocol_V2" "${ROOT}/../protocol_V2" "${HOME}/nihar_sagar/protocol_V2")}"
PROTO_2017="${PROTO_DIR}/ASVspoof2017_V2_eval.trl.txt"
PROTO_2017_DEV="${PROTO_DIR}/ASVspoof2017_V2_dev.trl.txt"
NUM_WORKERS="${NUM_WORKERS:-8}"
echo "ReMASC: ${REMASC_DIR:-not found} | 2017 eval: ${AUDIO_2017:-not found} | 2019 PA: ${PA2019_DIR:-not found}"
cd "${ROOT}"
export PYTHONPATH="${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

B=ecapa_sb_wavlm_L0-4_c512_trim40
main_checkpoints() {  # every main-table run with a checkpoint on disk, into CKPTS
    CKPTS=()
    for run in "${B}" "${B}_seed1" "${B}_seed2" "${B}_seed3" "${B}_seed4" \
               "train2017_${B}" "train2017_${B}_seed1" "train2017_${B}_seed2" \
               "trainremasc_${B}" "trainremasc_${B}_seed1" "trainremasc_${B}_seed2" \
               "trainremasc_${B}_n1507" "trainremasc_${B}_n1507_seed1" "trainremasc_${B}_n1507_seed2"; do
        f="outputs/checkpoints/${run}_best.pt"
        if [ -f "$f" ]; then CKPTS+=("$f"); else echo "missing checkpoint: $f"; fi
    done
}

if [ "${STEP}" = "scores" ]; then
    main_checkpoints
    python "${SCRIPT_DIR}/eval_ecapa.py" --checkpoints "${CKPTS[@]}" --remasc_dir "${REMASC_DIR}" --remasc_core_dev \
        --audio_2017 "${AUDIO_2017}" --protocol_2017 "${PROTO_2017}" \
        --audio_2017_dev "${AUDIO_2017_DEV}" --protocol_2017_dev "${PROTO_2017_DEV}" \
        --pa2019_dir "${PA2019_DIR}" --num_workers "${NUM_WORKERS}" --scores_dir outputs/cm_scores \
        --out_json outputs/ecapa_crosseval.json
fi

if [ "${STEP}" = "remasc" ]; then
    python "${SCRIPT_DIR}/phase0_remasc_composition.py" --remasc_dir "${REMASC_DIR}" --scores_dir outputs/cm_scores \
        --out outputs/phase0
    python "${SCRIPT_DIR}/export_sasv_trials.py" --out protocols/sasv --audio_2017 "${AUDIO_2017}" \
        --protocol_2017 "${PROTO_2017}" --remasc_dir "${REMASC_DIR}"
fi

if [ "${STEP}" = "playback" ]; then
    # Finished runs are skipped by run_remasc_ablation.sh, so seed 0 of the old cells is not retrained.
    PER_CLASS=1300 SEEDS="0 1 2" SUBSETS_OVERRIDE="1,2" "${SCRIPT_DIR}/run_remasc_ablation.sh" playback
    PER_CLASS=1300 SEEDS="1 2" SUBSETS_OVERRIDE="1 2 3 4 1,2,3,4" "${SCRIPT_DIR}/run_remasc_ablation.sh" playback
fi

if [ "${STEP}" = "pa2021" ]; then
    [ -n "${PA2021_DIR}" ] && [ -f "${PA2021_DIR}/keys/PA/CM/trial_metadata.txt" ] || {
        echo "ERROR: ASVspoof 2021 PA not found (set PA2021_DIR to the download_asvspoof2021_pa.sh DEST)"; exit 1; }
    # Own JSON, so it can run next to the scores step without both rewriting ecapa_crosseval.json
    SEED0=("outputs/checkpoints/${B}_best.pt" "outputs/checkpoints/train2017_${B}_best.pt"
           "outputs/checkpoints/trainremasc_${B}_best.pt")
    if [ "${PA2021_ALL:-0}" = "1" ]; then
        main_checkpoints
        REST=()
        for c in "${CKPTS[@]}"; do [[ " ${SEED0[*]} " == *" ${c} "* ]] || REST+=("${c}"); done
        SEED0=("${REST[@]}")
    fi
    python "${SCRIPT_DIR}/eval_ecapa.py" --checkpoints "${SEED0[@]}" --no_remasc_eval --pa2021_dir "${PA2021_DIR}" \
        --pa2021_subsets hidden:trim,hidden:notrim --num_workers "${NUM_WORKERS}" \
        --scores_dir outputs/cm_scores --out_json outputs/ecapa_2021pa.json
    if [ "${PA2021_EVAL:-0}" = "1" ]; then
        python "${SCRIPT_DIR}/eval_ecapa.py" --no_remasc_eval --pa2021_dir "${PA2021_DIR}" --pa2021_subsets eval \
            --checkpoints "outputs/checkpoints/${B}_best.pt" "outputs/checkpoints/train2017_${B}_best.pt" \
                          "outputs/checkpoints/trainremasc_${B}_best.pt" --num_workers "${NUM_WORKERS}" \
            --scores_dir outputs/cm_scores --out_json outputs/ecapa_2021pa.json
    fi
fi

if [ "${STEP}" = "logits" ]; then
    main_checkpoints
    python "${SCRIPT_DIR}/eval_ecapa.py" --checkpoints "${CKPTS[@]}" --logits --remasc_dir "${REMASC_DIR}" --remasc_core_dev \
        --audio_2017 "${AUDIO_2017}" --protocol_2017 "${PROTO_2017}" \
        --audio_2017_dev "${AUDIO_2017_DEV}" --protocol_2017_dev "${PROTO_2017_DEV}" \
        --pa2019_dir "${PA2019_DIR}" ${PA2021_DIR:+--pa2021_dir "${PA2021_DIR}" --pa2021_subsets hidden:trim,hidden:notrim} \
        --num_workers "${NUM_WORKERS}" --scores_dir outputs/cm_scores_logit --out_json outputs/ecapa_logit.json
fi
