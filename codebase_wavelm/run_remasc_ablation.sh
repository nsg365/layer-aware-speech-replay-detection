#!/usr/bin/env bash
# ==============================================================================
# ReMASC diversity ablation: is device diversity (and not just more data) what makes
# ReMASC-trained models transfer to ASVspoof 2017 V2?
#
# Same recipe as the ReMASC runs in the report (SpeechBrain ECAPA, WavLM Layers 0-4,
# silence trimmed at 40 dB, 10 epochs), but trained on subsets with a FIXED number of clips
# per class, equally many of each class per environment/recorder condition. The size run selects
# the epoch on held-out ReMASC core speakers as in the report; the factor sweeps keep the final
# epoch, because some subsets (e.g. the iPod) have no held-out-speaker clips:
#   plan      print device/environment overlap and the largest usable PER_CLASS (run first)
#   size      all devices, 1507 clips per class (= 2017 V2 train size), SEEDS 0 1 2
#   playback  1..5 playback devices
#   recorder  1..4 recorders
#   env       1..4 environments
# Each subset is tested on 2017 V2 eval and ReMASC eval; results go to
# outputs/ecapa_remasc_ablation.json (summarize with summarize_remasc_ablation.py).
# Finished runs are skipped, so the sweep can be restarted.
#
# Usage (from the repo root on the lab server, nihar_sagar env active):
#   ./codebase_wavelm/run_remasc_ablation.sh plan
#   PER_CLASS=900 ./codebase_wavelm/run_remasc_ablation.sh playback 2>&1 | tee outputs/logs/remasc_abl_playback.out
# Options (environment): PER_CLASS (required for playback/recorder/env; 1507 for size),
#   SEEDS ("0"; "0 1 2" for size), MAX_COMBOS (5 subsets per subset size),
#   SUBSETS_OVERRIDE (train exactly these subsets, space-separated, e.g. "1,2 1,2,3,4"),
#   IDS (values to vary, e.g. IDS=1,2,3,4 for playback leaves out the vehicle speaker, which only
#   exists in the vehicle environment).
# ==============================================================================
set -euo pipefail

AXIS="${1:-}"
case "${AXIS}" in
    plan|size|playback|recorder|env) ;;
    *) echo "Usage: $0 plan|size|playback|recorder|env"; exit 1 ;;
esac
MAX_COMBOS="${MAX_COMBOS:-5}"

if [ "${CONDA_DEFAULT_ENV:-}" != "${CONDA_ENV:-nihar_sagar}" ]; then
    echo "ERROR: Activate the nihar_sagar Conda environment first."
    echo "Run: conda activate nihar_sagar"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REMASC_DIR=""
for candidate in "${SCRIPT_DIR}/../ReMASC_16k" "${SCRIPT_DIR}/../../ReMASC_16k" "${HOME}/nihar_sagar/ReMASC_16k"; do
    if [ -f "${candidate}/core/meta.csv" ] && [ -f "${candidate}/eval/meta.csv" ]; then
        REMASC_DIR="$(cd "${candidate}" && pwd)"
        break
    fi
done
if [ -z "${REMASC_DIR}" ]; then
    echo "ERROR: Converted ReMASC (ReMASC_16k with core/ and eval/) not found."
    exit 1
fi

if [ "${AXIS}" = "plan" ]; then
    python "${SCRIPT_DIR}/remasc_ablation_plan.py" --remasc_dir "${REMASC_DIR}" --max_combos "${MAX_COMBOS}"
    exit 0
fi

if [ "${AXIS}" = "size" ]; then
    PER_CLASS="${PER_CLASS:-1507}"
    SEEDS="${SEEDS:-0 1 2}"
    SUBSETS=("all")
else
    if [ -z "${PER_CLASS:-}" ]; then
        echo "ERROR: Set PER_CLASS (run '$0 plan' first to see the largest size every subset allows)."
        exit 1
    fi
    SEEDS="${SEEDS:-0}"
    if [ -n "${SUBSETS_OVERRIDE:-}" ]; then
        # Space-separated subsets, e.g. SUBSETS_OVERRIDE="1,2 1 4 1,2,3,4"
        read -r -a SUBSETS <<< "${SUBSETS_OVERRIDE}"
    else
        mapfile -t SUBSETS < <(python "${SCRIPT_DIR}/remasc_ablation_plan.py" --remasc_dir "${REMASC_DIR}" \
                                  --combos "${AXIS}" --max_combos "${MAX_COMBOS}" ${IDS:+--ids "${IDS}"})
    fi
fi

OUT_JSON="${ABL_OUT_JSON:-outputs/ecapa_remasc_ablation.json}"  # revision P8 writes new seeds elsewhere
DONE_JSON="outputs/ecapa_remasc_ablation.json"                    # runs already done there are skipped too
# Same outputs/ root as run_ecapa.sh (the repo root's outputs/, else the one next to the code)
if [ -z "${WORK_DIR:-}" ]; then
    if [ -d "${SCRIPT_DIR}/../outputs" ]; then
        WORK_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
    else
        WORK_DIR="${SCRIPT_DIR}"
    fi
fi
export WORK_DIR
cd "${WORK_DIR}"
mkdir -p outputs/logs
echo "Axis: ${AXIS} | per class: ${PER_CLASS} | seeds: ${SEEDS} | subsets: ${SUBSETS[*]}"

FAILED=()
for subset in "${SUBSETS[@]}"; do
    for seed in ${SEEDS}; do
        PLAYBACK="" RECORDERS="" ENVS="" TAG="" SELECT_LAST=1
        case "${AXIS}" in
            playback) PLAYBACK="${subset}"; TAG="_pb${subset//,/}" ;;
            recorder) RECORDERS="${subset}"; TAG="_rec${subset//,/}" ;;
            env)      ENVS="${subset}"; TAG="_env${subset//,/}" ;;
            size)     SELECT_LAST=0 ;;
        esac
        SEED_TAG=""
        if [ "${seed}" != "0" ]; then SEED_TAG="_seed${seed}"; fi
        RUN="trainremasc_ecapa_sb_wavlm_L0-4_c512_trim40${TAG}_n${PER_CLASS}${SEED_TAG}"
        if { [ -f "${OUT_JSON}" ] && grep -q "\"${RUN}\"" "${OUT_JSON}"; } || { [ -f "${DONE_JSON}" ] && grep -q "\"${RUN}\"" "${DONE_JSON}"; }; then
            echo "=== ${RUN}: already done, skipping"
            continue
        fi
        echo "=== ${RUN}"
        if ! env TRAIN_ON=remasc BACKEND=speechbrain TRIM=40 NO_2019=1 SEED="${seed}" PER_CLASS="${PER_CLASS}" SELECT_LAST="${SELECT_LAST}" \
                 PLAYBACK="${PLAYBACK}" RECORDERS="${RECORDERS}" ENVS="${ENVS}" OUT_JSON_OVERRIDE="${OUT_JSON}" \
                 "${SCRIPT_DIR}/run_ecapa.sh" train; then
            echo "!!! ${RUN} failed (see its log); continuing"
            FAILED+=("${RUN}")
        fi
    done
done

echo "Done. Failed runs: ${#FAILED[@]} ${FAILED[*]:-}"
python "${SCRIPT_DIR}/summarize_remasc_ablation.py" --results "${OUT_JSON}"
