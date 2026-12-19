# Round 3: shared data paths, training arguments and a run helper. Sourced by revision3/e*/run_*.sh.
# Every training run: our data paths, 40 dB trimming, the 0.5 room/microphone channel setting of run_rls*.sh;
# fp16 autocast for the frozen WavLM as in every earlier run (decision 1 of revision3/PLAN.md); RLS in fp32.
[ "${CONDA_DEFAULT_ENV:-}" = "${CONDA_ENV:-nihar_sagar}" ] || { echo "ERROR: conda activate nihar_sagar first"; exit 1; }
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXT_DIR="${EXT_DIR:-$(cd "${ROOT}/.." && pwd)/external}"
find_dir() { for c in "$@"; do if [ -e "$c" ]; then (cd "$(dirname "$c")" && echo "$(pwd)/$(basename "$c")"); return; fi; done; }
REMASC_DIR="${REMASC_DIR:-$(find_dir "${ROOT}/../ReMASC_16k" "${HOME}/nihar_sagar/ReMASC_16k")}"
AUDIO_2017="${AUDIO_2017:-$(find_dir "${ROOT}/ASVspoof2017_V2_eval" "${ROOT}/../ASVspoof2017_V2_eval" "${HOME}/nihar_sagar/ASVspoof2017_V2_eval")}"
PA2019_DIR="${PA2019_DIR:-$(find_dir "${ROOT}/ASVspoof2019_PA/PA" "${ROOT}/../ASVspoof2019_PA/PA" "${HOME}/nihar_sagar/ASVspoof2019_PA/PA")}"
PA2021_DIR="${PA2021_DIR:-$(find_dir "${ROOT}/../ASVspoof2021_PA" "${ROOT}/ASVspoof2021_PA" "${HOME}/nihar_sagar/ASVspoof2021_PA")}"
PROTO_DIR="${PROTO_DIR:-$(find_dir "${ROOT}/protocol_V2" "${ROOT}/../protocol_V2" "${HOME}/nihar_sagar/protocol_V2")}"
DIR_2017="$(dirname "${AUDIO_2017}")"
for p in "${REMASC_DIR}" "${AUDIO_2017}" "${PA2019_DIR}" "${PA2021_DIR}" "${PROTO_DIR}" "${EXT_DIR}/replaydf_c1a/16k"; do
    [ -n "$p" ] && [ -e "$p" ] || { echo "ERROR: data not found (${p:-empty path})"; exit 1; }
done
NUM_WORKERS="${NUM_WORKERS:-12}"
SEEDS="${SEEDS:-0 1 2}"
cd "${ROOT}"
mkdir -p outputs/checkpoints
export PYTHONPATH="${ROOT}/codebase_wavelm${PYTHONPATH:+:${PYTHONPATH}}"
python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 'ERROR: no CUDA GPU visible')"
REPLAYDF="replaydf_bonafide:${EXT_DIR}/replaydf_c1a/16k:revision2/c1a/list.txt:wav"

data_args() {  # <out dir>: data paths and outputs; 2021 PA only if WITH_2021=1
    DATA=(--train_audio "${PA2019_DIR}/ASVspoof2019_PA_train/flac"
          --train_proto "${PA2019_DIR}/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.train.trn.txt"
          --dev_audio "${PA2019_DIR}/ASVspoof2019_PA_dev/flac"
          --dev_proto "${PA2019_DIR}/ASVspoof2019_PA_cm_protocols/ASVspoof2019.PA.cm.dev.trl.txt"
          --audio_2017 "${AUDIO_2017}" --protocol_2017 "${PROTO_DIR}/ASVspoof2017_V2_eval.trl.txt"
          --train_audio_2017 "${DIR_2017}/ASVspoof2017_V2_train" --train_proto_2017 "${PROTO_DIR}/ASVspoof2017_V2_train.trn.txt"
          --dev_audio_2017 "${DIR_2017}/ASVspoof2017_V2_dev" --dev_proto_2017 "${PROTO_DIR}/ASVspoof2017_V2_dev.trl.txt"
          --remasc_dir "${REMASC_DIR}" --trim_db 40 --rls_channel 0.5 --num_workers "${NUM_WORKERS}"
          --out_json "$1/results.json" --scores_dir "$1/scores")
    if [ "${WITH_2021:-0}" = "1" ]; then DATA+=(--pa2021_dir "${PA2021_DIR}"); fi
}
seed_tag() { [ "$1" = "0" ] && echo "" || echo "_seed$1"; }
done_run() { python -c "import json,os,sys; p=sys.argv[2]; sys.exit(0 if os.path.exists(p) and sys.argv[1] in json.load(open(p)) else 1)" "$1" "$2"; }
log_run() {  # <experiment> <run> <seed> <start epoch s>: one RUNLOG.md row
    echo "| $(date '+%F') | $1 | \`$2\` | $(git rev-parse --short HEAD) | $3 | $(( ($(date +%s) - $4) / 60 )) min | revision3/${1,,}/ |" >> revision3/RUNLOG.md
}
score_replaydf() {  # <out dir> <checkpoint...>: ReplayDF scores for checkpoints (ablation runs: no 2021 PA)
    local out="$1"; shift
    python codebase_wavelm/eval_ecapa.py --checkpoints "$@" --logits --no_remasc_eval --extra_test "${REPLAYDF}" \
        --scores_dir "${out}/scores" --out_json "${out}/eval_replaydf.json"
}
gpu_check() { nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader; }
# GPU utilisation every 30 s while the calling script runs (decides whether jobs can run concurrently)
GPU_LOG="revision3/gpu_$(basename "$0" .sh)_$(date +%m%d_%H%M).csv"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv,noheader -l 30 >> "${GPU_LOG}" 2>/dev/null &
GPU_MON=$!
trap 'kill ${GPU_MON} 2>/dev/null || true' EXIT
