#!/usr/bin/env bash
# ==============================================================================
# Round 2, C1a, stage 2 (server): ReplayDF bona fide replays vs their M-AILABS originals (blind test, plan in
# revision2/PART_C_PLAN.md, approved). Data stay OUTSIDE the repository (EXT_DIR); only lists, logs and scores
# are written here.
#   1. plan:     pairs.tsv (replay -> original) and the originals needed per M-AILABS archive
#   2. extract:  each M-AILABS archive is streamed (curl | python), only the needed originals are written
#   3. convert:  16 kHz mono wav for both classes, every file checked; list.txt
#   4. score:    the 12 checkpoints of Table 6 (as in C1b), as they are: no retraining, no selection, no
#                threshold set on this data (est. ~1 GPU h)
# Resumable: finished archives and converted files are skipped on a rerun.
#   env EXT_DIR=$HOME/nihar_sagar/external ./revision2/c1a/run_c1a.sh 2>&1 | tee revision2/c1a/run_c1a.log
# ==============================================================================
set -euo pipefail
[ "${CONDA_DEFAULT_ENV:-}" = "nihar_sagar" ] || { echo "ERROR: conda activate nihar_sagar first"; exit 1; }
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EXT_DIR="${EXT_DIR:-$(cd "${ROOT}/.." && pwd)/external}"
REPLAYDF="${EXT_DIR}/ReplayDF"
OUT="${EXT_DIR}/replaydf_c1a"
MAILABS_URL="${MAILABS_URL:-https://ics.tau-ceti.space/data/Training/stt_tts}"
[ -d "${REPLAYDF}/wav" ] || { echo "ERROR: ${REPLAYDF}/wav not found (run fetch_replaydf.sh first)"; exit 1; }
cd "${ROOT}"
mkdir -p "${OUT}/orig"
PREP="python revision2/c1a/prepare_c1a.py --replaydf ${REPLAYDF} --out ${OUT}"
echo "C1a stage 2 | commit $(git rev-parse --short HEAD) | ReplayDF $(git -C "${REPLAYDF}" rev-parse --short HEAD) | $(date '+%F %T')"
df -h "${EXT_DIR}" | tail -1

# 1. plan
${PREP} plan

# 2. extract (archive sizes logged first; the archives themselves are not kept)
for lang in $(cat revision2/c1a/langs.txt); do
    url="${MAILABS_URL}/${lang}.tgz"
    echo "${lang}: $(curl -sIL "${url}" | grep -i '^content-length' | tail -1 | tr -d '\r')"
done
for lang in $(cat revision2/c1a/langs.txt); do
    [ -f "${OUT}/orig/.done_${lang}" ] && { echo "${lang}: done earlier"; continue; }
    echo "${lang}: streaming $(date '+%T')"
    set +o pipefail   # the reader stops early once every needed file is found; curl then exits on a closed pipe
    curl -sSL --retry 5 "${MAILABS_URL}/${lang}.tgz" | ${PREP} extract --lang "${lang}" || true
    set -o pipefail
    [ -f "${OUT}/orig/.done_${lang}" ] || { echo "ERROR: ${lang} incomplete (rerun to resume)"; exit 1; }
done

# 3. convert and list
${PREP} convert
du -sh "${OUT}/16k"

# 4. score
export PYTHONPATH="${ROOT}/codebase_wavelm${PYTHONPATH:+:${PYTHONPATH}}"
mkdir -p revision2/c1a/scores
SB=ecapa_sb_wavlm_L0-4_c512_trim40
CKPTS=()
for base in "${SB}" "train2017_${SB}" "trainremasc_${SB}" ecapa_wavlm_L0-4_c512_trim40_rlsonly; do
    for st in "" _seed1 _seed2; do c="outputs/checkpoints/${base}${st}_best.pt"; [ -f "$c" ] || { echo "ERROR: missing $c"; exit 1; }; CKPTS+=("$c"); done
done
echo "scoring $(wc -l < revision2/c1a/list.txt) clips x ${#CKPTS[@]} checkpoints | $(date '+%F %T')"
python codebase_wavelm/eval_ecapa.py --checkpoints "${CKPTS[@]}" --logits --no_remasc_eval \
    --extra_test "replaydf_bonafide:${OUT}/16k:revision2/c1a/list.txt:wav" \
    --scores_dir revision2/c1a/scores --out_json revision2/c1a/eval.json
ls revision2/c1a/scores | wc -l
echo "Done: C1a stage 2 ($(date '+%F %T'))"
