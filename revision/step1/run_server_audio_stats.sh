#!/usr/bin/env bash
# Step 1e/1g on the lab server (CPU, a few minutes; can run next to GPU jobs). Writes
# revision/step1/server/audio_stats.json, which scripts/push_results.sh pushes.
#   ./revision/step1/run_server_audio_stats.sh 2>&1 | tee revision/step1/server/audio_stats.log
set -euo pipefail
[ "${CONDA_DEFAULT_ENV:-}" = "${CONDA_ENV:-nihar_sagar}" ] || { echo "ERROR: conda activate nihar_sagar first"; exit 1; }
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
find_dir() { for c in "$@"; do if [ -e "$c" ]; then (cd "$(dirname "$c")" && echo "$(pwd)/$(basename "$c")"); return; fi; done; }
REMASC_DIR="${REMASC_DIR:-$(find_dir "${ROOT}/../ReMASC_16k" "${ROOT}/ReMASC_16k" "${HOME}/nihar_sagar/ReMASC_16k")}"
AUDIO_2017="${AUDIO_2017:-$(find_dir "${ROOT}/ASVspoof2017_V2_eval" "${ROOT}/../ASVspoof2017_V2_eval" "${HOME}/nihar_sagar/ASVspoof2017_V2_eval")}"
PROTO_DIR="${PROTO_DIR:-$(find_dir "${ROOT}/protocol_V2" "${ROOT}/../protocol_V2" "${HOME}/nihar_sagar/protocol_V2")}"
for p in "${REMASC_DIR}" "${AUDIO_2017}" "${PROTO_DIR}" "$(dirname "${AUDIO_2017}")/ASVspoof2017_V2_dev"; do
    [ -n "$p" ] && [ -e "$p" ] || { echo "ERROR: not found: ${p:-empty path}"; exit 1; }
done
mkdir -p "${ROOT}/revision/step1/server"
cd "${ROOT}"
echo "commit $(git rev-parse --short HEAD) | ReMASC ${REMASC_DIR} | 2017 $(dirname "${AUDIO_2017}") | protocols ${PROTO_DIR}"
python revision/step1/server_audio_stats.py --remasc_dir "${REMASC_DIR}" --dir_2017 "$(dirname "${AUDIO_2017}")" \
    --proto_dir "${PROTO_DIR}" --out revision/step1/server
