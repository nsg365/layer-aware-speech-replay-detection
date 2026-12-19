#!/usr/bin/env bash
# ==============================================================================
# Revision P10 (inference only, ~15-25 min): linear probes of WavLM-Base+ layers 0-12 for the RLS
# loudspeaker parameters, on 2019 PA Dev genuine clips (see probe_layers.py). Fits beside a training run.
#
#   ./revision/p10/run_p10.sh 2>&1 | tee revision/p10/run_p10.log
# ==============================================================================
set -euo pipefail
[ "${CONDA_DEFAULT_ENV:-}" = "${CONDA_ENV:-nihar_sagar}" ] || { echo "ERROR: conda activate nihar_sagar first"; exit 1; }
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
find_dir() { for c in "$@"; do if [ -e "$c" ]; then (cd "$(dirname "$c")" && echo "$(pwd)/$(basename "$c")"); return; fi; done; }
PA2019_DIR="${PA2019_DIR:-$(find_dir "${ROOT}/ASVspoof2019_PA/PA" "${ROOT}/../ASVspoof2019_PA/PA" "${HOME}/nihar_sagar/ASVspoof2019_PA/PA")}"
[ -n "${PA2019_DIR}" ] && [ -e "${PA2019_DIR}" ] || { echo "ERROR: 2019 PA not found"; exit 1; }
cd "${ROOT}"
echo "P10 | commit $(git rev-parse --short HEAD) | $(date '+%F %T')"
export PYTHONPATH="${ROOT}/codebase_wavelm${PYTHONPATH:+:${PYTHONPATH}}"
python revision/p10/probe_layers.py --pa2019_dir "${PA2019_DIR}" --out revision/p10
echo "Done: P10 ($(date '+%F %T'))"
