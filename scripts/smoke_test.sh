#!/usr/bin/env bash
# ==============================================================================
# Smoke test after a long break (lab server, about 10 minutes): one 1-epoch run of the main model (SpeechBrain
# ECAPA on WavLM layers 0-4, RLS simulation only, seed 0), written OUTSIDE the repository (default ~/smoke_test).
# It checks the conda env, the GPU, every dataset path, the WavLM / SpeechBrain downloads and RLS in one go.
# One epoch is far too short for a meaningful EER: the point is that it runs end to end.
#   conda activate nihar_sagar
#   bash scripts/smoke_test.sh                 (SMOKE_OUT=/some/dir to write elsewhere)
# ==============================================================================
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../revision3/common.sh"
OUT="${SMOKE_OUT:-${HOME}/smoke_test}"
mkdir -p "${OUT}/scores"
data_args "${OUT}"
python codebase_wavelm/train_ecapa.py "${DATA[@]}" --backend speechbrain --train_on 2019pa --rls only --select_last \
    --epochs 1 --seed 0 --tag _smoke
echo "Smoke test finished: ${OUT}/results.json, ${OUT}/scores/"
