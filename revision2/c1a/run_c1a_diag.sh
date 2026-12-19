#!/usr/bin/env bash
# ==============================================================================
# Round 2, C1a diagnostic (server, est. ~15 min GPU + a few min CPU). Added after the C1a result, before any
# write-up: on ReplayDF the genuine class (M-AILABS studio audio) never went through a room or a microphone, while
# every replay did, so a detector could score well by detecting "recorded in a room" rather than a loudspeaker.
#   1. score the RLS part-ablation checkpoints of Table 5 (as they are): second hop only (room + microphone, no
#      loudspeaker: the direct test of that concern), non-linearity only, linear response only
#   2. simple clip properties used directly as scores (duration, RMS level, peak level, noise floor), as done for
#      ReMASC in the paper
# Reported whatever the outcome.
#   env EXT_DIR=$HOME/nihar_sagar/external ./revision2/c1a/run_c1a_diag.sh 2>&1 | tee revision2/c1a/run_c1a_diag.log
# ==============================================================================
set -euo pipefail
[ "${CONDA_DEFAULT_ENV:-}" = "${CONDA_ENV:-nihar_sagar}" ] || { echo "ERROR: conda activate nihar_sagar first"; exit 1; }
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EXT_DIR="${EXT_DIR:-$(cd "${ROOT}/.." && pwd)/external}"
AUDIO="${EXT_DIR}/replaydf_c1a/16k"
cd "${ROOT}"
[ -f revision2/c1a/list.txt ] && [ -d "${AUDIO}" ] || { echo "ERROR: run run_c1a.sh first"; exit 1; }
echo "C1a diagnostic | commit $(git rev-parse --short HEAD) | $(date '+%F %T')"
export PYTHONPATH="${ROOT}/codebase_wavelm${PYTHONPATH:+:${PYTHONPATH}}"
CKPTS=()
for part in hop non lin; do
    for st in "" _seed1 _seed2; do
        c="outputs/checkpoints/ecapa_wavlm_L0-4_c512_trim40_rlsonly_${part}${st}_best.pt"
        [ -f "$c" ] || { echo "ERROR: missing $c"; exit 1; }; CKPTS+=("$c")
    done
done
mkdir -p revision2/c1a/scores_diag
python codebase_wavelm/eval_ecapa.py --checkpoints "${CKPTS[@]}" --logits --no_remasc_eval \
    --extra_test "replaydf_bonafide:${AUDIO}:revision2/c1a/list.txt:wav" \
    --scores_dir revision2/c1a/scores_diag --out_json revision2/c1a/eval_diag.json
# clip properties as scores (after the same 40 dB trimming as the detectors), one file per property
python - "${AUDIO}" <<'PY'
import sys, numpy as np, soundfile as sf, librosa
from multiprocessing import Pool
audio = sys.argv[1]
items = [l.split() for l in open("revision2/c1a/list.txt")]
def props(fid):
    y, sr = sf.read(f"{audio}/{fid}.wav", dtype="float32")
    t, _ = librosa.effects.trim(y, top_db=40, frame_length=400, hop_length=160)
    y = t if len(t) >= 1600 else y
    fr = librosa.util.frame(np.pad(y, (0, max(0, 400 - len(y)))), frame_length=400, hop_length=160)
    e = 10 * np.log10(np.mean(fr ** 2, axis=0) + 1e-12)
    return (len(y) / sr, 10 * np.log10(np.mean(y ** 2) + 1e-12), 20 * np.log10(np.max(np.abs(y)) + 1e-12), np.percentile(e, 5))
with Pool(16) as p:
    P = np.array(p.map(props, [i[0] for i in items], chunksize=64))
for k, name in enumerate(["duration", "rms_db", "peak_db", "noise_floor_db"]):
    with open(f"revision2/c1a/scores_diag/property_{name}__replaydf_bonafide.txt", "w") as f:
        f.writelines(f"{fid} {lab} {P[i, k]:.6f}\n" for i, (fid, lab) in enumerate(items))
print("clip properties written")
PY
ls revision2/c1a/scores_diag | wc -l
echo "Done: C1a diagnostic ($(date '+%F %T'))"
