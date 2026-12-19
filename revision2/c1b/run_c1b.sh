#!/usr/bin/env bash
# ==============================================================================
# Round 2, C1b (server, inference only, est. ~1.3 GPU h): the ASVspoof 2021 PA full evaluation set (real
# replays, 94,068 bona fide + 627,264 spoof, never scored before), as a fixed random 10 % draw stratified by
# (label, talker-to-ASV distance D1-D6), numpy seed 20261116, drawn BEFORE any scoring and committed with the
# scores. The 12 checkpoints of Table 6 (2019 PA, 2017 V2 train, ReMASC Core: SpeechBrain ECAPA; RLS: ours), as
# they are: no retraining, no selection, no threshold set here. Partly blind: the hidden-trim subset used in the
# paper is a trimmed draw of these recordings at D4, so D4 rows are reported separately in the analysis.
#   ./revision2/c1b/run_c1b.sh 2>&1 | tee revision2/c1b/run_c1b.log
# ==============================================================================
set -euo pipefail
[ "${CONDA_DEFAULT_ENV:-}" = "${CONDA_ENV:-nihar_sagar}" ] || { echo "ERROR: conda activate nihar_sagar first"; exit 1; }
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
find_dir() { for c in "$@"; do if [ -e "$c" ]; then (cd "$(dirname "$c")" && echo "$(pwd)/$(basename "$c")"); return; fi; done; }
PA2021_DIR="${PA2021_DIR:-$(find_dir "${ROOT}/../ASVspoof2021_PA" "${ROOT}/ASVspoof2021_PA" "${HOME}/nihar_sagar/ASVspoof2021_PA")}"
[ -f "${PA2021_DIR}/keys/PA/CM/trial_metadata.txt" ] || { echo "ERROR: 2021 PA keys not found"; exit 1; }
cd "${ROOT}"
mkdir -p revision2/c1b/scores
export PYTHONPATH="${ROOT}/codebase_wavelm${PYTHONPATH:+:${PYTHONPATH}}"
echo "C1b | commit $(git rev-parse --short HEAD) | $(date '+%F %T')"
# 1. the draw (deterministic; rewritten identically if rerun)
python - "${PA2021_DIR}/keys/PA/CM/trial_metadata.txt" <<'PY'
import sys, collections, numpy as np
rows = [l.split() for l in open(sys.argv[1]) if len(l.split()) >= 12 and l.split()[11] == "eval"]
rng = np.random.default_rng(20261116)
by = collections.defaultdict(list)
for r in rows: by[(r[9], r[4])].append(r)   # (key, talker-to-ASV distance D*)
keep = []
for k in sorted(by):
    g = by[k]; n = int(round(0.1 * len(g)))
    keep += [g[i] for i in sorted(rng.choice(len(g), size=n, replace=False))]
with open("revision2/c1b/list.txt", "w") as f:
    for r in keep: f.write(f"{r[1]} {1 if r[9] == 'bonafide' else 0}\n")
with open("revision2/c1b/meta.txt", "w") as f:
    for r in keep: f.write(" ".join(r) + "\n")
c = collections.Counter((r[9], r[4]) for r in keep)
print(f"eval rows {len(rows)} -> drawn {len(keep)}:", dict(sorted(c.items())))
PY
# 2. scoring
AUDIO="$(python -c "import sys; sys.path.insert(0, 'codebase_wavelm'); from eval_ecapa import pa2021_audio_dir; print(pa2021_audio_dir('${PA2021_DIR}'))")"
SB=ecapa_sb_wavlm_L0-4_c512_trim40
CKPTS=()
for base in "${SB}" "train2017_${SB}" "trainremasc_${SB}" ecapa_wavlm_L0-4_c512_trim40_rlsonly; do
    for st in "" _seed1 _seed2; do c="outputs/checkpoints/${base}${st}_best.pt"; [ -f "$c" ] || { echo "ERROR: missing $c"; exit 1; }; CKPTS+=("$c"); done
done
python codebase_wavelm/eval_ecapa.py --checkpoints "${CKPTS[@]}" --logits --no_remasc_eval \
    --extra_test "2021pa_eval10:${AUDIO}:revision2/c1b/list.txt:flac" \
    --scores_dir revision2/c1b/scores --out_json revision2/c1b/eval.json
ls revision2/c1b/scores | wc -l
echo "Done: C1b ($(date '+%F %T'))"
