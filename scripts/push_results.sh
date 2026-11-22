#!/usr/bin/env bash
# Commit and push the results of server runs (JSON results, logs, per-clip scores, Phase 0 outputs,
# SASV trial lists) so they can be pulled and checked elsewhere. Checkpoints and audio stay out
# (.gitignore). Run from anywhere inside the repo on the lab server:
#   ./scripts/push_results.sh
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
for p in outputs/*.json outputs/logs outputs/cm_scores outputs/cm_scores_logit outputs/phase0 outputs/asv_trial_scores outputs/meta revision revision2 revision3 revision4 protocols results; do
    if [ -e "$p" ]; then git add -- "$p"; fi   # one at a time: a missing path would make git add skip all
done
if git diff --cached --quiet; then
    echo "Nothing new to push."
    exit 0
fi
git commit -q -m "Server results $(date '+%Y-%m-%d %H:%M')"
# push first; pull (merge, no stash) only if rejected: a running job keeps rewriting its log, which breaks rebase/autostash
git push -q 2>/dev/null || { git pull -q --no-rebase --no-edit && git push -q; }
echo "Pushed: $(git log -1 --format='%h %s')"
git show --stat --format= HEAD | tail -1
