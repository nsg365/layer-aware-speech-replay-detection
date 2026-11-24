# Round 4: paper analyses rerun on the SpeechBrain runs

These are the outputs of the paper's existing analysis scripts (revision/p*, revision/step1, revision2/*, revision3/*), unchanged, run in a scratch copy of the repository (`git worktree` at e90c6bd + this round's results). In that copy, every score file of a round 1–3 our-ECAPA run, `ecapa_wavlm_...`, was replaced by the score file of its SpeechBrain rerun `ecapa_sb_wavlm_...` from `revision4/scores`, under the same name:

- 2019 PA (`ecapa_wavlm_L0-4_c512_trim40`) and ReMASC Core (`trainremasc_ecapa_wavlm_...`) were mapped to the SpeechBrain detectors already in `outputs/cm_scores_logit`.
- Score files with no SpeechBrain counterpart were deleted, so that any script still using them fails:
  - the layer-0-only RLS run of revision/p7, which is not in the paper;
  - the quality-class ReplayDF scores of revision3/e2, which are not in the paper.

Each file here has the same relative path as the original it replaces in the paper's sources. revision/p7 failed as intended. The L0-12 RLS comparison and the K sweep were computed directly with `revision3/rcommon.py` over `revision4/scores`; the values are in `revision4/analysis/`.

The original round 1–3 outputs stay where they were, as the record of the earlier runs. The paper uses only the files here and those in `revision4/analysis`.
