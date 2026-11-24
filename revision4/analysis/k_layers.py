"""
Round 4: the K sweep (fixed sets of K simulated loudspeakers) and WavLM layers 0-12 against 0-4 for RLS, simulation
only, SpeechBrain ECAPA, 3 seeds (revision4/scores). Paired cluster bootstrap as in revision3/rcommon.py.
  btp7thSem/bin/python revision4/analysis/k_layers.py   (writes revision4/analysis/k_layers.json)
"""
import os
import sys
import json

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "revision3"))
import rcommon
from rcommon import seeds, SB, eer_stats, paired
rcommon.DIRS.insert(0, os.path.join(ROOT, "revision4", "scores"))

P = f"{SB}_rlsonly"
L12 = "ecapa_sb_wavlm_L0-12_c512_trim40_rlsonly"
res = {"K": {k: eer_stats(seeds(f"{P}_K{k}"), "2017_eval") for k in (1, 2, 4, 8, 16, 64, 256)},
       "layers_0_12": {t: eer_stats(seeds(L12), t) for t in ("2017_eval", "remasc_eval", "2021pa_hidden_trim")},
       "layers_0_12_vs_0_4_2017": paired(seeds(L12), seeds(P), "2017_eval")}
json.dump(res, open(os.path.join(HERE, "k_layers.json"), "w"), indent=1)
print(json.dumps({"K": {k: v["mean"] for k, v in res["K"].items()}, "L0-12 vs L0-4": res["layers_0_12_vs_0_4_2017"]}))
