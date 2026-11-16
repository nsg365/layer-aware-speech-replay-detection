"""
Round 2, B3: ReMASC Eval EER with and without the TTS speaker's replays (speaker 0: replayed text-to-speech,
no genuine clips; 8,856 of 14,162 replays) for every row of Tables 3 and 5. Extends revision/step1/remasc_tts.py.
  btp7thSem/bin/python revision2/b3/remasc_tts2.py   (writes revision2/b3/remasc_tts.{json,md})
"""
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common2 import ROOT, TABLE3, TABLE5, read_scores
from common import Scored

OUT = os.path.dirname(os.path.abspath(__file__))


def main():
    spk = {p[0]: p[2] for p in (l.split() for l in open(os.path.join(ROOT, "outputs", "meta", "remasc_eval_meta.txt")))}
    rows = []
    for table, items in (("Table 3", TABLE3), ("Table 5", TABLE5)):
        for name, runs in items:
            full, no_tts = [], []
            for r in runs:
                sc = read_scores(r, "remasc_eval")
                if sc is None:
                    continue
                clips = sorted(sc)
                y = np.array([sc[c][0] for c in clips]); s = np.array([sc[c][1] for c in clips])
                keep = np.array([spk[c] != "0" for c in clips])
                full.append(Scored(s, y).eer()); no_tts.append(Scored(s[keep], y[keep]).eer())
            if not full:
                rows.append({"table": table, "system": name, "seeds": 0}); continue
            sd = lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
            rows.append({"table": table, "system": name.strip(), "seeds": len(full), "eer": round(float(np.mean(full)), 2),
                         "eer_sd": round(sd(full), 2), "eer_without_tts": round(float(np.mean(no_tts)), 2),
                         "eer_without_tts_sd": round(sd(no_tts), 2)})
    json.dump(rows, open(os.path.join(OUT, "remasc_tts.json"), "w"), indent=1)
    with open(os.path.join(OUT, "remasc_tts.md"), "w") as f:
        f.write("# B3: ReMASC Eval EER (%) with and without the TTS speaker's replays (2,118 genuine; 14,162 / 5,306 replays)\n\n"
                "| Table | System | Seeds | All replays | Without TTS | Change |\n|---|---|---|---|---|---|\n")
        for r in rows:
            if r["seeds"] == 0:
                f.write(f"| {r['table']} | {r['system']} | n/a (no score files) | | | |\n"); continue
            f.write(f"| {r['table']} | {r['system']} | {r['seeds']} | {r['eer']:.2f} ± {r['eer_sd']:.2f} | "
                    f"{r['eer_without_tts']:.2f} ± {r['eer_without_tts_sd']:.2f} | {r['eer_without_tts'] - r['eer']:+.2f} |\n")
    print(open(os.path.join(OUT, "remasc_tts.md")).read())


if __name__ == "__main__":
    main()
