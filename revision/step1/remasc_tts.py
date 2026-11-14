"""
Step 1d: ReMASC Eval EER with and without the replays of speaker 0 (replayed text-to-speech, no genuine
clips; 8,856 of the 14,162 replays), for every system with ReMASC Eval scores in Tables 4 and 6.
Speaker labels: outputs/meta/remasc_eval_meta.txt (meta.csv column 3).

  btp7thSem/bin/python revision/step1/remasc_tts.py   (writes revision/step1/remasc_tts.{json,md})
"""
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, read_scores, Scored
from tdcf_tables import TABLE4, TABLE6

OUT = os.path.join(ROOT, "revision", "step1")
TTS = "0"


def main():
    spk = {p[0]: p[2] for p in (l.split() for l in open(os.path.join(ROOT, "outputs", "meta", "remasc_eval_meta.txt")))}
    rows = []
    for name, runs in [(f"{m} | {c}", r) for m, c, r in TABLE4] + [(f"Table 6 | {n}", r) for n, r in TABLE6]:
        full, no_tts, n = [], [], None
        for r in runs:
            sc = read_scores(r, "remasc_eval")
            clips = sorted(sc)
            y = np.array([sc[c][0] for c in clips]); s = np.array([sc[c][1] for c in clips])
            keep = np.array([spk[c] != TTS for c in clips])
            full.append(Scored(s, y).eer()); no_tts.append(Scored(s[keep], y[keep]).eer())
            n = (int((y == 1).sum()), int((y == 0).sum()), int((y[keep] == 0).sum()))
        sd = lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
        rows.append({"system": name, "seeds": len(runs), "genuine": n[0], "replayed": n[1], "replayed_without_tts": n[2],
                     "eer": round(float(np.mean(full)), 2), "eer_sd": round(sd(full), 2),
                     "eer_without_tts": round(float(np.mean(no_tts)), 2), "eer_without_tts_sd": round(sd(no_tts), 2)})
    json.dump(rows, open(os.path.join(OUT, "remasc_tts.json"), "w"), indent=1)
    with open(os.path.join(OUT, "remasc_tts.md"), "w") as f:
        r0 = rows[0]
        f.write(f"# ReMASC Eval EER (%) with and without the TTS speaker's replays\n\n{r0['genuine']} genuine; "
                f"{r0['replayed']} replayed, {r0['replayed_without_tts']} without speaker 0.\n\n"
                "| System | Seeds | All replays | Without TTS speaker | Change |\n|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['system']} | {r['seeds']} | {r['eer']:.2f} ± {r['eer_sd']:.2f} | "
                    f"{r['eer_without_tts']:.2f} ± {r['eer_without_tts_sd']:.2f} | {r['eer_without_tts'] - r['eer']:+.2f} |\n")
    print(open(os.path.join(OUT, "remasc_tts.md")).read())


if __name__ == "__main__":
    main()
