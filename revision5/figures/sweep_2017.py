"""
Figure 4 of the camera-ready: replays and real users accepted by the complete system on 2017 V2 Eval as the CM
threshold sweeps (ASV threshold fixed), from the SpeechBrain-ECAPA reruns (revision4/remapped/revision2/b2).
Curves: sweep_2017.json (seeds averaged). Markers: the Dev-90% and Dev-95% operating points from B2.md, which are
the numbers in Table 8. Replaces revision2/b2/sweep_2017.pdf, whose RLS curve came from the earlier runs.
  python3 revision5/figures/sweep_2017.py   (writes paper/figures/sweep_2017.pdf and revision5/figures/sweep_2017.png)
"""
import json, re, sys, os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
B2 = os.path.join(ROOT, "revision4", "remapped", "revision2", "b2")
OUT = {"pdf": os.path.join(ROOT, "paper", "figures"), "png": os.path.dirname(os.path.abspath(__file__))}
COLORS = {"2019 PA": "#6b6b66", "2017 V2 train": "#d1495b", "ReMASC Core": "#2e8b57", "RLS (simulation only)": "#1b6ca8"}
curves = json.load(open(os.path.join(B2, "sweep_2017.json")))
md = open(os.path.join(B2, "B2.md")).read().split("## 2017 V2 Eval")[1].split("##")[0]
pts = {}
for line in md.splitlines():
    m = re.match(r"\| (.+?) \| ([\d.]+) / [\d.]+ / ([\d.]+) \| ([\d.]+) / [\d.]+ / ([\d.]+) \|", line)
    if m: pts[m.group(1)] = {"o": (float(m.group(2)), float(m.group(3))), "s": (float(m.group(4)), float(m.group(5)))}
assert set(pts) == set(COLORS), pts
plt.rcParams.update({"font.size": 7})
fig, ax = plt.subplots(figsize=(3.35, 1.8))
for det, c in curves.items():
    ax.plot(c["grid_real_users"], c["replays"], color=COLORS[det], lw=1.5, label=det)
    for mk, (x, y) in pts[det].items():
        ax.plot(x, y, mk, color=COLORS[det], ms=5, mec="white", mew=0.8)
ax.plot([], [], "o", color="#2b2b29", ms=5, label="90% of Dev genuine pass")
ax.plot([], [], "s", color="#2b2b29", ms=5, label="95% of Dev genuine pass")
ax.axhline(90.5, color="#9a9a9a", lw=1, ls="--"); ax.text(99, 93, "ASV alone: 90.5% of replays", fontsize=6, color="#6b6b66", ha="right")
ax.set_xlabel("real users accepted (%)"); ax.set_ylabel("replays accepted (%)")
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.grid(color="#e4e3df", lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(fontsize=6.5, frameon=False, loc="upper left", handlelength=1.4, borderaxespad=0.2)
fig.tight_layout(pad=0.2)
for ext in ("pdf", "png"): fig.savefig(os.path.join(OUT[ext], f"sweep_2017.{ext}"), dpi=200)
print(pts)
