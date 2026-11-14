"""
Audit 0c: why does the 2019 PA-trained ECAPA fail on the simulated 2021 PA hidden subset (notrim)?
Seed-0 log-odds score files only; the threshold of each model is its EER point on its OWN held-out
data (2019 PA Dev, or the 8 held-out ReMASC Core speakers), never on a 2021 test set.
  btp7thSem/bin/python revision/audit/diag_2021_hidden.py > revision/audit/diag_2021_hidden.txt
"""
import collections
import numpy as np

D = "outputs/cm_scores_logit/"
META = "outputs/meta/pa2021_hidden_meta.txt"


def load(path):
    ids, lab, sc = [], [], []
    for line in open(path):
        a = line.split()
        ids.append(a[0]); lab.append(int(a[1])); sc.append(float(a[2]))
    return ids, np.array(lab), np.array(sc)


def eer_point(lab, sc):
    best = None
    for t in np.quantile(sc, np.linspace(0, 1, 2001)):
        frr, far = (sc[lab == 1] < t).mean(), (sc[lab == 0] >= t).mean()
        if best is None or abs(frr - far) < best[0]:
            best = (abs(frr - far), t, (frr + far) / 2)
    return best[1], best[2]


meta = {a[1]: a for a in (l.split() for l in open(META))}
for model, dev in [("ecapa_sb_wavlm_L0-4_c512_trim40", "2019_dev"),
                   ("trainremasc_ecapa_sb_wavlm_L0-4_c512_trim40", "remasc_core_dev")]:
    _, l, s = load(D + f"{model}__{dev}.txt")
    thr, eer = eer_point(l, s)
    print(f"{model}: threshold = EER point on {dev} (EER {100 * eer:.2f}%) = {thr:.3f}")
    for sub in ("2021pa_hidden_notrim", "2021pa_hidden_trim"):
        ids, l2, s2 = load(D + f"{model}__{sub}.txt")
        print(f"  {sub}: genuine rejected {100 * (s2[l2 == 1] < thr).mean():.1f}% | replays accepted "
              f"{100 * (s2[l2 == 0] >= thr).mean():.1f}% | median log-odds genuine {np.median(s2[l2 == 1]):.2f}, "
              f"replay {np.median(s2[l2 == 0]):.2f} | EER on the subset itself {100 * eer_point(l2, s2)[1]:.2f}%")
        acc = collections.defaultdict(list)
        for i, lab, sc in zip(ids, l2, s2):
            acc[("genuine" if lab == 1 else "replay", meta[i][2])].append(sc >= thr)
        for kind in ("genuine", "replay"):
            print(f"    {kind} accepted, by ASV room: " +
                  " ".join(f"{room}:{100 * np.mean(v):.0f}" for (k, room), v in sorted(acc.items()) if k == kind))
