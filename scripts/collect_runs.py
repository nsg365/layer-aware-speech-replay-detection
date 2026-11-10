"""
Collect every logged run into results/runs.jsonl, one line per (run, test set): config, seed, training
corpus, selected epoch, EER, and the bootstrap 95% interval where the per-clip scores exist
(outputs/phase0/bootstrap_summary.json). Paper tables are generated from this file
(scripts/make_tables.py), never typed by hand.

Rerun after copying new result JSONs from the server; the file is rewritten each time. Runs written
before this log existed have no recorded git hash ("git_hash": null, "backfilled": true).

  btp7thSem/bin/python scripts/collect_runs.py
"""
import os
import json
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "runs.jsonl")

# Result files with one entry per training run and eer_<test> fields
RUN_FILES = ("ecapa_results.json", "ecapa_2017_results.json", "ecapa_remasc_results.json",
             "ecapa_remasc_ablation.json", "mean_teacher_results.json", "biresolution_results.json")
TEST_KEYS = {"eer_2019_dev": "2019_dev", "eer_2017_eval": "2017_eval", "eer_2017_dev": "2017_dev",
             "eer_remasc_eval": "remasc_eval", "eer_remasc_core_dev": "remasc_core_dev"}
# Held-out set each training corpus selects its epoch on
SELECTION = {"2019pa": "2019_dev", "2017": "2017_dev", "remasc": "remasc_core_dev"}


def git_hash():
    try:
        return subprocess.check_output(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return None


def load(name):
    path = os.path.join(ROOT, "outputs", name)
    return json.load(open(path)) if os.path.exists(path) else {}


def main():
    crosseval = load("ecapa_crosseval.json")   # ReMASC Eval EERs of the 2019 PA runs, evaluated later
    boot = load(os.path.join("phase0", "bootstrap_summary.json")).get("eer", {})
    ci = {(run, test): v["ci95"] for test, models in boot.items() for m in models.values()
          for run, v in m["runs"].items()}

    lines = []
    for fname in RUN_FILES:
        for run, r in load(fname).items():
            r = dict(r)
            for k, v in crosseval.get(run, {}).items():
                r.setdefault(k, v)
            train_on = r.get("train_on") or "2019pa"
            config = {k: v for k, v in r.items() if not k.startswith("eer_") and k not in ("best_epoch", "seed")}
            # The diversity sweeps keep the final epoch (run_remasc_ablation.sh, SELECT_LAST=1)
            factor_sweep = any(r.get(k) for k in ("remasc_playback", "remasc_recorders", "remasc_envs"))
            selected_on = "final epoch" if factor_sweep else SELECTION.get(train_on)
            for key, test in TEST_KEYS.items():
                if key not in r or r[key] is None:
                    continue
                lines.append({"run": run, "source": f"outputs/{fname}", "git_hash": None, "backfilled": True,
                              "train_corpus": train_on, "test_corpus": test, "seed": r.get("seed", 0),
                              "epoch_selected": r.get("best_epoch"), "selected_on": selected_on,
                              "eer": r[key], "eer_ci95": ci.get((run, test)), "min_tdcf": None,
                              "config": config})

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        for line in lines:
            f.write(json.dumps(line) + "\n")
    print(f"{len(lines)} rows from {len({l['run'] for l in lines})} runs -> {OUT} (collected at {git_hash()})")


if __name__ == "__main__":
    main()
