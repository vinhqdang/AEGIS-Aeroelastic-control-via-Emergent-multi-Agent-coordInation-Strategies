"""Welch tests (Holm-corrected) and per-seed stability counts for the
policies trained directly on the UVLM plant, plus jammed-surface
divergence from the training runs' own evaluation.

Reads paper/revision/uvlm_trained.json and results/uvlm_runs/<group>/;
writes paper/revision/uvlm_trained_stats.json.
"""
import argparse
import collections
import glob
import json
import os

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VARIANTS = ["ippo_blended", "shaped_shared", "ippo_physics",
            "ippo_shared", "mappo_shared", "vdn_shared"]
SPEEDS = {"1.05": "2", "1.25": "3", "1.45": "4"}


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="uvlm_s005")
    args = ap.parse_args()
    d = json.load(open(os.path.join(ROOT, "paper/revision/uvlm_trained.json")))
    pc = d["per_controller"]

    def arr(v, idx, field):
        out = []
        for s in pc["uvlm:" + v]["seeds"]:
            e = s[idx]
            out.append(e["growth"]["sigma"] if field == "sigma" else e[field])
        return np.array(out, dtype=float)

    stability = {v: {r: int((arr(v, i, "sigma") < 0).sum())
                     for r, i in SPEEDS.items()} for v in VARIANTS}
    tests = []
    for other in VARIANTS[1:]:
        for r, i in SPEEDS.items():
            a, b = arr("ippo_blended", i, "decay"), arr(other, i, "decay")
            t = stats.ttest_ind(a, b, equal_var=False)
            tests.append({"comparison": f"ippo_blended vs {other}", "ratio": r,
                          "mean_blended": float(a.mean()),
                          "mean_other": float(b.mean()),
                          "t": float(t.statistic), "p": float(t.pvalue)})
    adj = holm(np.array([t["p"] for t in tests]))
    for t, p in zip(tests, adj):
        t["p_holm"] = float(p)

    jams = {}
    for v in VARIANTS:
        agg = collections.defaultdict(list)
        files = sorted(glob.glob(os.path.join(
            ROOT, "results/uvlm_runs", args.group, f"{v}_s*.json")))
        for f in files:
            for row in json.load(open(f))["results"]:
                agg[row["condition"]["label"]].append(row["divergence_rate"])
        jams[v] = {k: 100.0 * float(np.mean(x)) for k, x in agg.items()}

    out = {"description": __doc__.strip(), "group": args.group,
           "small_signal_stable_seeds_of_10": stability,
           "welch_decay_tests": tests,
           "divergence_percent_training_eval": jams}
    path = os.path.join(ROOT, "paper/revision/uvlm_trained_stats.json")
    json.dump(out, open(path, "w"), indent=1)
    print("wrote", path)
    for t in tests:
        print(t["comparison"], t["ratio"], f"{t['p_holm']:.2g}")
    print(stability)


if __name__ == "__main__":
    main()
