"""Paired per-seed comparison of the operator against LQR on the 100-state plant,
computed from the committed results_episodes.csv (no new rollouts). Every seed
sees identical disturbance draws for every controller (batched_eval.py), so the
per-seed difference is a paired comparison.
Run from the repository root:  python submission/l4dc/scripts/paired_stats.py
"""
import os, json
import numpy as np, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
df = pd.read_csv(os.path.join(ROOT, "results_episodes.csv"))
out = {}
for sc in ["A", "B", "C"]:
    d = {}
    op = df[(df.scenario == sc) & (df.controller == "NeuralOperator")].set_index("seed")
    lq = df[(df.scenario == sc) & (df.controller == "LQR")].set_index("seed")
    for m in ["rmse", "overshoot", "effort"]:
        rel = (op[m] - lq[m]) / lq[m] * 100.0
        diff = op[m] - lq[m]
        d[m] = dict(mean_rel_pct=float(rel.mean()), min_rel_pct=float(rel.min()),
                    max_rel_pct=float(rel.max()),
                    n_seeds_operator_lower=int((diff < 0).sum()), n_seeds=int(len(diff)),
                    mean_diff=float(diff.mean()),
                    paired_t=float(diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)))))
    out[sc] = d
path = os.path.join(ROOT, "submission", "l4dc", "results", "paired_stats_100state.json")
json.dump(out, open(path, "w"), indent=2)
print(json.dumps(out, indent=1))
