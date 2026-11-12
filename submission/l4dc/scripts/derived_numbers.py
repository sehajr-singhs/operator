"""Every derived number quoted in the paper that is not read directly off a results
file, computed from those files. Output: results/derived_numbers.json."""
import os, json, math
import numpy as np, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
SUB = os.path.join(ROOT, "submission", "l4dc")
R = json.load(open(os.path.join(SUB, "results", "recertify_sound.json")))
out = {}
p = R["pilot"]
for mode in ("relaxed", "strict"):
    f0, f9 = p[mode]["fixed_lqr"][0]["certified_rho"], p[mode]["fixed_lqr"][-1]["certified_rho"]
    g0, g9 = p[mode]["gs_lqr"][0]["certified_rho"], p[mode]["gs_lqr"][-1]["certified_rho"]
    op9 = p[mode]["operator_seed0"][-1]["certified_rho"]
    held = [k for k in range(5) if all(r["certified_rho"] == 2.956 for r in p[mode][f"operator_seed{k}"])]
    out[f"pilot_{mode}"] = dict(fixed_loss_pct=100 * (1 - f9 / f0), gs_loss_pct=100 * (1 - g9 / g0),
                                op_over_best_lqr_at_w09=op9 / max(f9, g9), seeds_holding_ceiling=held)
# operator metric floor M >= 0.5 I  ->  relaxed condition implies strict decay on the annulus
r0, lam, alpha, eps = 0.2, 0.5, 4.0, 1e-2
Vmin = lam * r0 ** 2
out["pilot_relaxed_implies_rate"] = alpha - eps / Vmin
# 100-state boundary-jump bound with the WORST per-episode positive jump over all seeds
df = pd.read_csv(os.path.join(ROOT, "results_episodes.csv"))
op = df[df.controller == "NeuralOperator"]
lamb = math.exp(-0.5 * 0.1)
out["jump_factor_1_over_1_minus_lambda"] = 1 / (1 - lamb)
out["jump"] = {}
for sc in "ABC":
    s = op[op.scenario == sc]
    worst = float(s.jump_max_pos.max())
    out["jump"][sc] = dict(mean_abs=float(s.jump_mean_abs.mean()), worst_pos=worst,
                           implied_limsup_V=1e-4 / 0.5 + worst / (1 - lamb),
                           cert_pct_min=float(s.cert_pct.min()), cert_full_pct_min=float(s.cert_full_pct.min()),
                           proj_pct_max=float(s.proj_pct.max()))
summ = pd.read_csv(os.path.join(ROOT, "results_summary.csv")).set_index(["scenario", "controller"])
out["summary_ratios"] = {sc: dict(
    rmse_rel_pct=100 * (summ.loc[(sc, "NeuralOperator"), "rmse"] / summ.loc[(sc, "LQR"), "rmse"] - 1),
    effort_rel_pct=100 * (summ.loc[(sc, "NeuralOperator"), "effort"] / summ.loc[(sc, "LQR"), "effort"] - 1),
    overshoot_ratio_lqr_over_op=summ.loc[(sc, "LQR"), "overshoot"] / summ.loc[(sc, "NeuralOperator"), "overshoot"])
    for sc in "ABC"}
json.dump(out, open(os.path.join(SUB, "results", "derived_numbers.json"), "w"), indent=2)
print(json.dumps(out, indent=1))
