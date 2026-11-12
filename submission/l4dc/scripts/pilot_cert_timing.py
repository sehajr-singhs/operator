"""Re-run the 2-state pilot certification sweep (5 seeds x 7 wear levels,
operator + fixed LQR + gain-scheduled LQR) with wall-clock timing, without
overwriting the archived results. Checks that the certified radii reproduce
the archived JSONs and records how long the sound interval BaB takes.
Run from the repository root:  python submission/l4dc/scripts/pilot_cert_timing.py
"""
import os, sys, json, time
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
PILOT = os.path.join(ROOT, "archive", "operator_mini_test_pilot")
sys.path.insert(0, os.path.join(PILOT, "src"))
import numpy as np, torch
from neural_operator import Operator
from cert import baseline_P, operator_P
from ibp_cert import certify_region_ibp
from baselines import lqr
from plant import linearized, steady_state

ALPHA, RHO_MAX = 4.0, 3.0
WEARS = [0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9]


def main():
    torch.set_num_threads(1)
    K0, _ = lqr(*linearized(0.0)[:2])
    out = {"alpha": ALPHA, "rho_max": RHO_MAX, "wears": WEARS, "seeds": {}, "match_archived": True}
    t_op = 0.0; n_op = 0
    for seed in range(5):
        op = Operator(ctx_dim=4)
        op.load_state_dict(torch.load(os.path.join(PILOT, "results", f"operator_seed{seed}.pt")))
        op.eval()
        arch = json.load(open(os.path.join(PILOT, "results", f"operator_across_aging_seed{seed}.json")))
        rows = []
        for w, ar in zip(WEARS, arch["rows"]):
            ss = steady_state(w)
            c = torch.tensor([w, ss["theta_star"], ss["tau_L"], ss["omega_star"]], dtype=torch.float32)
            Po, _ = operator_P(op, w, c, ALPHA)
            t0 = time.perf_counter(); ro = certify_region_ibp(Po, rho_max=RHO_MAX); dt = time.perf_counter() - t0
            t_op += dt; n_op += 1
            Pf, _ = baseline_P(w, K0, ALPHA); rf = certify_region_ibp(Pf, rho_max=RHO_MAX)
            Kg, _ = lqr(*linearized(w)[:2]); Pg, _ = baseline_P(w, Kg, ALPHA); rg = certify_region_ibp(Pg, rho_max=RHO_MAX)
            row = dict(wear=w, operator_rho=ro["certified_rho"], fixed_lqr_rho=rf["certified_rho"],
                       gs_lqr_rho=rg["certified_rho"], operator_seconds=round(dt, 4))
            same = (row["operator_rho"] == ar["operator_rho"] and row["fixed_lqr_rho"] == ar["fixed_lqr_rho"]
                    and row["gs_lqr_rho"] == ar["gs_lqr_rho"])
            row["matches_archived"] = bool(same); out["match_archived"] &= bool(same)
            rows.append(row); print(seed, row, flush=True)
        out["seeds"][str(seed)] = rows
    out["operator_bisection_total_seconds"] = round(t_op, 3)
    out["operator_bisection_mean_seconds"] = round(t_op / n_op, 4)
    out["n_operator_bisections"] = n_op
    path = os.path.join(ROOT, "submission", "l4dc", "results", "pilot_cert_timing.json")
    json.dump(out, open(path, "w"), indent=2); print("wrote", path)


if __name__ == "__main__":
    main()
