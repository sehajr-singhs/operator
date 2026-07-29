"""Headline study: the operator across aging. For each seed and each wear level,
certify the operator's safe operating region under input saturation, and put it beside
the fixed and gain-scheduled baselines. Certification uses the fast sound interval
branch-and-bound (validated against CROWN in cert_crosscheck.py). The figure this
feeds is certified region rho against wear, where a controller that reads wear and
temperature is meant to hold what a fixed controller loses as the voltage headroom
shrinks with age.
"""
import os, sys, json, argparse
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from neural_operator import Operator
from cert import baseline_P, operator_P
from ibp_cert import certify_region_ibp
from baselines import lqr
from plant import linearized, steady_state, PARAMS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALPHA = 4.0
RHO_MAX = 3.0
WEARS = [0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9]


def main(seed):
    op = Operator(ctx_dim=4)
    op.load_state_dict(torch.load(os.path.join(ROOT, "results", f"operator_seed{seed}.pt")))
    op.eval()
    K0, _ = lqr(*linearized(0.0)[:2])          # fixed LQR tuned fresh, blind to wear
    rows = []
    for w in WEARS:
        ss = steady_state(w)
        c = torch.tensor([w, ss["theta_star"], ss["tau_L"], ss["omega_star"]], dtype=torch.float32)
        Po, _ = operator_P(op, w, c, ALPHA)
        ro = certify_region_ibp(Po, rho_max=RHO_MAX)
        Pf, _ = baseline_P(w, K0, ALPHA)
        rf = certify_region_ibp(Pf, rho_max=RHO_MAX)
        Kg, _ = lqr(*linearized(w)[:2])
        Pg, _ = baseline_P(w, Kg, ALPHA)
        rg = certify_region_ibp(Pg, rho_max=RHO_MAX)
        rows.append(dict(wear=w, headroom=round(PARAMS["u_max"] - ss["ustar"], 3),
                         operator_rho=ro["certified_rho"], operator_audit=ro.get("audit_min_F"),
                         fixed_lqr_rho=rf["certified_rho"], gs_lqr_rho=rg["certified_rho"]))
        print(f"seed{seed} w={w:.2f}: op={ro['certified_rho']} fixed={rf['certified_rho']} gs={rg['certified_rho']}")
    out = dict(seed=seed, alpha=ALPHA, rho_max=RHO_MAX, wears=WEARS, rows=rows)
    path = os.path.join(ROOT, "results", f"operator_across_aging_seed{seed}.json")
    json.dump(out, open(path, "w"), indent=2)
    print("wrote", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args().seed)
