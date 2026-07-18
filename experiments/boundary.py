"""Study: where it breaks. A method that shows its own edge is more credible than one
presented without it. Two sweeps on the operator, each reporting whether a failure is a
genuine violation (a counterexample exists) or verifier incompleteness (the interval
bound stayed loose), never conflating the two:

  1. how large an exponential rate alpha can be certified on a fixed region
  2. how far past the trained wear range [0, 0.9] the certificate survives
"""
import os, sys, json
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from neural_operator import Operator
from cert import operator_P
from ibp_cert import certify_annulus_ibp
from plant import steady_state

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def verdict_at(op, w, alpha, rho):
    ss = steady_state(w)
    c = torch.tensor([w, ss["theta_star"], ss["tau_L"], ss["omega_star"]], dtype=torch.float32)
    P, _ = operator_P(op, w, c, alpha)
    return certify_annulus_ibp(P, rho)


def main(seed=0):
    op = Operator(ctx_dim=4)
    op.load_state_dict(torch.load(os.path.join(ROOT, "results", f"operator_seed{seed}.pt")))
    op.eval()

    rate_rho = 1.5
    alpha_rungs = []; max_alpha = 0.0
    for a in [2, 4, 8, 16, 24, 32, 48, 64]:
        res = verdict_at(op, 0.0, a, rate_rho)
        alpha_rungs.append(dict(alpha=a, verdict=res["verdict"], reason=res.get("reason")))
        if res["verdict"] == "verified":
            max_alpha = a
        else:
            break

    wear_rungs = []
    for w in [0.9, 1.0, 1.1, 1.3, 1.5]:
        res = verdict_at(op, w, 4.0, 1.5)
        wear_rungs.append(dict(wear=w, verdict=res["verdict"], reason=res.get("reason"),
                               F_at_ce=res.get("F_at_ce")))

    out = dict(seed=seed,
               rate_boundary=dict(region_rho=rate_rho, max_certified_alpha=max_alpha, rungs=alpha_rungs),
               wear_boundary=dict(trained_w_max=0.9, region_rho=1.5, rungs=wear_rungs))
    path = os.path.join(ROOT, "results", "boundary.json")
    json.dump(out, open(path, "w"), indent=2)
    print(json.dumps(out, indent=2))
    print("wrote", path)


if __name__ == "__main__":
    main()
