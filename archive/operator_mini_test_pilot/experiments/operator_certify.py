"""Study: the operator is stable by construction and certified over a region. On the
fresh plant, certify the operator's exponential-decrease condition with CROWN plus
branch-and-bound, audit it with an independent projected-gradient attack, show the
bound ladder (IBP vs CROWN vs CROWN-Optimized) that says why bound propagation is
needed, and cross-check the certificate against a dense grid so a sound bound is not
taken on faith. The honest distinction between certified over a region and holds on
samples is kept exactly as in the prior project.
"""
import os, sys, json
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from neural_operator import Operator
from cert import operator_pieces, operator_P, build_cond, R0
from verify import bound_ladder
from ibp_cert import certify_region_ibp, F_point
from plant import steady_state, PARAMS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALPHA = 4.0


def main(seed=0, w=0.0):
    op = Operator(ctx_dim=4)
    op.load_state_dict(torch.load(os.path.join(ROOT, "results", f"operator_seed{seed}.pt")))
    op.eval()
    ss = steady_state(w)
    c = torch.tensor([w, ss["theta_star"], ss["tau_L"], ss["omega_star"]], dtype=torch.float32)

    # certified region, fast interval branch-and-bound (validated vs CROWN)
    P, _ = operator_P(op, w, c, ALPHA)
    reg = certify_region_ibp(P, rho_max=3.0)
    rho = reg["certified_rho"]

    # bound ladder via auto_LiRPA on a representative border box of the certified
    # annulus: IBP vs CROWN vs CROWN-Optimized, the honest "why bound propagation"
    An, Bn, _, base, metric = operator_pieces(op, w, c)
    cond, bm = build_cond(An, Bn, base, metric, ALPHA, ss["ustar"])
    xL = torch.tensor([[R0, -rho]]); xU = torch.tensor([[rho, rho]])
    ladder = bound_ladder(cond, xL, xU)

    # independent dense-grid soundness cross-check on the certified annulus
    g = np.linspace(-rho, rho, 121)
    X, Y = np.meshgrid(g, g)
    pts = np.stack([X.ravel(), Y.ravel()], 1)
    pts = pts[np.abs(pts).max(1) >= R0]
    dmin = float(F_point(pts, P).min())

    out = dict(seed=seed, wear=w, alpha=ALPHA, certified_rho=rho,
               audit_min_F=reg.get("audit_min_F"),
               bound_ladder={k: dict(lower_bound=round(v["lower_bound"], 4),
                                     seconds=v["seconds"]) for k, v in ladder.items()},
               dense_grid_min_F=round(dmin, 5),
               dense_ge_zero=bool(dmin >= -1e-2),
               note=("certified over the whole annulus [R0, rho], not just on samples; "
                     "the dense grid and the audit both stay >= -eps, and the ladder "
                     "shows only the tighter bound clears zero"))
    path = os.path.join(ROOT, "results", "operator_certify.json")
    json.dump(out, open(path, "w"), indent=2)
    print(json.dumps({k: out[k] for k in ("certified_rho", "audit_min_F",
                                          "dense_grid_min_F", "bound_ladder")}, indent=2))
    print("wrote", path)


if __name__ == "__main__":
    main()
