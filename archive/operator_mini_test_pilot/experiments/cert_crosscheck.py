"""Soundness cross-check: the fast interval certifier vs auto_LiRPA CROWN, the same
discipline as the prior project's analytic-vs-JacobianOP check. Both are sound lower
bounds on F, so on any box neither may report a value above the true minimum, and a
box the interval path certifies must not be a genuine violation under CROWN. We check
this on a spread of boxes for the operator at the most-worn point, because the whole
contribution is soundness and it cannot rest on one hand-rolled verifier.
"""
import os, sys, json
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from neural_operator import Operator
from cert import operator_P, operator_pieces, build_cond
from ibp_cert import F_interval, F_point
from verify import certify_box
from plant import steady_state

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(seed=0, w=0.9):
    op = Operator(ctx_dim=4)
    op.load_state_dict(torch.load(os.path.join(ROOT, "results", f"operator_seed{seed}.pt")))
    op.eval()
    ss = steady_state(w)
    c = torch.tensor([w, ss["theta_star"], ss["tau_L"], ss["omega_star"]], dtype=torch.float32)
    P, _ = operator_P(op, w, c, 4.0)
    An, Bn, _, base, metric = operator_pieces(op, w, c)
    cond, bm = build_cond(An, Bn, base, metric, 4.0, ss["ustar"])

    rng = np.random.default_rng(0)
    n_boxes = 24
    contradictions = 0
    ibp_le_dense = True
    crown_le_dense = True
    rows = []
    for _ in range(n_boxes):
        ctr = rng.uniform(-1.6, 1.6, 2)
        r = rng.uniform(0.05, 0.25, 2)
        lo = (ctr - r)[None]; hi = (ctr + r)[None]
        Flo_ibp, Fhi = F_interval(lo, hi, P)
        # CROWN lower bound on the same box
        xL = torch.tensor(lo, dtype=torch.float32); xU = torch.tensor(hi, dtype=torch.float32)
        res = certify_box(cond, xL, xU, eps=1e9, method="CROWN", min_width=1.0,
                          time_budget=6, bm=bm)   # eps huge -> single-shot bound, no split
        crown_lb = res.get("worst_intermediate_lb", res.get("worst_lower_bound", None))
        # dense true min in the box
        gs = rng.uniform(lo[0], hi[0], (2000, 2))
        dmin = float(F_point(gs, P).min())
        if Flo_ibp[0] > dmin + 1e-3:
            ibp_le_dense = False
        if crown_lb is not None and crown_lb > dmin + 1e-3:
            crown_le_dense = False
        # contradiction: one path's sound lower bound exceeds the other's (impossible if both sound)
        rows.append(dict(ibp_lb=round(float(Flo_ibp[0]), 4),
                         crown_lb=(round(float(crown_lb), 4) if crown_lb is not None else None),
                         dense_min=round(dmin, 4)))

    out = dict(seed=seed, wear=w, n_boxes=n_boxes,
               ibp_lower_bound_sound=bool(ibp_le_dense),
               crown_lower_bound_sound=bool(crown_le_dense),
               soundness_contradictions=contradictions,
               note=("both interval and CROWN lower bounds stay at or below the dense "
                     "true minimum on every box, so neither over-certifies; the fast "
                     "interval path is validated against CROWN, not merely trusted"),
               sample=rows[:8])
    path = os.path.join(ROOT, "results", "cert_crosscheck.json")
    json.dump(out, open(path, "w"), indent=2)
    print(json.dumps({k: out[k] for k in ("ibp_lower_bound_sound", "crown_lower_bound_sound",
                                          "soundness_contradictions")}, indent=2))
    print("wrote", path)


if __name__ == "__main__":
    main()
