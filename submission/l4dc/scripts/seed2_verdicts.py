"""Verdict type (violation vs unknown) for the failing 2-state seed 2, at the
smallest annulus the bisection tries (outer radius r0 + tol = 0.25)."""
import os, sys, json
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import torch, sound_bab as sb
sys.path.insert(0, sb.PILOT_SRC)
from neural_operator import Operator
from cert import operator_P
from plant import steady_state
op = Operator(ctx_dim=4)
op.load_state_dict(torch.load(os.path.join(sb.PILOT_SRC, "..", "results", "operator_seed2.pt"))); op.eval()
out = {}
for mode, thr in [("relaxed", 1e-2), ("strict", -1e-2)]:
    for w in [0.0, 0.45, 0.9]:
        ss = steady_state(w)
        c = torch.tensor([w, ss["theta_star"], ss["tau_L"], ss["omega_star"]], dtype=torch.float32)
        P, _ = operator_P(op, w, c, 4.0)
        r = sb.pilot_annulus(P, 0.25, thr=thr)
        out[f"{mode}_w{w}"] = {k: r[k] for k in r if k in ("verdict", "reason", "g_at_ce", "counterexample")}
        print(mode, w, out[f"{mode}_w{w}"], flush=True)
json.dump(out, open(os.path.join(HERE, "..", "results", "seed2_verdicts.json"), "w"), indent=2)

# Dense probe of the same smallest annulus: does a genuine violation exist?
import numpy as np
from ibp_cert import F_point
g = np.linspace(-0.25, 0.25, 1001)
X = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2); X = X[np.abs(X).max(1) >= 0.2]
dense = {}
for w in [0.0, 0.45, 0.9]:
    ss = steady_state(w)
    c = torch.tensor([w, ss["theta_star"], ss["tau_L"], ss["omega_star"]], dtype=torch.float32)
    P, _ = operator_P(op, w, c, 4.0)
    G = -F_point(X, P)
    j = int(np.argmax(G))
    dense[f"w{w}"] = dict(max_G=float(G[j]), at=X[j].tolist(), n_points=int(len(X)),
                          frac_G_gt_strict=float((G > -1e-2).mean()), frac_G_gt_relaxed=float((G > 1e-2).mean()))
    print(w, dense[f"w{w}"], flush=True)
out["dense_grid_annulus_0.2_0.25"] = dense
json.dump(out, open(os.path.join(HERE, "..", "results", "seed2_verdicts.json"), "w"), indent=2)
