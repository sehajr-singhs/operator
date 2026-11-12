"""Dense-grid check of the v2 CLF-feasibility condition (exact pointwise slack of the
active quadratic, best input in the rail) on the annulus 0.15 <= |x|_inf <= 2.463 and on
the innermost ring 0.15 <= |x|_inf <= 0.20. A positive maximum slack above -eps is a
genuine counterexample: no admissible input decreases V at that point.
Output: results/v2_dense_check.json. Run from the repository root."""
import os, sys, json
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch
import sound_bab as sb
sys.path.insert(0, sb.PILOT_SRC); sys.path.insert(0, sb.ARCH)
import compound
from compound import Operator, context_features, np2t
from certify import freeze

g = np.linspace(-2.463, 2.463, 801)
X = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
ring = np.abs(X).max(1)
full = X[ring >= 0.15]
gi = np.linspace(-0.2, 0.2, 801); Xi = np.stack(np.meshgrid(gi, gi), -1).reshape(-1, 2)
inner = Xi[np.abs(Xi).max(1) >= 0.15]
out = {"eps": 1e-2, "seeds": {}}
for k in range(5):
    op = Operator(); op.load_state_dict(torch.load(os.path.join(sb.ARCH, f"operator_v2_seed{k}.pt"))); op.eval()
    rows = []
    for w in [0.0, 0.3, 0.6, 0.9, 0.95, 1.0]:
        c = np2t(context_features(w)[0]).reshape(1, 8)
        An, Bn, ss = compound.normalized_dynamics(w); An = An.astype(np.float64); Bn = Bn.astype(np.float64)
        ulo, uhi = -op.u_max - float(ss["ustar"]), op.u_max - float(ss["ustar"])
        F = freeze(op, c)
        s_full = sb.feasible_exact(full, F, An, Bn, op.alpha, ulo, uhi)
        s_in = sb.feasible_exact(inner, F, An, Bn, op.alpha, ulo, uhi)
        j = int(np.argmax(s_in))
        rows.append(dict(wear=w, max_slack_annulus=float(s_full.max()),
                         frac_points_violating_annulus=float((s_full > -1e-2).mean()),
                         max_slack_inner_ring=float(s_in.max()), worst_inner_point=inner[j].tolist()))
    out["seeds"][str(k)] = rows
    print(k, [(r["wear"], round(r["max_slack_annulus"], 3), round(r["frac_points_violating_annulus"], 4)) for r in rows], flush=True)
json.dump(out, open(os.path.join(HERE, "..", "results", "v2_dense_check.json"), "w"), indent=2)
