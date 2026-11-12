"""Switched (v2) operator: per-seed CLF-feasibility radius across wear, and how much
of the switching machinery the trained networks actually use.

For each of the 5 committed v2 seeds and wear w in {0, 0.3, 0.6, 0.9, 1.0}:
  * certified_rho_clf  (sound interval BaB, search ceiling rho_max = 2.5, tol 0.05)
  * hyperplane cell id of the context (which polytope of the switching field)
  * fraction of a 201x201 grid of the normalized state box [-2.5, 2.5]^2 on which
    each of the K = 4 quadratics is the active (max) one.
No training; loads arch/operator_v2_seed{k}.pt. Run from the repository root.
"""
import os, sys, json, time
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
ARCH = os.path.join(ROOT, "arch")
sys.path.insert(0, os.path.join(ROOT, "archive", "operator_mini_test_pilot", "src"))  # plant.py, ibp_cert.py
sys.path.insert(0, ARCH)
import numpy as np, torch
from compound import Operator, context_features, np2t
from certify import certified_rho_clf

WEARS = [0.0, 0.3, 0.6, 0.9, 1.0]


def main():
    torch.set_num_threads(1)
    g = np.linspace(-2.5, 2.5, 201)
    X = torch.tensor(np.stack(np.meshgrid(g, g), -1).reshape(-1, 2), dtype=torch.float32)
    out = {"wears": WEARS, "rho_max_search_ceiling": 2.5, "seeds": {}}
    for k in range(5):
        op = Operator(); op.load_state_dict(torch.load(os.path.join(ARCH, f"operator_v2_seed{k}.pt"))); op.eval()
        rows = []
        for w in WEARS:
            c = np2t(context_features(w)[0]).reshape(1, 8)
            t0 = time.perf_counter(); rho = certified_rho_clf(op, c); dt = time.perf_counter() - t0
            with torch.no_grad():
                cell = int(op.switch.code(op.latent(c)).item())
                Ps = op.lyap.Ps(c).squeeze(0)                      # (K,2,2)
                q = torch.einsum("ni,kij,nj->nk", X, Ps, X)        # (N,K)
                act = torch.bincount(q.argmax(1), minlength=Ps.shape[0]).double() / X.shape[0]
            rows.append(dict(wear=w, certified_rho_clf=rho, seconds=round(dt, 3), cell_id=cell,
                             active_quad_fraction=[round(float(a), 4) for a in act]))
            print(k, rows[-1], flush=True)
        cells = sorted({r["cell_id"] for r in rows})
        out["seeds"][str(k)] = dict(rows=rows, distinct_cells_over_wear=cells,
                                    n_distinct_cells=len(cells))
    path = os.path.join(ROOT, "submission", "l4dc", "results", "v2_switching_usage.json")
    json.dump(out, open(path, "w"), indent=2); print("wrote", path)


if __name__ == "__main__":
    main()
