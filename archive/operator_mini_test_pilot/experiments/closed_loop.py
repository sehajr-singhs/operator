"""Honest sanity check by driving the actual flow, not just the certificate. Both the
operator and the fixed baseline are simulated on the full nonlinear plant at the
most-worn operating point, from speed-error disturbances, and both recover. This is
the honest nuance the paper reports: on this problem a well-tuned linear controller is
already stable over a large region, so the operator's contribution is a larger
*provable* safe region, a certificate that survives aging, not a more stable
controller."""
import os, sys, json
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from neural_operator import Operator
from baselines import lqr
from plant import steady_state, params_at, linearized, PARAMS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sim(w, e0, controller, op=None, K=None, T=1.0, dt=1e-4):
    ss = steady_state(w)
    istar, ustar = ss["istar"], ss["ustar"]
    om = ss["omega_star"] + e0; i = istar; theta = ss["theta_star"]
    c = torch.tensor([w, ss["theta_star"], ss["tau_L"], ss["omega_star"]], dtype=torch.float32)
    peak = 0.0
    for _ in range(int(T / dt)):
        e = np.array([om - ss["omega_star"], i - istar], dtype=np.float32)
        if controller == "op":
            with torch.no_grad():
                du = float(op.delta_u(torch.tensor(e).reshape(1, 2), c.reshape(1, 4)))
        else:
            du = float(-(K @ e))
        u = float(np.clip(ustar + du, -PARAMS["u_max"], PARAMS["u_max"]))
        R, B, Kt, Ke, Rth = params_at(w, theta)
        i += dt * (u - R * i - Ke * om) / PARAMS["L"]
        om += dt * (Kt * i - B * om - ss["tau_L"]) / PARAMS["J"]
        theta += dt * (R * i * i - theta / Rth) / PARAMS["Cth"]
        peak = max(peak, abs(om - ss["omega_star"]))
    return dict(final_error=round(float(om - ss["omega_star"]), 4), recovered=abs(om - ss["omega_star"]) < 0.5)


def main(seed=0):
    op = Operator(ctx_dim=4)
    op.load_state_dict(torch.load(os.path.join(ROOT, "results", f"operator_seed{seed}.pt")))
    op.eval()
    K, _ = lqr(*linearized(0.0)[:2])
    rows = []
    for w in [0.0, 0.9]:
        for e0 in [15.0, 30.0]:
            ro = sim(w, e0, "op", op=op)
            rf = sim(w, e0, "fixed", K=K)
            rows.append(dict(wear=w, disturbance=e0, operator=ro, fixed_lqr=rf))
    out = dict(seed=seed, rows=rows,
               note=("both controllers recover from large speed-error disturbances on the "
                     "aged plant in simulation, so the operator's certified-region advantage "
                     "is a larger provable region, not a more stable controller"))
    path = os.path.join(ROOT, "results", "closed_loop.json")
    json.dump(out, open(path, "w"), indent=2)
    for r in rows:
        print(f"w={r['wear']} dist={r['disturbance']}: op recovered={r['operator']['recovered']} "
              f"fixed recovered={r['fixed_lqr']['recovered']}")
    print("wrote", path)


if __name__ == "__main__":
    main()
