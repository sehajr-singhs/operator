"""Co-train the structured operator across the whole wear range. One controller and
one Lyapunov metric are trained to hold an exponential decrease at every operating
point on the aging trajectory, which is what lets a single certificate follow the
plant as it drifts. Certification itself is done later by CROWN in verify.py, this
only shapes the network so that certificate exists.
"""
import os, sys, json, argparse
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from neural_operator import Operator
from plant import linearized, steady_state, PARAMS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATE_BOX = torch.tensor([15.0, 1.5])       # operating error box [e_omega, e_i]


def build_grid(n_w=19, w_max=0.9):
    ws = np.linspace(0.0, w_max, n_w)
    Amats, Bcol, ctx, ustars = [], None, [], []
    for w in ws:
        A, B, ss = linearized(w)
        Amats.append(A)
        Bcol = B
        ctx.append([w, ss["theta_star"], ss["tau_L"], ss["omega_star"]])
        ustars.append(ss["ustar"])
    A_t = torch.tensor(np.stack(Amats), dtype=torch.float32)       # (G,2,2)
    B_t = torch.tensor(Bcol, dtype=torch.float32).reshape(2)       # (2,)
    c_t = torch.tensor(ctx, dtype=torch.float32)                   # (G,4)
    u_t = torch.tensor(ustars, dtype=torch.float32)                # (G,)
    return A_t, B_t, c_t, u_t, ws


def train(seed=0, steps=6000, alpha_train=6.0, batch=512, lr=2e-3, verbose=True):
    torch.manual_seed(seed); np.random.seed(seed)
    op = Operator(ctx_dim=4)
    A_t, B_t, c_t, u_t, ws = build_grid()
    G = A_t.shape[0]
    umax = PARAMS["u_max"]
    opt = torch.optim.Adam(op.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1800, gamma=0.5)

    hist = []
    for it in range(steps):
        idx = torch.randint(0, G, (batch,))
        A = A_t[idx]                                   # (N,2,2)
        c = c_t[idx]                                   # (N,4)
        ustar = u_t[idx].unsqueeze(-1)                 # (N,1)
        # sample out to 1.9x the nominal box, matched to the region actually
        # certifiable under saturation so training is not fighting an infeasible
        # decrease deep in the saturated regime
        x = (torch.rand(batch, 2) * 2 - 1) * STATE_BOX * 1.9
        x.requires_grad_(True)
        V = op.V(x, c)                                 # (N,1)
        gV = torch.autograd.grad(V.sum(), x, create_graph=True)[0]
        du = op.delta_u(x, c)                          # (N,1)
        # train on the SATURATED closed loop so the operator learns to keep decrease
        # under the real voltage limit as headroom shrinks with wear
        du_sat = torch.clamp(ustar + du, -umax, umax) - ustar
        xdot = torch.bmm(A, x.unsqueeze(-1)).squeeze(-1) + du_sat * B_t   # (N,2)
        vdot = (gV * xdot).sum(-1, keepdim=True)
        dec = torch.relu(vdot + alpha_train * V).mean()
        effort = 1e-4 * (du ** 2).mean()
        loss = dec + effort
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if verbose and (it % 500 == 0 or it == steps - 1):
            frac_bad = (vdot + alpha_train * V > 0).float().mean().item()
            hist.append(dict(step=it, loss=float(loss), dec=float(dec),
                             frac_violating=frac_bad))
            print(f"  step {it}: loss {float(loss):.4f} dec {float(dec):.4f} "
                  f"frac_violating {frac_bad:.4f}")
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    path = os.path.join(ROOT, "results", f"operator_seed{seed}.pt")
    torch.save(op.state_dict(), path)
    return op, hist


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--alpha", type=float, default=15.0)
    a = ap.parse_args()
    op, hist = train(a.seed, a.steps, a.alpha)
    print("trained operator saved for seed", a.seed)
