"""Certification in normalized state coordinates x_n = D^{-1} x, D = diag(box), so
the verifier sees O(1) variables on a stiff electromechanical plant and CROWN stays
tight. The certified property is identical to the physical one, Vdot <= -alpha V is a
coordinate-free scalar rate. Two readouts:

  certify_rate(...)   largest exponential rate alpha certifiable on a fixed box
  certify_region(...) largest box radius rho certifiable at a fixed alpha, the safe
                      operating region under input saturation

Both use the same DecreaseCondition + CROWN + branch-and-bound and a PGD audit, and
both distinguish a genuine violation from verifier incompleteness.
"""
import os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plant import linearized, PARAMS
from graphs import DecreaseCondition, LinearController, SaturatedController, QuadMetric
from neural_operator import FrozenController, FrozenMetric, STATE_SCALE
from verify import certify_box, audit_verified
from scipy.linalg import solve_lyapunov

D = np.diag([float(STATE_SCALE[0]), float(STATE_SCALE[1])])
Dinv = np.linalg.inv(D)
EPS = 1e-2
RHO_GRID = [0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0]


def baseline_P(w, K, alpha, saturate=True):
    """numpy param dict for the fast interval certifier, linear baseline."""
    An, Bn, ss = norm_plant(w)
    Kn = (np.asarray(K).reshape(1, 2) @ D).ravel()          # voltage = -Kn . x_n
    An_cl = An - Bn @ Kn.reshape(1, 2)
    Pn = solve_lyapunov(An_cl.T, -np.eye(2))
    return dict(M=Pn, An=An, Bn=Bn.reshape(2), alpha=alpha, lin_gain=-Kn,
                saturate=saturate, u_star=float(ss["ustar"]), u_max=PARAMS["u_max"], mlp=None), ss


def operator_P(op, w, c, alpha, saturate=True):
    """numpy param dict for the fast interval certifier, neural operator."""
    from neural_operator import U_CORR
    An, Bn, ss = norm_plant(w)
    fm = FrozenMetric(op, c); fc = FrozenController(op, c)
    M = fm.M.detach().numpy()
    lin_gain = -(float(fc.gsched) * fc.kvec.detach().numpy())   # core voltage = lin_gain . x_n
    mlp = dict(W0x=fc.W0x.detach().numpy(), b0=fc.b0.detach().numpy(),
               W2=fc.W2.detach().numpy(), c2=fc.c2.detach().numpy(),
               ucorr=U_CORR, corr0=float(fc.corr0))
    return dict(M=M, An=An, Bn=Bn.reshape(2), alpha=alpha, lin_gain=lin_gain,
                saturate=saturate, u_star=float(ss["ustar"]), u_max=PARAMS["u_max"], mlp=mlp), ss


def operator_P_matched(op, w, c, alpha, saturate=True):
    """Like operator_P, but the Lyapunov metric M is the matched quadratic from the
    operator's closed-loop linearization, M solving A_cl^T M + M A_cl = -I, instead of
    the freely-learned metric. A certificate is valid for any positive-definite V with
    Vdot <= -alpha V, so we are free to pick the best-conditioned V for the trained
    controller, which makes the certified region reflect the controller rather than an
    incidental metric shape. The neural correction still supplies the nonlinear,
    saturation-aware behavior the linear baselines cannot."""
    import torch as _t
    An, Bn, ss = norm_plant(w)
    fc = FrozenController(op, c)
    x0 = _t.zeros(1, 2, requires_grad=True)
    du = fc(x0)
    J = _t.autograd.grad(du.sum(), x0)[0].detach().numpy().reshape(1, 2)  # d(delta_u)/d x_n at 0
    A_cl = An - Bn.reshape(2, 1) @ J
    if np.max(np.linalg.eigvals(A_cl).real) >= -1e-6:
        M = np.eye(2)                       # not Hurwitz: fall back, verifier will reject
    else:
        M = solve_lyapunov(A_cl.T, -np.eye(2))
    P, _ = operator_P(op, w, c, alpha, saturate)
    P["M"] = M
    return P, ss


def norm_plant(w):
    A, B, ss = linearized(w)
    An = Dinv @ A @ D
    Bn = Dinv @ B
    return An, Bn, ss


def baseline_pieces(w, K):
    """Normalized dynamics, a normalized linear controller (voltage = -(K D) x_n),
    and the quadratic Lyapunov metric P_n of the fresh-style closed loop at w."""
    An, Bn, ss = norm_plant(w)
    Kn = (np.asarray(K).reshape(1, 2) @ D)                 # voltage from x_n
    An_cl = An - Bn @ Kn
    Pn = solve_lyapunov(An_cl.T, -np.eye(2))
    base = LinearController(Kn)                            # -(Kn) x_n
    metric = QuadMetric(Pn)
    return An, Bn, ss, base, metric, Pn, An_cl


def operator_pieces(op, w, c):
    An, Bn, ss = norm_plant(w)
    base = FrozenController(op, c)
    metric = FrozenMetric(op, c)
    return An, Bn, ss, base, metric


R0 = 0.2   # inner radius of the certified annulus, excludes the equilibrium so F is
           # bounded away from its structural zero at the origin and CROWN stays fast


def _annulus_boxes(rho, r0=R0):
    """Cover the L-inf annulus r0 <= |x_n|_inf <= rho with four border rectangles."""
    return [
        ((-rho, -rho), (-r0, rho)),   # left
        ((r0, -rho), (rho, rho)),     # right
        ((-r0, -rho), (r0, -r0)),     # bottom strip
        ((-r0, r0), (r0, rho)),       # top strip
    ]


from auto_LiRPA import BoundedModule


def build_cond(An, Bn, base, metric, alpha, u_star, saturate=True):
    """Build the DecreaseCondition and its BoundedModule once, so the graph is traced
    a single time and reused across every annulus box and bisection step."""
    ctrl = SaturatedController(base, u_star, PARAMS["u_max"]) if saturate else base
    cond = DecreaseCondition(An, Bn, ctrl, metric, alpha)
    bm = BoundedModule(cond, torch.tensor([[0.5, 0.5]]), verbose=False)
    return cond, bm


def _certify_annulus(cond, bm, rho, eps=EPS, method="CROWN", tb=8, audit=False, min_width=0.05):
    """Certify the exponential decrease on the annulus [R0, rho], reusing bm. Verified
    only if all four border boxes verify."""
    worst_audit = float("inf")
    total_sub = 0
    for (lo, hi) in _annulus_boxes(rho):
        xL = torch.tensor([list(lo)]); xU = torch.tensor([list(hi)])
        res = certify_box(cond, xL, xU, eps=eps, method=method, min_width=min_width,
                          time_budget=tb, seed=0, ce_restarts=2, ce_iters=50, bm=bm)
        total_sub += res.get("subdomains", 0)
        if res["verdict"] != "verified":
            res["subdomains"] = total_sub
            return res
        if audit:
            worst_audit = min(worst_audit, float(audit_verified(cond, xL, xU, eps=eps, seed=7)))
    return dict(verdict="verified", certified=True, subdomains=total_sub,
                audit_min_F=(round(worst_audit, 5) if audit else None), method=method)


def certify_region(An, Bn, base, metric, alpha, u_star, saturate=True,
                   rho_max=2.0, eps=EPS, tol=0.1, tb=5, method="CROWN", min_width=0.05):
    """Largest certifiable annulus outer radius rho in [R0, rho_max], by bisection.
    A radius counts as certified only if the whole annulus [R0, rho] verifies. The
    condition graph is built once and reused."""
    cond, bm = build_cond(An, Bn, base, metric, alpha, u_star, saturate)
    lo, hi = R0, rho_max
    r0 = _certify_annulus(cond, bm, R0 + tol, eps=eps, tb=tb, method=method, min_width=min_width)
    if r0["verdict"] != "verified":
        return dict(certified_rho=0.0, alpha=alpha, saturate=saturate, detail=r0)
    best = R0 + tol
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        res = _certify_annulus(cond, bm, mid, eps=eps, tb=tb, method=method, min_width=min_width)
        if res["verdict"] == "verified":
            best = mid; lo = mid
        else:
            hi = mid
    final = _certify_annulus(cond, bm, best, eps=eps, tb=tb, audit=True, method=method, min_width=min_width)
    return dict(certified_rho=round(best, 3), alpha=alpha, saturate=saturate,
                audit_min_F=final.get("audit_min_F"), subdomains=final.get("subdomains"))


def certify_rate(An, Bn, base, metric, u_star, rho, saturate=True,
                 alpha_grid=(0.5, 1, 2, 4, 8, 16, 32, 64, 128), eps=EPS, tb=5):
    """Largest alpha in alpha_grid that certifies over the fixed annulus [R0, rho]."""
    certified = 0.0
    for a in alpha_grid:
        cond, bm = build_cond(An, Bn, base, metric, a, u_star, saturate)
        res = _certify_annulus(cond, bm, rho, eps=eps, tb=tb)
        if res["verdict"] == "verified":
            certified = a
        else:
            break
    return certified
