"""Fast sound certifier for the 2-D closed loop: vectorized interval-arithmetic
branch-and-bound in numpy. Interval arithmetic is a sound over-approximation, so a
box whose interval lower bound on F is >= -eps is genuinely certified, and deep
splitting (cheap in numpy) tightens the bound where a single interval is loose. This
does the same job as the auto_LiRPA CROWN path but fast enough for a full aging sweep
over five seeds, and cert_crosscheck.py checks the two agree on sampled boxes so the
hand-rolled path is validated, not merely trusted (same discipline as the prior
project's analytic-vs-JacobianOP cross-check).

F(x_n) = -( gradV . xdot + alpha V ), with
  V      = x_n^T M x_n,        gradV = 2 M x_n
  xdot   = An x_n + Bn v,      v = clip(u* + base(x_n), +/-u_max) - u*
  base   = lin_gain . x_n  (+ ucorr*tanh(W2 tanh(W0x x_n + b0) + c2) - corr0 for the
           neural operator; the linear baselines have no correction term)
Every op below is a sound interval rule: linear layers split weights by sign, the
monotone tanh and clip map endpoints, and products take the min/max of the four
corner products.
"""
import numpy as np


# ---- vectorized interval ops; each interval is (lo, hi) with shape (...,) ----
def i_linear(xlo, xhi, W, b):
    """y = x @ W.T + b for interval x of shape (N,k); W (m,k), b (m,)."""
    Wp = np.maximum(W, 0.0); Wn = np.minimum(W, 0.0)
    ylo = xlo @ Wp.T + xhi @ Wn.T + b
    yhi = xhi @ Wp.T + xlo @ Wn.T + b
    return ylo, yhi


def i_tanh(xlo, xhi):
    return np.tanh(xlo), np.tanh(xhi)


def i_mul(alo, ahi, blo, bhi):
    """elementwise product of two intervals."""
    p = np.stack([alo * blo, alo * bhi, ahi * blo, ahi * bhi], axis=0)
    return p.min(0), p.max(0)


def F_interval(lo, hi, P):
    """Interval [F_lo, F_hi] over boxes x_n in [lo, hi], both shape (N,2)."""
    M, An, Bn, alpha = P["M"], P["An"], P["Bn"], P["alpha"]
    # V = x^T M x  and gradV = 2 M x
    Mxlo, Mxhi = i_linear(lo, hi, M, np.zeros(2))            # (N,2)
    vlo, vhi = i_mul(lo, hi, Mxlo, Mxhi)                     # elementwise x*(Mx)
    Vlo = vlo.sum(1); Vhi = vhi.sum(1)
    glo, ghi = i_linear(lo, hi, 2.0 * M, np.zeros(2))        # gradV (N,2)
    # base(x)
    blo, bhi = i_linear(lo, hi, P["lin_gain"].reshape(1, 2), np.zeros(1))  # (N,1)
    blo = blo[:, 0]; bhi = bhi[:, 0]
    if P.get("mlp"):
        m = P["mlp"]
        hlo, hhi = i_linear(lo, hi, m["W0x"], m["b0"])       # (N,H)
        hlo, hhi = i_tanh(hlo, hhi)
        zlo, zhi = i_linear(hlo, hhi, m["W2"], m["c2"])      # (N,1)
        zlo, zhi = i_tanh(zlo, zhi)
        clo = m["ucorr"] * zlo[:, 0] - m["corr0"]
        chi = m["ucorr"] * zhi[:, 0] - m["corr0"]
        blo, bhi = blo + clo, bhi + chi
    # v = clip(u*+base, +/-umax) - u*
    if P["saturate"]:
        um = P["u_max"]; us = P["u_star"]
        vlo2 = np.clip(us + blo, -um, um) - us
        vhi2 = np.clip(us + bhi, -um, um) - us
    else:
        vlo2, vhi2 = blo, bhi
    # xdot = An x + Bn v
    axlo, axhi = i_linear(lo, hi, An, np.zeros(2))           # (N,2)
    Bn = Bn.reshape(2)
    bvlo = np.stack([np.minimum(Bn[j] * vlo2, Bn[j] * vhi2) for j in range(2)], 1)
    bvhi = np.stack([np.maximum(Bn[j] * vlo2, Bn[j] * vhi2) for j in range(2)], 1)
    xdlo = axlo + bvlo; xdhi = axhi + bvhi                   # (N,2)
    # vdot = gradV . xdot
    plo, phi = i_mul(glo, ghi, xdlo, xdhi)
    vdlo = plo.sum(1); vdhi = phi.sum(1)
    # F = -(vdot + alpha V)
    Flo = -(vdhi + alpha * Vhi)
    Fhi = -(vdlo + alpha * Vlo)
    return Flo, Fhi


def F_point(x, P):
    """Exact F at points x (N,2), for counterexample checks."""
    lo, hi = F_interval(x, x, P)
    return lo   # lo==hi at a point


def _annulus_seed(rho, r0, cell=0.1):
    """Cover the L-inf annulus [r0, rho] with FIXED-size cells, so a smaller rho seeds
    a subset of a larger rho's cells and the verdict is monotone in rho."""
    k = int(np.ceil(rho / cell))
    edges = np.arange(-k, k + 1) * cell
    lo_list, hi_list = [], []
    for a in range(len(edges) - 1):
        for b in range(len(edges) - 1):
            xl = np.array([edges[a], edges[b]]); xu = np.array([edges[a + 1], edges[b + 1]])
            # clip to the outer box [-rho, rho]
            xl = np.maximum(xl, -rho); xu = np.minimum(xu, rho)
            if (xu <= xl).any():
                continue
            # drop cells fully inside the excluded inner square [-r0, r0]
            if xl[0] >= -r0 and xu[0] <= r0 and xl[1] >= -r0 and xu[1] <= r0:
                continue
            lo_list.append(xl); hi_list.append(xu)
    return np.array(lo_list), np.array(hi_list)


def certify_annulus_ibp(P, rho, r0=0.2, eps=1e-2, min_w=2e-3, max_boxes=400000):
    """Sound interval BaB over the annulus [r0, rho]. Returns dict verdict."""
    lo, hi = _annulus_seed(rho, r0)
    n_eval = 0
    while len(lo):
        Flo, Fhi = F_interval(lo, hi, P); n_eval += len(lo)
        ok = Flo >= -eps
        lo, hi = lo[~ok], hi[~ok]
        if len(lo) == 0:
            return dict(verdict="verified", boxes=n_eval)
        w = hi - lo
        wide = w.max(1) > min_w
        if not wide.any():
            # tiny unresolved boxes: probe centers for a genuine counterexample
            ctr = 0.5 * (lo + hi)
            Fc = F_point(ctr, P)
            if (Fc < -eps).any():
                j = int(np.argmin(Fc))
                return dict(verdict="violation", boxes=n_eval,
                            counterexample=ctr[j].tolist(), F_at_ce=float(Fc[j]))
            return dict(verdict="unknown", boxes=n_eval, reason="loose_bound")
        # split wide boxes on their longest dimension
        lo, hi = lo[wide], hi[wide]
        dim = np.argmax(hi - lo, 1)
        mid = 0.5 * (lo[np.arange(len(lo)), dim] + hi[np.arange(len(lo)), dim])
        lo2, hi2 = lo.copy(), hi.copy()
        hiA = hi.copy(); hiA[np.arange(len(lo)), dim] = mid
        loB = lo.copy(); loB[np.arange(len(lo)), dim] = mid
        lo = np.concatenate([lo, loB]); hi = np.concatenate([hiA, hi2])
        if len(lo) > max_boxes:
            return dict(verdict="unknown", boxes=n_eval, reason="max_boxes")
    return dict(verdict="verified", boxes=n_eval)


def certify_region_ibp(P, r0=0.2, rho_max=2.0, eps=1e-2, tol=0.05):
    """Largest certifiable annulus outer radius by bisection. Fast, so fine tol."""
    if certify_annulus_ibp(P, r0 + tol, r0, eps)["verdict"] != "verified":
        return dict(certified_rho=0.0)
    lob, hib, best = r0, rho_max, r0 + tol
    while hib - lob > tol:
        mid = 0.5 * (lob + hib)
        if certify_annulus_ibp(P, mid, r0, eps)["verdict"] == "verified":
            best = mid; lob = mid
        else:
            hib = mid
    # PGD-style audit: random dense probe of the certified annulus for F < -eps
    g = np.random.default_rng(0).uniform(-best, best, size=(20000, 2))
    g = g[np.abs(g).max(1) >= r0]
    audit = float(F_point(g, P).min())
    return dict(certified_rho=round(best, 3), audit_min_F=round(audit, 5))
