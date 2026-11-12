"""Corrected interval branch-and-bound drivers.

The original drivers (archive/.../src/ibp_cert.py::certify_annulus_ibp and
arch/certify.py::certify_clf_box / certify_box) keep only the boxes wider than
min_w when they split:   lo, hi = lo[wide], hi[wide]
so an UNRESOLVED box that has already reached the minimum width is silently
discarded whenever some other box is still wide. The verdict can then read
"verified" although part of the annulus was never certified. Example: the
gain-scheduled LQR at w = 0.9 was reported certified to rho = 1.731 while the
point x_n = (-1.7301, -0.6514) inside that annulus has F = -0.031 < -eps.

The drivers below are identical except that an unresolved box at minimum width
ends the search: its centre is probed, giving "violation" if F < -eps there and
"unknown" otherwise. Nothing is ever dropped, so "verified" means every box of
the cover was certified. The interval bounds themselves (F_interval,
_feasible_interval) are reused unchanged.
"""
import os, sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
PILOT_SRC = os.path.join(ROOT, "archive", "operator_mini_test_pilot", "src")
ARCH = os.path.join(ROOT, "arch")


def _split(lo, hi):
    dim = np.argmax(hi - lo, 1); idx = np.arange(len(lo))
    mid = 0.5 * (lo[idx, dim] + hi[idx, dim])
    hiA = hi.copy(); hiA[idx, dim] = mid
    loB = lo.copy(); loB[idx, dim] = mid
    return np.concatenate([lo, loB]), np.concatenate([hiA, hi])


def bab(lo, hi, upper_violation, point_violation, thr, min_w, max_boxes):
    """Generic sound BaB. upper_violation(lo,hi) returns, per box, a sound UPPER bound
    on g(x); a box is certified when that bound is <= thr. point_violation(x) returns g
    at points; a centre with g > thr is a genuine counterexample to the checked
    condition g <= thr."""
    n_eval = 0
    while len(lo):
        g = upper_violation(lo, hi); n_eval += len(lo)
        keep = g > thr
        lo, hi = lo[keep], hi[keep]
        if len(lo) == 0:
            return dict(verdict="verified", boxes=n_eval)
        narrow = (hi - lo).max(1) <= min_w
        if narrow.any():
            ctr = 0.5 * (lo[narrow] + hi[narrow])
            gc = point_violation(ctr)
            if gc.max() > thr:
                j = int(np.argmax(gc))
                return dict(verdict="violation", boxes=n_eval, counterexample=ctr[j].tolist(),
                            g_at_ce=float(gc[j]))
            return dict(verdict="unknown", boxes=n_eval, reason="loose_bound")
        lo, hi = _split(lo, hi)
        if len(lo) > max_boxes:
            return dict(verdict="unknown", boxes=n_eval, reason="max_boxes")
    return dict(verdict="verified", boxes=n_eval)


def bisect(check, r_lo, r_hi, tol):
    if not check(r_lo + tol):
        return 0.0
    lob, hib, best = r_lo, r_hi, r_lo + tol
    while hib - lob > tol:
        mid = 0.5 * (lob + hib)
        if check(mid):
            best = mid; lob = mid
        else:
            hib = mid
    return round(best, 3)


# ---------------- pilot (2-state, single quadratic) ----------------
def pilot_region(P, r0=0.2, rho_max=3.0, thr=1e-2, tol=0.05, min_w=2e-3, max_boxes=400000):
    """thr = +1e-2 reproduces the archived semantics (F >= -1e-2, i.e. Vdot <= -alpha V + 1e-2);
    thr = -1e-2 is the strict condition Vdot <= -alpha V - 1e-2."""
    if PILOT_SRC not in sys.path:
        sys.path.insert(0, PILOT_SRC)
    from ibp_cert import F_interval, F_point, _annulus_seed
    up = lambda lo, hi: -F_interval(lo, hi, P)[0]          # violation = -F, upper bound = -Flo
    pt = lambda x: -F_point(x, P)
    def check(rho):
        lo, hi = _annulus_seed(rho, r0)
        return bab(lo, hi, up, pt, thr, min_w, max_boxes)["verdict"] == "verified"
    rho = bisect(check, r0, rho_max, tol)
    out = dict(certified_rho=rho)
    if rho > 0:
        g = np.random.default_rng(0).uniform(-rho, rho, size=(20000, 2))
        g = g[np.abs(g).max(1) >= r0]
        out["audit_min_F"] = round(float(F_point(g, P).min()), 5)
    return out


def pilot_annulus(P, rho, r0=0.2, thr=1e-2, min_w=2e-3, max_boxes=400000):
    if PILOT_SRC not in sys.path:
        sys.path.insert(0, PILOT_SRC)
    from ibp_cert import F_interval, F_point, _annulus_seed
    lo, hi = _annulus_seed(rho, r0)
    return bab(lo, hi, lambda a, b: -F_interval(a, b, P)[0], lambda x: -F_point(x, P),
               thr, min_w, max_boxes)


# ---------------- v2 (switched, CLF feasibility) ----------------
def v2_rho_clf(op, c, r0=0.15, rho_max=2.5, eps=1e-2, tol=0.05, min_w=2e-3, max_boxes=300000):
    for p in (PILOT_SRC, ARCH):
        if p not in sys.path:
            sys.path.insert(0, p)
    import compound
    from certify import freeze, _feasible_interval, _seed
    An, Bn, ss = compound.normalized_dynamics(float(c[0, 0]))
    An = An.astype(np.float64); Bn = Bn.astype(np.float64)
    u_lo = -op.u_max - float(ss["ustar"]); u_hi = op.u_max - float(ss["ustar"])
    F = freeze(op, c)
    up = lambda lo, hi: _feasible_interval(lo, hi, F, An, Bn, op.alpha, u_lo, u_hi)
    pt = lambda x: _feasible_interval(x, x, F, An, Bn, op.alpha, u_lo, u_hi)
    def check(rho):
        lo, hi = _seed(rho, r0)
        return bab(lo, hi, up, pt, -eps, min_w, max_boxes)["verdict"] == "verified"
    return bisect(check, r0, rho_max, tol)


# ---------------- enclosure fix for the CLF-feasibility bound ----------------
def _min_gu_upper(gl, gh, u_lo, u_hi):
    """Sound UPPER bound of m(g) = min(g*u_lo, g*u_hi) over g in [gl, gh], u_lo < 0 < u_hi.
    m is concave in g with maximum m(0) = 0, so it is NOT monotone: the upper bound is 0
    when the interval contains 0, else m at the endpoint nearest 0. The original code used
    the smallest corner product, which is a LOWER bound and therefore unsound here."""
    m = lambda g: np.minimum(g * u_lo, g * u_hi)
    return np.where((gl <= 0) & (gh >= 0), 0.0, np.where(gl > 0, m(gl), m(gh)))


def feasible_upper_corrected(lo, hi, F, An, Bn, alpha, u_lo, u_hi):
    """arch/certify.py::_feasible_interval with the min-term enclosure corrected."""
    from certify import i_linear, i_mul
    An = An.reshape(2, 2); Bn = Bn.reshape(2)
    N = lo.shape[0]; K = len(F["Ps"])
    Vlo = np.empty((N, K)); Vhi = np.empty((N, K)); best = np.empty((N, K))
    for k, P in enumerate(F["Ps"]):
        glo, ghi = i_linear(lo, hi, 2.0 * P, np.zeros(2))
        Axl, Axh = i_linear(lo, hi, An, np.zeros(2))
        p_lo, p_hi = i_mul(glo, ghi, Axl, Axh)
        Mxl, Mxh = i_linear(lo, hi, P, np.zeros(2))
        q_lo, q_hi = i_mul(lo, hi, Mxl, Mxh)
        Vlo[:, k] = q_lo.sum(1); Vhi[:, k] = q_hi.sum(1)
        base_hi = p_hi.sum(1) + alpha * q_hi.sum(1)
        a = (2.0 * P @ Bn).reshape(1, 2)
        gl, gh = i_linear(lo, hi, a, np.zeros(1)); gl, gh = gl[:, 0], gh[:, 0]
        best[:, k] = base_hi + _min_gu_upper(gl, gh, u_lo, u_hi)
    possible = Vhi >= Vlo.max(1, keepdims=True) - 1e-12
    return np.where(possible, best, -np.inf).max(1)


def feasible_exact(X, F, An, Bn, alpha, u_lo, u_hi):
    """Exact CLF slack at points for the active (argmax) quadratic(s): base + min_u g u."""
    An = An.reshape(2, 2); Bn = Bn.reshape(2)
    vals, slack = [], []
    for P in F["Ps"]:
        V = np.einsum("ni,ij,nj->n", X, P, X)
        base = np.einsum("ni,ni->n", 2 * X @ P, X @ An.T) + alpha * V
        g = (2 * X @ P) @ Bn
        vals.append(V); slack.append(base + np.minimum(g * u_lo, g * u_hi))
    vals = np.stack(vals, 1); slack = np.stack(slack, 1)
    act = vals >= vals.max(1, keepdims=True) - 1e-12
    return np.where(act, slack, -np.inf).max(1)


def v2_rho_clf_corrected(op, c, r0=0.15, rho_max=2.5, eps=1e-2, tol=0.05, min_w=2e-3, max_boxes=300000):
    for p in (PILOT_SRC, ARCH):
        if p not in sys.path:
            sys.path.insert(0, p)
    import compound
    from certify import freeze, _seed
    An, Bn, ss = compound.normalized_dynamics(float(c[0, 0]))
    An = An.astype(np.float64); Bn = Bn.astype(np.float64)
    u_lo = -op.u_max - float(ss["ustar"]); u_hi = op.u_max - float(ss["ustar"])
    F = freeze(op, c)
    up = lambda lo, hi: feasible_upper_corrected(lo, hi, F, An, Bn, op.alpha, u_lo, u_hi)
    pt = lambda x: feasible_exact(x, F, An, Bn, op.alpha, u_lo, u_hi)
    def check(rho):
        lo, hi = _seed(rho, r0)
        return bab(lo, hi, up, pt, -eps, min_w, max_boxes)["verdict"] == "verified"
    return bisect(check, r0, rho_max, tol)
