"""Honest baselines, tuned properly on the fresh machine, gains recorded.

  PID (PI form)   the industry-standard fixed speed controller. Derivative term off
                  because the fast electrical state already supplies inner damping,
                  which is the usual choice for a current-fed DC speed loop. Tuned by
                  minimizing ITAE of the fresh-machine step, blind to wear.
  LQR (fixed)     optimal linear state feedback on [e_omega, e_i], tuned on the fresh
                  plant with recorded Q, R, blind to wear.
  GS-LQR          the same LQR recomputed at each wear level, the fair adaptive
                  baseline that does see the drift.

The certified stability margin used everywhere is the exponential decay rate
alpha = -2 * max Re(lambda(A_cl)), the largest rate for which a quadratic Lyapunov
function certifies Vdot <= -alpha V on a linear closed loop. For the fixed
controllers A_cl drifts with wear so alpha falls; for GS-LQR it is held.
"""
import numpy as np
from scipy.linalg import solve_continuous_are, solve_lyapunov
from scipy.optimize import minimize

import plant as plantmod
from plant import linearized, PARAMS

# LQR weights, recorded. Chosen so the fresh closed-loop bandwidth is a realistic
# few tens of rad/s and the feedback stays inside the voltage headroom for the
# operating box, so input saturation is a boundary effect rather than always-on.
Q_LQR = np.diag([1.0, 0.02])
R_LQR = np.array([[4.0]])


def lqr(A, B, Q=Q_LQR, R=R_LQR):
    """Continuous-time LQR. Returns K (1x2) with delta_u = -K x, and P (CARE sol)."""
    P = solve_continuous_are(A, B, Q, R)
    K = np.linalg.solve(R, B.T @ P)
    return K, P


def lyap_P(Acl):
    """P solving Acl^T P + P Acl = -I, the quadratic Lyapunov certificate of a stable
    linear closed loop."""
    return solve_lyapunov(Acl.T, -np.eye(Acl.shape[0]))


def spectral_margin(Acl):
    """Exponential decay-rate margin -2 max Re(eig). Positive means stable."""
    return float(-2.0 * np.max(np.linalg.eigvals(Acl).real))


def design_lqr_fresh():
    A0, B0, ss0 = linearized(0.0)
    K0, P0 = lqr(A0, B0)
    return dict(K=K0, P=P0, Q=Q_LQR, R=R_LQR, A0=A0, B0=B0, ss0=ss0)


def gain_scheduled_lqr(w):
    A, B, ss = linearized(w)
    K, P = lqr(A, B)
    return K, P


def pi_closed_loop_A(w, Kp, Ki, P=PARAMS):
    """Augmented A for PI speed control, state [e_omega, e_i, I], I = integral of
    tracking error (omega* - omega). delta_u = Kp(omega*-omega) + Ki I."""
    A, B, ss = linearized(w, P)
    R, Bf, Kt, Ke = ss["R"], ss["B"], ss["Kt"], ss["Ke"]
    L, J = P["L"], P["J"]
    Aaug = np.array([
        [-Bf / J,            Kt / J,   0.0],
        [-(Ke + Kp) / L,     -R / L,   Ki / L],
        [-1.0,               0.0,      0.0],
    ])
    return Aaug


def _pi_itae(gains):
    """ITAE of the fresh-machine speed step for PI gains, for tuning."""
    Kp, Ki = gains
    if Kp <= 0 or Ki <= 0:
        return 1e6
    Aaug = pi_closed_loop_A(0.0, Kp, Ki)
    if np.max(np.linalg.eigvals(Aaug).real) > -0.05:
        return 1e6                      # reject sluggish/unstable designs
    # simulate step: initial tracking error omega*-omega = omega_star (start at rest)
    dt, T = 1e-4, 2.0
    n = int(T / dt)
    x = np.array([-PARAMS["omega_star"], 0.0, 0.0])   # e_omega = omega-omega* = -omega_star
    cost = 0.0
    for k in range(n):
        x = x + dt * (Aaug @ x)
        cost += (k * dt) * abs(x[0]) * dt
    return cost


def design_pi_fresh():
    best = None
    for Kp0 in [1.0, 3.0, 6.0, 10.0]:
        for Ki0 in [20.0, 60.0, 120.0, 250.0]:
            res = minimize(_pi_itae, np.array([Kp0, Ki0]), method="Nelder-Mead",
                           options=dict(xatol=1e-3, fatol=1e-4, maxiter=2000))
            if best is None or res.fun < best.fun:
                best = res
    Kp, Ki = float(best.x[0]), float(best.x[1])
    return dict(Kp=Kp, Ki=Ki, itae=float(best.fun),
                fresh_poles=np.linalg.eigvals(pi_closed_loop_A(0.0, Kp, Ki)).tolist())


if __name__ == "__main__":
    d = design_lqr_fresh()
    print("LQR fresh K:", d["K"], "margin:", spectral_margin(d["A0"] - d["B0"] @ d["K"]))
    pi = design_pi_fresh()
    print("PI fresh:", pi["Kp"], pi["Ki"], "ITAE", pi["itae"])
