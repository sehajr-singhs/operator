"""Study: the baseline is strong, and here is exactly where it degrades. Three
honest measurements across the aging trajectory for the fixed controllers tuned on
the fresh machine, plus the fair adaptive baseline (gain-scheduled LQR):

  1. certified safe region rho under input saturation, from CROWN + branch-and-bound,
     the same metric the operator is judged on
  2. spectral decay-rate margin of the linear closed loop, a cheap classical check
  3. a speed-step transient of the fixed PI controller, settling time and overshoot
     and integrated tracking error, which degrade with wear even where the linear
     margin does not

Every number is written to results/baseline_across_aging.json.
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from plant import PARAMS, linearized, steady_state, params_at
from baselines import (design_lqr_fresh, design_pi_fresh, lqr, spectral_margin,
                       pi_closed_loop_A)
from cert import baseline_P
from ibp_cert import certify_region_ibp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEARS = [0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9]
ALPHA = 4.0
RHO_MAX = 3.0


def sim_pi_step(w, Kp, Ki, T=1.2, dt=2e-4, omega_ref=None, i_star0=None, u_star0=None):
    """Full nonlinear plant [i, omega, theta] under a fixed PI speed controller with
    voltage saturation, speed step from rest to omega_ref. Returns transient metrics."""
    P = PARAMS
    omega_ref = P["omega_star"] if omega_ref is None else omega_ref
    ss = steady_state(w)
    i, omega, theta = 0.0, 0.0, ss["theta_star"]
    integ = 0.0
    n = int(T / dt)
    ts = np.zeros(n + 1); om = np.zeros(n + 1)
    ts[0] = 0.0; om[0] = omega
    for k in range(n):
        def deriv(state, integ):
            i, omega, theta = state
            R, B, Kt, Ke, Rth = params_at(w, theta)
            etrk = omega_ref - omega
            u = Kp * etrk + Ki * integ
            u = float(np.clip(u, -P["u_max"], P["u_max"]))
            di = (u - R * i - Ke * omega) / P["L"]
            dom = (Kt * i - B * omega - P["tau_L"]) / P["J"]
            dth = (R * i * i - theta / Rth) / P["Cth"]
            return np.array([di, dom, dth]), etrk
        s = np.array([i, omega, theta])
        d1, e1 = deriv(s, integ)
        d2, e2 = deriv(s + 0.5 * dt * d1, integ + 0.5 * dt * e1)
        d3, e3 = deriv(s + 0.5 * dt * d2, integ + 0.5 * dt * e2)
        d4, e4 = deriv(s + dt * d3, integ + dt * e3)
        s = s + (dt / 6) * (d1 + 2 * d2 + 2 * d3 + d4)
        integ = integ + (dt / 6) * (e1 + 2 * e2 + 2 * e3 + e4)
        i, omega, theta = s
        ts[k + 1] = (k + 1) * dt; om[k + 1] = omega
    # metrics
    peak = om.max()
    overshoot = max(0.0, (peak - omega_ref) / omega_ref * 100.0)
    band = 0.02 * omega_ref
    settled = np.where(np.abs(om - omega_ref) > band)[0]
    settling = ts[settled[-1]] if len(settled) else 0.0
    iae = float(np.sum(np.abs(om - omega_ref)) * dt)
    return dict(overshoot_pct=round(overshoot, 2), settling_s=round(float(settling), 4),
                iae=round(iae, 3), final_omega=round(float(om[-1]), 3))


def main():
    lqrd = design_lqr_fresh()
    K0 = lqrd["K"]
    pi = design_pi_fresh()
    Kp, Ki = pi["Kp"], pi["Ki"]

    out = dict(alpha=ALPHA, wears=WEARS,
               lqr_fresh=dict(K=K0.ravel().tolist(), Q=lqrd["Q"].tolist(), R=lqrd["R"].tolist()),
               pi_fresh=dict(Kp=Kp, Ki=Ki, itae=pi["itae"], tuning="ITAE-minimizing, fresh plant"))
    rows = []
    for w in WEARS:
        A, B, ss = linearized(w)
        # spectral margins
        m_lqr_fixed = spectral_margin(A - B @ K0)
        Kg, _ = lqr(A, B)
        m_lqr_gs = spectral_margin(A - B @ Kg)
        m_pi = spectral_margin(pi_closed_loop_A(w, Kp, Ki))
        # certified saturated region rho: fixed LQR vs GS-LQR (fast interval BaB)
        Pf, _ = baseline_P(w, K0, ALPHA)
        r_fixed = certify_region_ibp(Pf, rho_max=RHO_MAX)
        Pg, _ = baseline_P(w, Kg, ALPHA)
        r_gs = certify_region_ibp(Pg, rho_max=RHO_MAX)
        # PI transient
        tr = sim_pi_step(w, Kp, Ki)
        row = dict(wear=w, headroom=round(PARAMS["u_max"] - ss["ustar"], 3),
                   ustar=round(ss["ustar"], 3),
                   spectral_margin=dict(lqr_fixed=round(m_lqr_fixed, 2),
                                        lqr_gs=round(m_lqr_gs, 2), pi_fixed=round(m_pi, 2)),
                   certified_rho=dict(lqr_fixed=r_fixed["certified_rho"],
                                      lqr_gs=r_gs["certified_rho"],
                                      lqr_fixed_audit=r_fixed.get("audit_min_F"),
                                      lqr_gs_audit=r_gs.get("audit_min_F"),
                                      alpha=ALPHA),
                   pi_transient=tr, lqr_gs_gain=Kg.ravel().tolist())
        rows.append(row)
        print(f"w={w:.2f} head={row['headroom']:.2f} | rho fixed={r_fixed['certified_rho']} "
              f"gs={r_gs['certified_rho']} | PI overshoot={tr['overshoot_pct']}% settle={tr['settling_s']}s")
    out["rows"] = rows
    path = os.path.join(ROOT, "results", "baseline_across_aging.json")
    json.dump(out, open(path, "w"), indent=2)
    print("wrote", path)


if __name__ == "__main__":
    main()
