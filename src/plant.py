"""Aging permanent-magnet DC motor: electrical, mechanical, lumped-thermal, and a
parametric wear model whose form is grounded in cited physics.

Base model (standard PMDC machine, see e.g. Krishnan, Electric Motor Drives, and any
power-electronics text):
    L di/dt     = u - R(w,theta) i - Ke(w) omega
    J domega/dt = Kt(w) i - B(w) omega - tau_L
    Cth dtheta/dt = R(w,theta) i^2 - theta / Rth(w)          (theta = winding rise
                                                              above ambient)
Resistance carries the copper temperature coefficient alpha = 0.00393 /degC
(0.39 %/degC), the term every DC-motor reference includes.

Aging (parametric, form cited, coefficients assumed; see NOTES.md and
data/PROVENANCE.md):
    dw/dt = k_age * 2^(((theta + theta_amb) - theta_ref)/10)
which is Montsinger's (1930) ten-degree rule / Dakin's (1948) Arrhenius insulation
aging, non-negative so w is monotone non-decreasing, accelerating with temperature.
As w in [0,1] grows the plant drifts:
    R(w,theta) = R0 (1 + alpha theta)(1 + cR w)      brush/commutator/winding
    B(w)       = B0 (1 + cB w)                        bearing lubrication loss
    Rth(w)     = Rth0 (1 + cRth w)                    contamination reduces cooling
    Kt(w)=Ke(w)= Kt0 (1 - cK w)                       magnet aging, brush drop

Everything is SI. omega in rad/s, i in A, u in V, theta in degC, tau_L in N.m.
"""
import numpy as np

# ---- fresh-machine constants (small industrial PMDC, ~100 W class) ----
PARAMS = dict(
    R0=1.5,          # armature resistance at ambient, fresh [ohm]
    L=5e-3,          # armature inductance [H]
    Kt0=0.10,        # torque = back-emf constant, fresh [N.m/A = V.s/rad]
    J=1e-3,          # rotor inertia [kg.m^2]
    B0=1e-4,         # viscous friction, fresh [N.m.s/rad]
    Cth=50.0,        # lumped thermal capacitance [J/degC]
    Rth0=1.6,        # thermal resistance winding-to-ambient, fresh [degC/W]
    alpha=0.00393,   # copper resistance temperature coefficient [1/degC]
    theta_amb=25.0,  # ambient [degC]
    u_max=24.0,      # supply voltage limit [V], a common DC bus
    # aging couplings (ASSUMED, physically plausible; see NOTES.md)
    cR=0.35, cB=1.5, cRth=0.40, cK=0.10,
    theta_ref=105.0, # absolute winding temp for nominal aging rate [degC]
    k_age=2.0e-4,    # aging-rate scale [1/s], compressed for simulation
    # nominal operating point
    omega_star=100.0,  # speed setpoint [rad/s]
    tau_L=0.3,         # nominal load torque [N.m]
)


def params_at(w, theta, P=PARAMS):
    """Drifted electrical/mechanical/thermal parameters at wear w and winding rise
    theta. Returns (R, B, Kt, Ke, Rth)."""
    R = P["R0"] * (1.0 + P["alpha"] * theta) * (1.0 + P["cR"] * w)
    B = P["B0"] * (1.0 + P["cB"] * w)
    Kt = P["Kt0"] * (1.0 - P["cK"] * w)
    Ke = Kt
    Rth = P["Rth0"] * (1.0 + P["cRth"] * w)
    return R, B, Kt, Ke, Rth


def steady_state(w, P=PARAMS, omega_star=None, tau_L=None):
    """Operating point (i*, u*, theta*) that holds omega = omega_star at wear w.
    theta* is the coupled thermal steady state, solved by fixed-point iteration
    since R depends on theta."""
    omega_star = P["omega_star"] if omega_star is None else omega_star
    tau_L = P["tau_L"] if tau_L is None else tau_L
    theta = 60.0
    for _ in range(200):
        R, B, Kt, Ke, Rth = params_at(w, theta, P)
        istar = (B * omega_star + tau_L) / Kt
        theta_new = Rth * R * istar ** 2
        if abs(theta_new - theta) < 1e-9:
            theta = theta_new; break
        theta = 0.5 * theta + 0.5 * theta_new
    R, B, Kt, Ke, Rth = params_at(w, theta, P)
    istar = (B * omega_star + tau_L) / Kt
    ustar = R * istar + Ke * omega_star
    return dict(istar=istar, ustar=ustar, theta_star=theta,
                R=R, B=B, Kt=Kt, Ke=Ke, Rth=Rth, omega_star=omega_star, tau_L=tau_L)


def aging_rate(theta, P=PARAMS):
    """dw/dt from the ten-degree rule at winding rise theta. Non-negative."""
    return P["k_age"] * 2.0 ** (((theta + P["theta_amb"]) - P["theta_ref"]) / 10.0)


def deriv_full(state, u, w, P=PARAMS, tau_L=None, age=False):
    """Full derivative of [i, omega, theta] (and optionally w) at frozen or aging w.
    u is the applied voltage (already saturated by the caller if desired)."""
    i, omega, theta = state[0], state[1], state[2]
    tau_L = P["tau_L"] if tau_L is None else tau_L
    R, B, Kt, Ke, Rth = params_at(w, theta, P)
    di = (u - R * i - Ke * omega) / P["L"]
    dom = (Kt * i - B * omega - tau_L) / P["J"]
    dth = (R * i ** 2 - theta / Rth) / P["Cth"]
    if age:
        return np.array([di, dom, dth, aging_rate(theta, P)])
    return np.array([di, dom, dth])


def linearized(w, P=PARAMS, omega_star=None, tau_L=None):
    """Continuous-time A, B of the fast electromechanical error state
    x = [omega - omega*, i - i*] at wear w, evaluated at theta*. The fast plant is
    linear in (i, omega) for fixed parameters, so this is exact at the operating
    point. Input is delta-u = u - u*.
        d/dt [e_omega]   [ -B/J    Kt/J ] [e_omega]   [ 0  ]
             [e_i    ] = [ -Ke/L  -R/L  ] [e_i    ] + [1/L ] delta_u
    """
    ss = steady_state(w, P, omega_star, tau_L)
    R, B, Kt, Ke = ss["R"], ss["B"], ss["Kt"], ss["Ke"]
    A = np.array([[-B / P["J"], Kt / P["J"]],
                  [-Ke / P["L"], -R / P["L"]]])
    Bm = np.array([[0.0], [1.0 / P["L"]]])
    return A, Bm, ss


def rk4(state, u_fn, dt, w, P=PARAMS, tau_L=None, age=False):
    """One RK4 step. u_fn(t_frac, state) -> voltage; here u is state-only so pass
    the applied voltage via a closure. Saturation is the caller's responsibility."""
    def f(s):
        u = u_fn(s)
        u = float(np.clip(u, -P["u_max"], P["u_max"]))
        return deriv_full(s, u, w, P, tau_L, age)
    k1 = f(state)
    k2 = f(state + 0.5 * dt * k1)
    k3 = f(state + 0.5 * dt * k2)
    k4 = f(state + dt * k3)
    return state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def simulate(u_fn, T, dt, w, x0=None, P=PARAMS, tau_L=None, age=False):
    """Integrate the plant for T seconds. x0 = [i, omega, theta(, w)]. Returns
    (times, states) with states shape (N, 3) or (N, 4) if age."""
    if x0 is None:
        ss = steady_state(w, P, tau_L=tau_L)
        x0 = np.array([0.0, 0.0, ss["theta_star"]] + ([w] if age else []))
    x = np.array(x0, dtype=float)
    n = int(round(T / dt))
    ts = np.zeros(n + 1); xs = np.zeros((n + 1, x.shape[0]))
    ts[0] = 0.0; xs[0] = x
    for k in range(n):
        wk = x[3] if age else w
        x = rk4(x, u_fn, dt, wk, P, tau_L, age)
        ts[k + 1] = (k + 1) * dt; xs[k + 1] = x
    return ts, xs
