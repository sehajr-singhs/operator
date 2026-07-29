"""Plant correctness gate. Validates the aging DC-motor model against hand-computed
steady states and the physical drift directions. Nothing downstream is meaningful
until this passes."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from plant import PARAMS, params_at, steady_state, deriv_full, linearized, aging_rate


def test_drift_directions():
    R0, B0, K0, _, Rth0 = params_at(0.0, 50.0)
    R1, B1, K1, _, Rth1 = params_at(0.8, 50.0)
    assert R1 > R0, "resistance must rise with wear"
    assert B1 > B0, "friction must rise with wear"
    assert Rth1 > Rth0, "thermal resistance must rise with wear (worse cooling)"
    assert K1 < K0, "torque constant must fall with wear"
    print(f"drift ok: R {R0:.3f}->{R1:.3f}, B {B0:.2e}->{B1:.2e}, "
          f"Kt {K0:.4f}->{K1:.4f}, Rth {Rth0:.3f}->{Rth1:.3f}")


def test_steady_state_residual():
    """At the computed operating point the full derivative must vanish."""
    for w in [0.0, 0.4, 0.8]:
        ss = steady_state(w)
        state = np.array([ss["istar"], ss["omega_star"], ss["theta_star"]])
        d = deriv_full(state, ss["ustar"], w)
        assert np.max(np.abs(d)) < 1e-6, f"residual too large at w={w}: {d}"
        print(f"w={w}: i*={ss['istar']:.4f} A, u*={ss['ustar']:.3f} V, "
              f"theta*={ss['theta_star']:.2f} degC rise, residual={np.max(np.abs(d)):.2e}")


def test_hand_steady_state_fresh():
    """Independent hand calculation at w=0. i* = (B omega* + tau_L)/Kt exactly, and
    theta* solves theta = Rth R(theta) i*^2."""
    P = PARAMS
    istar = (P["B0"] * P["omega_star"] + P["tau_L"]) / P["Kt0"]
    # fixed point for theta by hand
    th = 30.0
    for _ in range(500):
        R = P["R0"] * (1 + P["alpha"] * th)
        th = P["Rth0"] * R * istar ** 2
    ustar = P["R0"] * (1 + P["alpha"] * th) * istar + P["Kt0"] * P["omega_star"]
    ss = steady_state(0.0)
    assert abs(ss["istar"] - istar) < 1e-9
    assert abs(ss["theta_star"] - th) < 1e-4
    assert abs(ss["ustar"] - ustar) < 1e-4
    print(f"hand check fresh: i*={istar:.4f} A, theta*={th:.3f} degC, u*={ustar:.3f} V")


def test_open_loop_stable_fresh():
    A, B, ss = linearized(0.0)
    ev = np.linalg.eigvals(A)
    assert np.all(ev.real < 0), f"fresh open loop must be stable, eig={ev}"
    print(f"fresh open-loop eigenvalues: {ev}")


def test_aging_rate_accelerates():
    lo = aging_rate(30.0)   # cool
    hi = aging_rate(80.0)   # hot, +50 degC -> ~2^5 = 32x by the ten-degree rule
    assert hi > lo and abs(hi / lo - 2 ** 5) / 2 ** 5 < 1e-6
    print(f"aging rate: cool {lo:.3e}/s, hot {hi:.3e}/s, ratio {hi/lo:.1f}x (expect 32x)")


if __name__ == "__main__":
    test_drift_directions()
    test_steady_state_residual()
    test_hand_steady_state_fresh()
    test_open_loop_stable_fresh()
    test_aging_rate_accelerates()
    print("ALL PLANT TESTS PASSED")
