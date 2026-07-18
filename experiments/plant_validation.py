"""Study: the plant behaves. Shows the drift the controller has to handle. A fresh
and an aged machine are driven open-loop by the same fixed voltage step, and their
speed, current, and winding-temperature responses are recorded, together with the
operating points and the linearized poles across the wear range. Correctness gate:
nothing downstream is meaningful until the plant matches its cited steady states,
which tests/test_plant.py checks to 1e-6.
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from plant import PARAMS, steady_state, simulate, linearized

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def open_loop_step(w, u_step, T=1.5, dt=1e-4):
    """Drive the plant from rest with a constant voltage u_step at wear w."""
    ss = steady_state(w)
    x0 = np.array([0.0, 0.0, ss["theta_star"]])     # start at thermal steady, rest
    ts, xs = simulate(lambda s: u_step, T, dt, w, x0=x0)
    # downsample for JSON
    k = max(1, len(ts) // 300)
    return dict(t=ts[::k].tolist(),
                omega=xs[::k, 1].tolist(), current=xs[::k, 0].tolist(),
                theta=xs[::k, 2].tolist())


def main():
    u_step = steady_state(0.0)["ustar"]              # the voltage that holds omega* fresh
    out = dict(u_step=u_step, params={k: PARAMS[k] for k in
               ("R0","L","Kt0","J","B0","Cth","Rth0","alpha","u_max","cR","cB","cRth","cK",
                "omega_star","tau_L")})
    out["operating_points"] = {}
    for w in [0.0, 0.2, 0.4, 0.6, 0.8, 0.9]:
        ss = steady_state(w)
        out["operating_points"][f"{w:.1f}"] = dict(
            istar=round(ss["istar"], 4), ustar=round(ss["ustar"], 3),
            theta_star=round(ss["theta_star"], 2), headroom=round(PARAMS["u_max"] - ss["ustar"], 3),
            R=round(ss["R"], 4), B=round(ss["B"], 6), Kt=round(ss["Kt"], 5))
    out["open_loop"] = dict(fresh=open_loop_step(0.0, u_step),
                            aged=open_loop_step(0.8, u_step))
    # pole drift across wear
    ws = np.linspace(0, 0.9, 19)
    poles = []
    for w in ws:
        A, B, ss = linearized(w)
        ev = np.linalg.eigvals(A)
        poles.append(sorted(ev.real.tolist()))
    out["pole_drift"] = dict(wear=ws.tolist(), poles=poles)
    # steady-state summary the aged response settles to
    ss_f = steady_state(0.0); ss_a = steady_state(0.8)
    out["same_input_final_speed"] = dict(
        fresh_omega=round(out["open_loop"]["fresh"]["omega"][-1], 3),
        aged_omega=round(out["open_loop"]["aged"]["omega"][-1], 3),
        fresh_theta=round(out["open_loop"]["fresh"]["theta"][-1], 2),
        aged_theta=round(out["open_loop"]["aged"]["theta"][-1], 2))
    path = os.path.join(ROOT, "results", "plant_validation.json")
    json.dump(out, open(path, "w"), indent=2)
    print("wrote", path)
    print("fresh vs aged final speed under same input:",
          out["same_input_final_speed"])


if __name__ == "__main__":
    main()
