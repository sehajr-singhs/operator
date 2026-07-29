"""
batched_eval.py
===============

Vectorized evaluation: run all N seeds of one scenario as a single width-N
batched rollout instead of N sequential episodes. The operator's embedding,
graph operator, Lyapunov projection, and full-state audit are already written to
act on a leading batch axis, and the plant dynamics integrate a [B, 100] state
in one call, so a B-lane tick costs about the same wall time as a single lane
(measured: 16 ms at B=15 versus 11.5 ms at B=1). Numerically each lane is an
independent row, so this changes runtime, not results: seed b sees exactly the
plant, disturbances, and control it would see alone.

The single-instance `AgingMotorEnv` in environment.py is unchanged and is still
what training and the module self-tests use; this module mirrors its multi-rate
step and its measurement model (transport delay, dead-band, split noise) across
the batch, and returns the same per-episode metric dictionaries `benchmark.py`
already consumes.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import torch

from environment import (
    AgingMotorDynamics,
    SystemParams,
    SCENARIOS,
    STATE_DIM,
    LATENT_DIM,
    IDX_POS,
    IDX_VEL,
    IDX_TEMP,
    IDX_WEAR,
    IDX_LAT0,
    Z_INDEX,
    DTYPE,
)
from controllers import CompoundOperatorController, LQRController, PIDController


def _init_states(sc, rngs):
    """Per-lane initial state, drawing from each lane's own rng in the same order
    as AgingMotorEnv.reset so a lane matches its single-instance counterpart."""
    B = len(rngs)
    x = np.zeros((B, STATE_DIM))
    for b, r in enumerate(rngs):
        x[b, IDX_POS] = sc.pos0 + 0.05 * r.standard_normal()
        x[b, IDX_VEL] = sc.vel0 + 0.05 * r.standard_normal()
        x[b, IDX_TEMP] = sc.temp0 + 2.0 * r.standard_normal()
        x[b, IDX_WEAR] = max(0.0, sc.wear0 + 0.02 * r.standard_normal())
        x[b, IDX_LAT0:] = sc.latent_scale * r.standard_normal(LATENT_DIM)
    return x


def _lane_metrics(pos_hist, u_hist, x_final, dt, pos0, cert, certf, proj, T, is_op,
                  jumps=None):
    """Reduce one lane's recorded trajectory to the standard metric dict.

    `jumps` is this lane's sequence of certificate boundary jumps Delta_k (see
    run_batched), or None for controllers that carry no certificate.
    """
    pos = pos_hist
    finite = bool(np.isfinite(pos).all())
    if not finite:
        pos = np.nan_to_num(pos, nan=1e3, posinf=1e3, neginf=-1e3)
    rmse = float(np.sqrt(np.mean(pos ** 2)))

    band = max(0.02 * abs(pos0), 0.01)
    outside = np.nonzero(np.abs(pos) > band)[0]
    if len(outside) == 0:
        settle = 0.0
    elif outside[-1] >= T - 1:
        settle = float("inf")
    else:
        settle = float((outside[-1] + 1) * dt)

    overshoot = float(max(0.0, -np.sign(pos0) * np.min(np.sign(pos0) * pos)))
    effort = float(np.sum(u_hist ** 2) * dt)

    kinetic = 0.5 * 1.0 * x_final[IDX_VEL] ** 2
    potential = 2.5 * (1.0 - np.cos(x_final[IDX_POS]))
    latent = 0.5 * float(np.dot(x_final[IDX_LAT0:], x_final[IDX_LAT0:]))

    # Certificate boundary jump statistics. For the chained comparison bound the
    # quantity that matters is the supremum of the POSITIVE part: a negative jump
    # (the reshaped bowl reads lower at the same z) only helps, while a positive
    # one is what an episode-level bound must pay for. Both are reported, along
    # with the mean magnitude, so the paper can quote a candidate Delta_bar
    # instead of a continuous surrogate for it.
    if jumps is None or len(jumps) == 0:
        jump_mean_abs = jump_max_pos = jump_mean = float("nan")
    else:
        j = np.asarray(jumps, dtype=float)
        j = j[np.isfinite(j)]
        if j.size == 0:
            jump_mean_abs = jump_max_pos = jump_mean = float("nan")
        else:
            jump_mean_abs = float(np.mean(np.abs(j)))
            jump_max_pos = float(np.max(np.maximum(j, 0.0)))
            jump_mean = float(np.mean(j))

    return {
        "rmse": rmse,
        "settle": settle,
        "overshoot": overshoot,
        "effort": effort,
        "effort_R": effort,          # R = 1, so int u^T R u dt == int u^2 dt
        "wear": float(x_final[IDX_WEAR]),
        "final_pos": float(pos[-1]),
        "energy": float(kinetic + potential + latent),
        "cert_pct": 100.0 * cert / max(1, T) if is_op else float("nan"),
        "cert_full_pct": 100.0 * certf / max(1, T) if is_op else float("nan"),
        "proj_pct": 100.0 * proj / max(1, T) if is_op else float("nan"),
        "jump_mean_abs": jump_mean_abs,
        "jump_max_pos": jump_max_pos,
        "jump_mean": jump_mean,
        "diverged": bool(not finite or abs(pos[-1]) > 5.0),
    }


def run_batched(dyn: AgingMotorDynamics, params: SystemParams, scenario_key: str,
                seeds: list[int], controller) -> list[dict]:
    """One batched episode covering every seed. Returns one metric dict per seed,
    with the same keys as environment/benchmark's single-episode metrics."""
    sc = SCENARIOS[scenario_key]
    B = len(seeds)
    dt = params.dt
    T = int(round(sc.horizon / dt))
    n_slow = max(1, int(round(params.dt_slow / dt)))
    delay = params.sensor_delay_steps

    rngs = [np.random.default_rng(s) for s in seeds]
    x = _init_states(sc, rngs)
    pos0 = x[:, IDX_POS].copy()

    # Pre-draw every lane's noise sequence, fixed order, so a rollout is
    # reproducible and every controller run on the same seed set sees the same
    # disturbances (paired comparison).
    posn = np.stack([r.standard_normal(T) for r in rngs], axis=1)             # [T, B]
    veln = np.stack([r.standard_normal(T) for r in rngs], axis=1)             # [T, B]
    latn = np.stack([r.standard_normal((T, LATENT_DIM)) for r in rngs], axis=1)  # [T, B, L]
    actn = np.stack([r.standard_normal(T) for r in rngs], axis=1)             # [T, B]
    n_bound = T // n_slow + 1
    driftn = np.stack([r.standard_normal(n_bound) for r in rngs], axis=1)     # [nb, B]

    is_op = isinstance(controller, CompoundOperatorController)
    is_lqr = isinstance(controller, LQRController)
    is_pid = isinstance(controller, PIDController)
    u_min = getattr(controller, "u_min", -params.u_max)
    u_max = getattr(controller, "u_max", params.u_max)

    if is_op:
        controller.eval()
    if is_lqr:
        K = np.asarray(controller.K)
    if is_pid:
        kp, ki, kd = controller.kp, controller.ki, controller.kd
        i_limit, tau_d, setp = controller.i_limit, controller.tau_d, controller.setpoint
        integral = np.zeros(B)
        d_filt = np.zeros(B)
        prev_meas = None

    temp_bias = np.zeros(B)
    slow_accum = np.zeros((B, 2))

    def measure(k):
        y = x.copy()
        if sc.sensor_noise > 0:
            y[:, IDX_POS] += sc.sensor_noise * posn[k]
            y[:, IDX_VEL] += 4.0 * sc.sensor_noise * veln[k]
            y[:, IDX_LAT0:] += sc.sensor_noise * latn[k]
        y[:, IDX_TEMP] += temp_bias
        y[np.abs(y[:, IDX_POS]) < params.deadband_pos, IDX_POS] = 0.0
        y[np.abs(y[:, IDX_VEL]) < params.deadband_vel, IDX_VEL] = 0.0
        return y

    buf = deque([measure(0)] * (delay + 1), maxlen=delay + 1)
    obs = buf[0]

    pos_hist = np.empty((T, B))
    u_hist = np.empty((T, B))
    cert = np.zeros(B, dtype=int)
    certf = np.zeros(B, dtype=int)
    projd = np.zeros(B, dtype=int)
    jump_rows: list = []          # one [B] array per slow boundary, operator only

    tick = 0
    bidx = 0
    for k in range(T):
        # ---- control from the delayed, imperfect measurement --------- #
        if is_op:
            ot = torch.as_tensor(obs, dtype=DTYPE)
            with torch.no_grad():
                u_raw = controller.raw_action(ot)
            u_safe, info = controller.project(ot, u_raw, create_graph=False)
            audit = controller.audit_full_decay(ot, u_safe)
            u = u_safe.numpy()
            cert += info["certified"].numpy().astype(int)
            certf += audit["certified_full"].numpy().astype(int)
            projd += info["violated"].numpy().astype(int)
        elif is_lqr:
            z = obs[:, Z_INDEX]
            u = -(z @ K)
        else:  # PID, vectorized
            meas = obs[:, IDX_POS]
            err = setp - meas
            if prev_meas is None:
                prev_meas = meas.copy()
            raw_d = (meas - prev_meas) / dt
            prev_meas = meas.copy()
            a = dt / (tau_d + dt)
            d_filt += a * (raw_d - d_filt)
            prev_integral = integral.copy()
            integral += err * dt
            np.clip(integral, -i_limit, i_limit, out=integral)
            u_unsat = kp * err + ki * integral - kd * d_filt
            u = np.clip(u_unsat, u_min, u_max)
            sat = u != u_unsat
            pushing_in = ((u_unsat > u_max) & (err > 0)) | ((u_unsat < u_min) & (err < 0))
            freeze = sat & pushing_in
            integral[freeze] = prev_integral[freeze]
            if ki > 0:
                back = sat & ~pushing_in
                integral[back] = np.clip(
                    integral[back] - (u_unsat[back] - u[back]) / ki, -i_limit, i_limit)

        u = np.clip(u, u_min, u_max)
        u_hist[k] = u

        # ---- apply actuator noise, integrate the multi-rate plant ---- #
        applied = u.copy()
        if sc.actuator_noise > 0:
            applied = np.clip(applied + sc.actuator_noise * actn[k], u_min, u_max)

        temp0 = x[:, IDX_TEMP].copy()
        wear0 = x[:, IDX_WEAR].copy()
        xt = torch.as_tensor(x, dtype=DTYPE)
        ut = torch.as_tensor(applied, dtype=DTYPE)
        with torch.no_grad():
            d = dyn.f(xt, ut).numpy()
            slow_accum[:, 0] += dt * d[:, IDX_TEMP]
            slow_accum[:, 1] += dt * d[:, IDX_WEAR]
            xn = dyn.rk4_fast(xt, ut, dt).numpy()
        xn[:, IDX_TEMP] = temp0
        xn[:, IDX_WEAR] = wear0
        x = xn
        tick += 1

        if tick % n_slow == 0:
            # Context held during the interval that is now ending. Captured
            # before the commit overwrites it.
            c_old = np.stack([temp0, wear0], axis=-1)
            x[:, IDX_TEMP] = temp0 + slow_accum[:, 0]
            x[:, IDX_WEAR] = np.maximum(wear0 + slow_accum[:, 1], wear0)
            slow_accum[:] = 0.0

            if is_op:
                # Certificate boundary jump (manuscript Remark 2):
                #     Delta_k = V(z(t_k+1); c_k+1) - V(z(t_k+1); c_k).
                # The regulated state z is identical on both sides of the
                # boundary; only the context switches, so this isolates exactly
                # how much the reshaped energy bowl moves the certified value at
                # a fixed point of the trajectory. This is the discrete quantity
                # the chained comparison bound pays for, as opposed to the
                # continuous term grad_c V . c_dot measured by the full-state
                # audit, which is a surrogate for it and not the same number.
                zb = torch.as_tensor(x[:, Z_INDEX], dtype=DTYPE)
                with torch.no_grad():
                    v_old = controller.lyapunov(
                        zb, torch.as_tensor(c_old, dtype=DTYPE))
                    v_new = controller.lyapunov(
                        zb, torch.as_tensor(x[:, [IDX_TEMP, IDX_WEAR]], dtype=DTYPE))
                jump_rows.append((v_new - v_old).numpy())

            if sc.temp_drift > 0:
                temp_bias += sc.temp_drift * driftn[bidx]
            bidx += 1

        pos_hist[k] = x[:, IDX_POS]
        buf.append(measure(k))
        obs = buf[0]

    # [n_boundaries, B] -> per-lane sequences of Delta_k
    jumps = np.stack(jump_rows, axis=0) if jump_rows else None

    out = []
    for b in range(B):
        out.append(_lane_metrics(
            pos_hist[:, b], u_hist[:, b], x[b], dt, pos0[b],
            int(cert[b]), int(certf[b]), int(projd[b]), T, is_op,
            jumps=None if jumps is None else jumps[:, b],
        ))
    return out


if __name__ == "__main__":
    from environment import configure_torch
    from train import load_controller

    configure_torch(seed=0)
    params = SystemParams()
    dyn = AgingMotorDynamics(params)
    op = load_controller("operator_ckpt.pt", dynamics=dyn)
    seeds = [1000, 1001, 1002]
    import time
    for sc in ["A", "B", "C"]:
        t0 = time.time()
        res = run_batched(dyn, params, sc, seeds, op)
        rmse = np.mean([r["rmse"] for r in res])
        cert = np.mean([r["cert_pct"] for r in res])
        print(f"scenario {sc}: {time.time()-t0:5.1f}s  mean rmse {rmse:.4f}  "
              f"mean cert {cert:.1f}%  seeds {len(res)}")
