"""
train.py
========

Physics-informed training for the compound operator controller.

Total loss
----------
    L = L_track  +  w_imit * L_imit  +  lambda_lyap * L_lyap  +  w_shape * L_shape

  L_track  differentiable H-step closed-loop rollout through the true torch
           dynamics, penalising position, velocity and control effort.
  L_imit   rehearsal against the LQR gain. Weighted high at the start (it is a
           free, dense supervision signal near the origin) and decayed to a
           small residual so the operator is free to beat it away from the
           nominal point.
  L_lyap   the strict violation penalty
               max(0, grad_z V . f_z(x, u_raw) + alpha V)
           evaluated on a half-offline, half-on-policy state mixture. It is
           applied to u_raw, the *unprojected* command: the goal is for the
           operator to be natively feasible so that the deployment-time
           projection almost never has to intervene.

A note on the rollout: it integrates with explicit Euler at a coarser step
(dt_train = 0.06 s) than the 200 Hz deployment loop, which uses RK4 at dt = 0.005 s
on the fast subsystem. That mismatch is deliberate and
harmless here -- the policy is state feedback rather than an open-loop plan, so
what the rollout has to get right is the qualitative closed-loop response over a
settling time, not a trajectory accurate to integrator tolerance. Buying ~1 s of
simulated horizon at the cost of integration accuracy is the right trade, since
a horizon shorter than the settling time teaches nothing about settling.
  L_shape  physics-informed shaping that pulls V toward the plant's true
           mechanical-plus-latent storage function. Without it the ICNN is free
           to settle into an arbitrary convex bowl whose gradient is nearly
           orthogonal to the input column, which makes the decay constraint
           technically satisfiable but practically useless. Decayed over
           training so the certificate can specialise.

Non-negativity of the ICNN hidden weights is preserved by an explicit clipping
pass after every optimizer step (`InputConvexLyapunovNet.project_weights`), in
addition to the clamp inside the forward pass. Both are kept: the clamp makes
convexity hold unconditionally, the clipping keeps the parameters themselves in
the feasible set so Adam's momentum does not fight a permanently clipped weight.
"""

from __future__ import annotations

import os

# OpenMP duplicate-runtime guard. Must be set before torch (or environment,
# which imports torch) is imported, or this machine's conda + MKL stack aborts
# at import with "OMP: Error #15".
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import math
import time

import numpy as np
import torch

from environment import (
    AgingMotorDynamics,
    SystemParams,
    SCENARIOS,
    configure_torch,
    sample_training_states,
    STATE_DIM,
    LATENT_DIM,
    IDX_POS,
    IDX_VEL,
    IDX_TEMP,
    IDX_WEAR,
    IDX_LAT0,
    DTYPE,
)
from controllers import CompoundOperatorController, LQRController
from models import check_convexity

DEFAULT_CKPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "operator_ckpt.pt")


# --------------------------------------------------------------------------- #
# On-policy (DAgger-style) state aggregation
# --------------------------------------------------------------------------- #
def _mixed_scenario_init(params: SystemParams, n: int, rng) -> np.ndarray:
    """n initial states drawn from the three scenarios' reset distributions in
    round robin, so the aggregation rollout spans nominal, degraded, and noisy
    operating points."""
    x = np.zeros((n, STATE_DIM))
    keys = ["A", "B", "C"]
    for i in range(n):
        sc = SCENARIOS[keys[i % len(keys)]]
        x[i, IDX_POS] = sc.pos0 + 0.05 * rng.standard_normal()
        x[i, IDX_VEL] = sc.vel0 + 0.05 * rng.standard_normal()
        x[i, IDX_TEMP] = sc.temp0 + 2.0 * rng.standard_normal()
        x[i, IDX_WEAR] = max(0.0, sc.wear0 + 0.02 * rng.standard_normal())
        x[i, IDX_LAT0:] = sc.latent_scale * rng.standard_normal(LATENT_DIM)
    return x


def collect_onpolicy(ctrl, dyn, params: SystemParams, n_lanes: int = 48,
                     steps: int = 200, keep: int = 1500, seed: int = 0) -> torch.Tensor:
    """Closed-loop on-policy aggregation. Roll the CURRENT controller in
    deployment mode (raw_action + Lyapunov projection) on the multi-rate plant
    for `steps` fast ticks (1 s at 200 Hz) from mixed-scenario initial
    conditions, and return up to `keep` of the visited states, [., 100]. Sensor
    artifacts are omitted: the aim is the states the closed loop physically
    drives toward, which is where the raw policy needs conditioning to stay calm.
    """
    was_training = ctrl.training
    ctrl.eval()
    rng = np.random.default_rng(seed)
    x = _mixed_scenario_init(params, n_lanes, rng)
    dt = params.dt
    n_slow = max(1, int(round(params.dt_slow / dt)))
    slow_accum = np.zeros((n_lanes, 2))
    tick = 0
    visited = []
    for _ in range(steps):
        xt = torch.as_tensor(x, dtype=DTYPE)
        with torch.no_grad():
            u_raw = ctrl.raw_action(xt)
        u_safe, _ = ctrl.project(xt, u_raw, create_graph=False)
        u = torch.clamp(u_safe, ctrl.u_min, ctrl.u_max)
        temp0 = x[:, IDX_TEMP].copy()
        wear0 = x[:, IDX_WEAR].copy()
        with torch.no_grad():
            d = dyn.f(xt, u).numpy()
            slow_accum[:, 0] += dt * d[:, IDX_TEMP]
            slow_accum[:, 1] += dt * d[:, IDX_WEAR]
            xn = dyn.rk4_fast(xt, u, dt).numpy()
        xn[:, IDX_TEMP] = temp0
        xn[:, IDX_WEAR] = wear0
        x = xn
        tick += 1
        if tick % n_slow == 0:
            x[:, IDX_TEMP] = temp0 + slow_accum[:, 0]
            x[:, IDX_WEAR] = np.maximum(wear0 + slow_accum[:, 1], wear0)
            slow_accum[:] = 0.0
        visited.append(x.copy())
    if was_training:
        ctrl.train()

    states = np.concatenate(visited, axis=0)
    states = states[np.isfinite(states).all(axis=1)]
    states = np.clip(states, -1e4, 1e4)
    if states.shape[0] > keep:
        sel = rng.choice(states.shape[0], size=keep, replace=False)
        states = states[sel]
    return torch.as_tensor(states, dtype=DTYPE)


# --------------------------------------------------------------------------- #
def reference_storage(z: torch.Tensor, params: SystemParams) -> torch.Tensor:
    """Physical storage function of the regulated subsystem, used for shaping.

    0.5 I v^2 + k (1 - cos theta) + 0.5 ||latent||^2 -- the same quantity the
    environment exposes as `get_true_lyapunov_energy`.
    """
    pos, vel, lat = z[..., 0], z[..., 1], z[..., 2:]
    return (
        0.5 * params.inertia * vel * vel
        + params.stiffness * (1.0 - torch.cos(pos))
        + 0.5 * (lat * lat).sum(-1)
    )


def rollout_loss(
    ctrl: CompoundOperatorController,
    x0: torch.Tensor,
    horizon: int,
    dt: float,
    kernels,
    q_pos: float = 20.0,
    q_vel: float = 0.5,
    r_u: float = 5e-4,
    gamma: float = 0.97,
    w_term: float = 0.15,
    terminal_q: float = 6.0,
):
    """Differentiable closed-loop rollout under the raw operator command.

    Returns
    -------
    cost   : scalar, the discounted running cost plus the learned terminal cost
             gamma^H V_inf(x_H). The terminal head is what gives the short
             horizon its long-horizon foresight.
    x      : [B, 100] the endpoint states x_H, for the TD bootstrap.
    x0_batch, stage_cost : the start states and the per-sample stage cost of the
             first step, used as the TD regression pair (r_0, x_H).
    """
    x = x0
    cost = x.new_zeros(())
    effort = x.new_zeros(())
    disc = 1.0
    first_stage = None
    for t in range(horizon):
        u = ctrl.raw_action(x, kernels=kernels)
        stage = q_pos * x[:, IDX_POS] ** 2 + q_vel * x[:, IDX_VEL] ** 2 + r_u * u * u
        if t == 0:
            first_stage = stage.detach()
        cost = cost + disc * stage.mean()
        effort = effort + (u * u).mean()
        x = x + dt * ctrl.dyn.f(x, u)
        # Keep the explicit-Euler rollout inside the physical envelope. An
        # early-training operator can drive the state far enough out that the
        # exponential efficiency term underflows and the gradient dies; this
        # bounds the trajectory without hiding a genuine divergence, because
        # the tracking cost above still sees the excursion.
        x = torch.clamp(x, -1e4, 1e4)
        disc *= gamma

    # Learned terminal cost-to-go closes the horizon. disc == gamma^H here.
    # The running sum is averaged to a per-step scale for gradient conditioning;
    # the terminal is the discounted cost-to-go from the endpoint, given its own
    # weight w_term rather than being folded into the same 1/horizon average. It
    # was folding it in that starved the endpoint pull -- the terminal has to be
    # strong enough to make the operator care about where the rollout *ends*,
    # which is exactly the long-horizon foresight LQR gets for free.
    terminal_value = ctrl.terminal_cost(x)
    # Two terminal terms with distinct jobs:
    #  - terminal_q * (pos^2 + 0.2 vel^2): a fixed quadratic anchor, the
    #    known-good LQR-style endpoint penalty. It guarantees the endpoint pull
    #    never collapses while the learned value head is still calibrating.
    #  - w_term * gamma^H * V_inf: the learned infinite-horizon correction on top
    #    of that quadratic, capturing the nonlinear tail the quadratic misses
    #    (thermal/wear-dependent cost-to-go the LQR terminal cannot see).
    quad_terminal = (x[:, IDX_POS] ** 2 + 0.2 * x[:, IDX_VEL] ** 2).mean()
    cost = (
        cost / horizon
        + terminal_q * quad_terminal
        + w_term * disc * terminal_value.mean()
    )
    return cost, x, first_stage


def lyapunov_loss(ctrl: CompoundOperatorController, x: torch.Tensor, kernels):
    """Strict decay-violation penalty on the unprojected command."""
    z, c = AgingMotorDynamics.split(x)
    z = z.requires_grad_(True)
    V = ctrl.lyapunov(z, c)
    (gV,) = torch.autograd.grad(V.sum(), z, create_graph=True, retain_graph=True)

    u_raw = ctrl.raw_action(x, kernels=kernels)
    drift, gz = ctrl.dyn.drift_and_input_z(x)
    Vdot = (gV * (drift + gz * u_raw.unsqueeze(-1))).sum(-1)

    margin = Vdot + ctrl.alpha * V

    # Normalise by V. The unnormalised penalty relu(Vdot + alpha V) has a
    # degenerate minimiser: both terms scale with V, so the cheapest way to
    # drive the penalty to zero is to shrink V itself rather than to improve the
    # control. The structural floor V >= eps ||z||^2 stops V reaching zero but
    # not from collapsing onto that floor, and the floor is a terrible
    # certificate -- its gradient points along z, which a single actuator has
    # almost no authority over, so grad_z V . g_z goes to ~1e-5 and the
    # projection divides by nothing. Dividing by V makes the penalty
    # scale-invariant and removes the incentive entirely.
    # Penalise only violations beyond the practical-stability relaxation, so the
    # training target matches the relaxed condition the projection enforces.
    penalty = (torch.relu(margin - ctrl.relax) / (V.detach() + 1e-3)).mean()
    rate = (margin > ctrl.relax).double().mean()
    return penalty, rate, V.detach(), margin.detach()


def terminal_td_loss(
    ctrl: CompoundOperatorController,
    x_start: torch.Tensor,
    stage_cost: torch.Tensor,
    gamma: float,
    dt: float,
):
    """One-step temporal-difference regression for the terminal cost-to-go.

    The cost-to-go obeys the Bellman relation
        V_inf(x_t) = c(x_t, u_t) + gamma V_inf(x_{t+1}).
    We fit the online network to a bootstrap target formed from the *target*
    network at the next state:
        y = c(x_0, u_0) + gamma V_target(x_1),
        L_TD = ( V_online(x_0) - stop_grad(y) )^2.

    Using the slow Polyak-averaged V_target for y rather than the online net is
    the standard fix for the moving-target instability: the regression target
    drifts at rate tau per step, so the online estimate is chasing something
    approximately fixed. Both V networks are structurally >= 0 and zero at the
    equilibrium, so the fit cannot wander into negative cost-to-go.

    The successor x1 is one rollout step (dt = dt_train) from x_start under the
    current policy, matching the discretisation the rollout itself uses, and
    stage_cost is that same first step's cost. That keeps the TD target a
    genuine one-step bootstrap consistent with how V_inf is consumed at the
    rollout boundary.
    """
    with torch.no_grad():
        # First-step successor under the current policy, no policy gradient.
        u0 = ctrl.raw_action(x_start)
        x1 = x_start + dt * ctrl.dyn.f(x_start, u0)
        target = stage_cost + gamma * ctrl.terminal_target(x1)
    pred = ctrl.terminal_cost(x_start)
    return ((pred - target) ** 2).mean()


def train(
    iters: int = 250,
    batch: int = 32,
    horizon: int = 16,
    dt_train: float = 0.06,
    lr: float = 2e-3,
    lambda_lyap: float = 30.0,
    tracking_weight: float = 20.0,
    alpha: float = 0.5,
    gamma: float = 0.97,
    tau: float = 0.005,
    w_td: float = 0.05,
    onpolicy_every: int = 10,
    seed: int = 0,
    out: str = DEFAULT_CKPT,
    verbose: bool = True,
    resume: bool = False,
):
    configure_torch(seed=seed)

    params = SystemParams()
    dyn = AgingMotorDynamics(params)
    ctrl = CompoundOperatorController(dynamics=dyn, alpha=alpha, u_max=params.u_max)
    ctrl.train()

    lqr = LQRController(dynamics=dyn, u_max=params.u_max, u_min=params.u_min)
    K = torch.as_tensor(lqr.K, dtype=DTYPE)

    opt = torch.optim.Adam(ctrl.parameters(), lr=lr)

    # Resume support. Long CPU runs get interrupted, so training is chunkable:
    # model, optimizer and history all round-trip, and the LR schedule is
    # anchored to total iterations completed rather than to this chunk.
    hist = []
    if resume and os.path.exists(out):
        prev = torch.load(out, map_location="cpu", weights_only=False)
        ctrl.load_state_dict(prev["state_dict"])
        if "optim" in prev:
            opt.load_state_dict(prev["optim"])
        hist = prev.get("history", [])
        ctrl.train()
        if verbose:
            print(f"resumed from {out} at iteration {len(hist)}")

    done0 = len(hist)
    total = done0 + iters

    # Reseed by global progress. Without this every resumed chunk replays the
    # identical minibatch sequence from the start of the stream, so a 3-chunk
    # run of 300 updates would only ever see the first chunk's batches.
    torch.manual_seed(seed + 9973 * done0)

    def lr_at(step: int) -> float:
        """Cosine decay keyed to global progress, floored at 5% of the peak.

        Written out rather than using CosineAnnealingLR because the scheduler
        carries its position in mutable state, and replaying that state across a
        resume means either serialising it or stepping it forward in a loop that
        PyTorch warns about. A pure function of the step number has neither
        problem.
        """
        frac = step / max(1, total - 1)
        return lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac)))

    pool = sample_training_states(8192, seed=seed + 1)
    # On-policy (DAgger-style) aggregation buffer. Refilled every
    # `onpolicy_every` iterations with states the CURRENT controller visits in
    # closed loop, so the tracking and feasibility losses are computed where the
    # policy actually operates, not only on the offline pool. Empty until the
    # first aggregation.
    onpolicy = None

    def sample_states(n):
        """Draw n training states; once the on-policy buffer exists, half come
        from it and half from the offline pool."""
        if onpolicy is not None and onpolicy.shape[0] > 0:
            n_on = n // 2
            i_on = torch.randint(0, onpolicy.shape[0], (n_on,))
            i_off = torch.randint(0, pool.shape[0], (n - n_on,))
            return torch.cat([onpolicy[i_on], pool[i_off]], dim=0)
        return pool[torch.randint(0, pool.shape[0], (n,))].clone()

    t0 = time.time()

    def save(path: str):
        torch.save(
            {
                "state_dict": ctrl.state_dict(),
                "optim": opt.state_dict(),
                "alpha": alpha,
                "u_max": params.u_max,
                "history": hist,
                "params": params.__dict__,
                "iters_done": len(hist),
            },
            path,
        )

    for it in range(done0, total):
        # Schedules are keyed to global progress, not progress within a chunk,
        # so resuming does not reset the loss-weight annealing.
        frac = it / max(1, total - 1)
        for group in opt.param_groups:
            group["lr"] = lr_at(it)
        # Rehearsal decays to a floor rather than to nothing. LQR really is
        # near-optimal on the cold, unworn plant it was designed for, so a
        # standing pull toward it keeps the operator aggressive in the nominal
        # regime; the operator earns its keep by deviating where the plant has
        # drifted away from that design point, not everywhere.
        w_imit = 2.0 * math.exp(-4.0 * frac) + 0.15
        # Certificate shaping is NOT decayed. Letting it decay hands the ICNN
        # back the freedom to collapse onto its quadratic floor late in
        # training, which is exactly the failure this loss exists to prevent.
        w_shape = 0.5

        # On-policy aggregation: after a short warmup, every `onpolicy_every`
        # iterations refresh the buffer with states the current policy visits in
        # closed loop, capped to the most recent ~4500.
        if onpolicy_every and it >= 30 and it % onpolicy_every == 0:
            new_states = collect_onpolicy(ctrl, dyn, params, seed=seed + it)
            if new_states.shape[0] > 0:
                onpolicy = (new_states if onpolicy is None
                            else torch.cat([onpolicy, new_states], dim=0))
                if onpolicy.shape[0] > 4500:
                    onpolicy = onpolicy[-4500:]
                if verbose:
                    print(f"  [onpolicy] it {it}: +{new_states.shape[0]} states, "
                          f"buffer {onpolicy.shape[0]}", flush=True)

        x_roll = sample_states(batch).clone()
        # Rollouts start closer to the operating envelope than the raw pool.
        x_roll[:, IDX_POS] *= 0.8
        x_roll[:, IDX_VEL] *= 0.6

        kernels = ctrl.operator.build_kernels()

        # --- tracking (with learned terminal cost) --------------------- #
        l_track, x_end, first_stage = rollout_loss(
            ctrl, x_roll, horizon, dt_train, kernels, gamma=gamma, q_pos=tracking_weight
        )

        # --- terminal-cost TD regression ------------------------------- #
        # Trained on the rollout start states against a slow-target bootstrap.
        # Detached from the policy graph -- the value head learns to predict the
        # cost-to-go, it does not push gradients back into the operator here.
        l_td = terminal_td_loss(ctrl, x_roll.detach(), first_stage, gamma, dt_train)

        # Lyapunov / rehearsal states: half drawn from the broad offline pool,
        # half taken from where the current closed loop actually ended up.
        # Penalising violations only on the offline pool is the classic trap --
        # the violation rate on random states goes to zero while the rate along
        # real trajectories stays high, because those are different
        # distributions. Mixing in on-policy states closes that gap.
        half = batch // 2
        x_lyap = torch.cat([sample_states(batch - half), x_end.detach()[:half]], dim=0)

        # --- rehearsal against LQR ------------------------------------- #
        z_l, _ = AgingMotorDynamics.split(x_lyap)
        u_lqr = torch.clamp(-(z_l @ K), -params.u_max, params.u_max)
        u_op = ctrl.raw_action(x_lyap, kernels=kernels)
        l_imit = ((u_op - u_lqr) ** 2).mean() / params.u_max**2

        # --- Lyapunov violation ---------------------------------------- #
        l_lyap, viol_rate, V_val, margin = lyapunov_loss(ctrl, x_lyap, kernels)

        # --- certificate shaping --------------------------------------- #
        z_s = z_l.detach()
        c_s = x_lyap[:, 2:4]
        V_s = ctrl.lyapunov(z_s, c_s)
        V_ref = reference_storage(z_s, params)
        l_shape = ((V_s - V_ref) ** 2).mean() / (V_ref.pow(2).mean() + 1e-8)

        loss = (
            l_track
            + w_imit * l_imit
            + lambda_lyap * l_lyap
            + w_shape * l_shape
            + w_td * l_td
        )

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ctrl.parameters(), 5.0)
        opt.step()

        # Preserve ICNN non-negativity in the parameters themselves.
        ctrl.lyapunov.project_weights()
        # Polyak-average the terminal-cost target after the online step.
        ctrl.update_terminal_target(tau=tau)

        rec = {
            "iter": it,
            "loss": loss.item(),
            "track": l_track.item(),
            "imit": l_imit.item(),
            "lyap": l_lyap.item(),
            "shape": l_shape.item(),
            "td": l_td.item(),
            "viol_rate": viol_rate.item(),
            "V_mean": V_val.mean().item(),
        }
        hist.append(rec)

        if verbose and (it % 20 == 0 or it == total - 1):
            print(
                f"[{it:4d}/{total}] loss {rec['loss']:9.4f} | track {rec['track']:8.4f} "
                f"| imit {rec['imit']:6.3f} | shape {rec['shape']:6.3f} | lyap {rec['lyap']:8.5f} "
                f"| td {rec['td']:8.4f} "
                f"| viol {rec['viol_rate']*100:5.1f}% | V {rec['V_mean']:7.3f} "
                f"| {time.time()-t0:6.1f}s"
            )

        # Periodic checkpoint. Long CPU runs get interrupted, and losing 10
        # minutes of training to a stopped shell is avoidable.
        if it % 25 == 24:
            save(out)

    ctrl.eval()
    save(out)
    if verbose:
        print(f"\nsaved checkpoint -> {out}")
        print("ICNN structural check:")
        for k, v in check_convexity(ctrl.lyapunov).items():
            print(f"  {k:24s}: {v:.3e}")
    return ctrl, hist


def load_controller(path: str = DEFAULT_CKPT, dynamics: AgingMotorDynamics | None = None):
    """Rebuild a trained controller from a checkpoint."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    params = SystemParams(**ckpt["params"])
    print(f"  checkpoint trained for {ckpt.get('iters_done', '?')} iterations")
    dyn = dynamics or AgingMotorDynamics(params)
    ctrl = CompoundOperatorController(
        dynamics=dyn, alpha=ckpt["alpha"], u_max=ckpt["u_max"]
    )
    ctrl.load_state_dict(ckpt["state_dict"])
    ctrl.eval()
    return ctrl


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train the compound operator controller.")
    ap.add_argument("--iters", type=int, default=250)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--horizon", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--lambda-lyap", type=float, default=30.0)
    ap.add_argument("--tracking-weight", type=float, default=20.0)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--gamma", type=float, default=0.97, help="TD / rollout discount")
    ap.add_argument("--tau", type=float, default=0.005, help="Polyak rate for the value target")
    ap.add_argument("--w-td", type=float, default=0.05, help="terminal-cost TD loss weight")
    ap.add_argument("--onpolicy-every", type=int, default=10,
                    help="on-policy aggregation period in iterations (0 disables)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default=DEFAULT_CKPT)
    ap.add_argument("--resume", action="store_true",
                    help="continue from the checkpoint at --out (chunked training)")
    a = ap.parse_args()
    train(
        resume=a.resume,
        iters=a.iters,
        batch=a.batch,
        horizon=a.horizon,
        lr=a.lr,
        lambda_lyap=a.lambda_lyap,
        tracking_weight=a.tracking_weight,
        alpha=a.alpha,
        gamma=a.gamma,
        tau=a.tau,
        w_td=a.w_td,
        onpolicy_every=a.onpolicy_every,
        seed=a.seed,
        out=a.out,
    )
