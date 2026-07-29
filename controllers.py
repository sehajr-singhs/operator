"""
controllers.py
==============

Three controllers with a common interface:

    ctrl.reset()
    u = ctrl.act(x)        # x is the measured 100-d state, u is a float torque

  1. PIDController               classical, anti-windup + filtered derivative
  2. LQRController               CARE solution on the linearised z-subsystem
  3. CompoundOperatorController  manifold -> graph operator -> Lyapunov projection

The interesting one is (3). The learned operator proposes u_raw; a closed-form
min-norm projection then repairs it, when needed, so that

    grad_z V(z; c)^T [ f_z(x, 0) + g_z(x) u ]  <=  -alpha V(z; c)

holds. Because f_z is exactly affine in u, the constraint is a single half-space
in a scalar variable, so the "QP" collapses to an analytical projection that is
differentiable everywhere and costs one dot product. No solver in the loop.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.linalg
import torch
import torch.nn as nn

from environment import (
    AgingMotorDynamics,
    SystemParams,
    STATE_DIM,
    Z_DIM,
    C_DIM,
    IDX_POS,
    IDX_VEL,
    IDX_TEMP,
    IDX_WEAR,
    IDX_LAT0,
    DTYPE,
)
from models import (
    ManifoldProjection,
    GraphNeuralOperator,
    InputConvexLyapunovNet,
    NeuralTerminalCost,
)


# --------------------------------------------------------------------------- #
# 1. PID
# --------------------------------------------------------------------------- #
class PIDController:
    """Position-loop PID with integral anti-windup and a filtered derivative.

    - Integral term is clamped to `i_limit` and additionally back-calculated
      when the output saturates, so a long saturated transient cannot charge
      the integrator.
    - Derivative is taken on the measurement (not the error) and passed through
      a first-order low-pass with time constant `tau_d`, which is what keeps it
      usable under the sensor noise of scenario C.
    """

    name = "PID"

    def __init__(
        self,
        kp: float = 14.0,
        ki: float = 6.0,
        kd: float = 3.2,
        dt: float = 0.005,
        u_max: float = 12.0,
        u_min: float = -12.0,
        i_limit: float = 6.0,
        tau_d: float = 0.05,
        setpoint: float = 0.0,
    ):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.dt = dt
        self.u_max = u_max
        self.u_min = u_min
        self.i_limit = i_limit
        self.tau_d = tau_d
        self.setpoint = setpoint
        self.reset()

    def reset(self):
        self.integral = 0.0
        self.d_filt = 0.0
        self.prev_meas = None

    def act(self, x) -> float:
        x = np.asarray(x, dtype=np.float64)
        meas = float(x[IDX_POS])
        err = self.setpoint - meas

        if self.prev_meas is None:
            self.prev_meas = meas
        raw_d = (meas - self.prev_meas) / self.dt
        self.prev_meas = meas

        # First-order low-pass on the derivative of the measurement.
        a = self.dt / (self.tau_d + self.dt)
        self.d_filt += a * (raw_d - self.d_filt)

        # Conditional integration: provisionally integrate, but if the loop is
        # saturated and the error would only wind the integrator further into the
        # rail, freeze it (undo this step). If saturated while recovering, back-
        # calculate the whole unrealised command out of the integrator.
        prev_integral = self.integral
        self.integral += err * self.dt
        self.integral = float(np.clip(self.integral, -self.i_limit, self.i_limit))

        u_unsat = self.kp * err + self.ki * self.integral - self.kd * self.d_filt
        u = float(np.clip(u_unsat, self.u_min, self.u_max))

        if u != u_unsat:                       # actuator saturated this step
            pushing_in = (u_unsat > self.u_max and err > 0) or (
                u_unsat < self.u_min and err < 0)
            if pushing_in:
                self.integral = prev_integral          # freeze
            elif self.ki > 0:
                self.integral -= (u_unsat - u) / self.ki   # full back-calculation
                self.integral = float(
                    np.clip(self.integral, -self.i_limit, self.i_limit))
        return u


# --------------------------------------------------------------------------- #
# 2. LQR
# --------------------------------------------------------------------------- #
class LQRController:
    """Infinite-horizon LQR on the linearised regulated subsystem.

    The plant is linearised by first-order Taylor expansion at the *nominal*
    equilibrium (z = 0, T = ambient, W = 0) using central finite differences.
    That nominal point is exactly the assumption the benchmark then violates in
    scenarios B and C: efficiency eta(x) multiplies the input column, so a gain
    computed at eta = 1 under-actuates by 3-5x once the machine is hot and worn.

    Temperature and wear are excluded from the LQR state. Wear is a pure
    integrator with no stabilising feedback path, which makes the full 100-state
    pair (A, B) unstabilisable and the CARE unsolvable. Dropping it is the
    honest reduction, not a convenience.
    """

    name = "LQR"

    def __init__(
        self,
        dynamics: AgingMotorDynamics | None = None,
        q_pos: float = 60.0,
        q_vel: float = 4.0,
        q_lat: float = 0.05,
        r: float = 0.05,
        u_max: float = 12.0,
        u_min: float = -12.0,
        nominal_temp: float | None = None,
        nominal_wear: float = 0.0,
    ):
        self.dyn = dynamics or AgingMotorDynamics()
        self.u_max = u_max
        self.u_min = u_min
        p = self.dyn.p
        self.temp0 = p.temp_ambient if nominal_temp is None else nominal_temp
        self.wear0 = nominal_wear

        A, B = self._linearise()
        Q = np.diag([q_pos, q_vel] + [q_lat] * (Z_DIM - 2))
        R = np.array([[r]])

        try:
            P = scipy.linalg.solve_continuous_are(A, B, Q, R)
        except Exception:
            # Regularised fallback: shift the spectrum so any marginal
            # uncontrollable mode becomes strictly stable, then re-solve.
            P = scipy.linalg.solve_continuous_are(A - 1e-3 * np.eye(Z_DIM), B, Q, R)

        self.A, self.B, self.P = A, B, P
        self.K = np.linalg.solve(R, B.T @ P).reshape(-1)   # [98]
        cl = A - B @ self.K.reshape(1, -1)
        self.closed_loop_eigs = np.linalg.eigvals(cl)

    def _nominal_state(self) -> torch.Tensor:
        x = torch.zeros(1, STATE_DIM, dtype=DTYPE)
        x[0, IDX_TEMP] = self.temp0
        x[0, IDX_WEAR] = self.wear0
        return x

    def _linearise(self, h: float = 1e-6):
        """Central-difference Jacobians of the z-subsystem at the nominal point."""
        x0 = self._nominal_state()
        u0 = torch.zeros(1, dtype=DTYPE)

        z_slots = [IDX_POS, IDX_VEL] + list(range(IDX_LAT0, STATE_DIM))
        A = np.zeros((Z_DIM, Z_DIM))
        for j, slot in enumerate(z_slots):
            xp, xm = x0.clone(), x0.clone()
            xp[0, slot] += h
            xm[0, slot] -= h
            with torch.no_grad():
                d = (self.dyn.f_z(xp, u0) - self.dyn.f_z(xm, u0)) / (2 * h)
            A[:, j] = d.squeeze(0).numpy()

        with torch.no_grad():
            d = (self.dyn.f_z(x0, u0 + h) - self.dyn.f_z(x0, u0 - h)) / (2 * h)
        B = d.squeeze(0).numpy().reshape(Z_DIM, 1)
        return A, B

    def reset(self):
        pass

    def act(self, x) -> float:
        x = np.asarray(x, dtype=np.float64)
        z = np.concatenate([x[:2], x[IDX_LAT0:]])
        u = -float(self.K @ z)
        return float(np.clip(u, self.u_min, self.u_max))


# --------------------------------------------------------------------------- #
# 3. Compound AI operator controller
# --------------------------------------------------------------------------- #
@dataclass
class ProjectionStats:
    """Per-step diagnostics from the safety layer."""

    u_raw: float = 0.0
    u_safe: float = 0.0
    V: float = 0.0
    Vdot: float = 0.0
    margin: float = 0.0        # sub-manifold margin  grad_z V . f_z + alpha V  (<= 0)
    projected: bool = False    # did the raw command violate the constraint?
    certified: bool = False    # does the *applied* command satisfy it (sub-manifold)?
    # Full-state audit: the sub-manifold decay condition holds V frozen in the
    # context c = (T, W). The honest 100-state rate adds the context-drift term
    # grad_c V . c_dot. It is computable, so it is reported rather than assumed
    # negligible. `certified_full` requires the audited rate <= 0 as well.
    margin_full: float = 0.0
    context_drift: float = 0.0
    certified_full: bool = False


class CompoundOperatorController(nn.Module):
    """Manifold embedding -> graph neural operator -> Lyapunov safety projection.

    `forward` is fully differentiable end to end (including the projection), so
    the same code path is used for training rollouts and for deployment.
    """

    name = "NeuralOperator"

    def __init__(
        self,
        dynamics: AgingMotorDynamics | None = None,
        embed_dim: int = 128,
        gno_channels: int = 8,
        gno_depth: int = 3,
        alpha: float = 0.5,
        u_max: float = 12.0,
        u_min: float | None = None,
        reg: float = 1e-12,
        backoff: float = 1e-6,
        relax: float = 1e-4,
    ):
        super().__init__()
        self.dyn = dynamics or AgingMotorDynamics()
        self.alpha = alpha
        self.u_max = u_max
        self.u_min = -u_max if u_min is None else u_min
        self.reg = reg
        self.backoff = backoff
        # Practical-stability relaxation. The enforced (and certified) decay
        # condition is grad_z V . f_z + alpha V <= relax rather than <= 0. relax > 0
        # gives ultimate boundedness to a ball of radius ~ relax/alpha instead of
        # asymptotic convergence to the origin, and stops the projection
        # chattering against sub-relax violations from sensor quantization noise.
        # It is a genuinely weaker guarantee and is labelled as such wherever the
        # certification rate is reported (manuscript Section 6).
        self.relax = relax

        self.manifold = ManifoldProjection(embed_dim=embed_dim)
        self.operator = GraphNeuralOperator(
            n_nodes=embed_dim, channels=gno_channels, depth=gno_depth, u_max=u_max
        )
        self.lyapunov = InputConvexLyapunovNet(z_dim=Z_DIM, c_dim=C_DIM)
        # Infinite-horizon terminal cost, and its Polyak-averaged target twin.
        # Only the online copy takes gradients; the target is updated by EMA in
        # the training loop and used to form the bootstrap. Both live on the
        # controller so they serialize with the checkpoint and move devices
        # together.
        self.terminal_cost = NeuralTerminalCost(state_dim=STATE_DIM)
        self.terminal_target = NeuralTerminalCost(state_dim=STATE_DIM)
        self.terminal_target.load_state_dict(self.terminal_cost.state_dict())
        for p in self.terminal_target.parameters():
            p.requires_grad_(False)
        self.last: ProjectionStats = ProjectionStats()

    @torch.no_grad()
    def update_terminal_target(self, tau: float = 0.005):
        """Polyak (EMA) update of the target terminal-cost network.

        theta_target <- (1 - tau) theta_target + tau theta_online.
        A slow target is what keeps TD bootstrapping from chasing its own tail:
        the regression target moves at rate tau, so the online estimate sees an
        approximately fixed target within any short window.
        """
        for pt, po in zip(self.terminal_target.parameters(), self.terminal_cost.parameters()):
            pt.mul_(1.0 - tau).add_(tau * po)
        for bt, bo in zip(self.terminal_target.buffers(), self.terminal_cost.buffers()):
            bt.copy_(bo)

    # ------------------------------------------------------------------ #
    def raw_action(self, x: torch.Tensor, kernels=None) -> torch.Tensor:
        """Unconstrained operator command u_raw. x: [B, 100] -> [B]

        The command is *anchored at the equilibrium*:

            u(x) = net(x) - net(x_eq(c))

        where x_eq holds the same context (T, W) but has the regulated
        coordinates zeroed. This forces u = 0 whenever z = 0, exactly, for every
        context and every parameter value.

        This is not a refinement, it is what makes the controller able to settle
        at all. LQR converges to the origin because the origin is structurally an
        equilibrium of A - BK; a learned policy has no such property, and a
        residual u(0) != 0 of even a fraction of a newton-metre parks the plant
        at a nonzero position where that bias balances the restoring torque. The
        symptom is a controller with excellent overshoot numbers that never
        settles. Subtracting the network's own equilibrium output is the same
        trick the ICNN uses to pin V(0) = 0, applied to the policy.

        Both passes go through the network as one batch, since at these batch
        sizes the cost is dominated by op dispatch rather than arithmetic.
        """
        n = x.shape[0]
        x_eq = torch.cat(
            [
                torch.zeros_like(x[:, :2]),     # position, velocity -> 0
                x[:, 2:4],                      # temperature, wear preserved
                torch.zeros_like(x[:, 4:]),     # latent -> 0
            ],
            dim=-1,
        )
        u = self.operator(self.manifold(torch.cat([x, x_eq], dim=0)), kernels=kernels)
        return torch.clamp(u[:n] - u[n:], self.u_min, self.u_max)

    def project(self, x: torch.Tensor, u_raw: torch.Tensor, create_graph: bool = False):
        """Min-norm repair of u_raw onto the Lyapunov decay half-space.

        The constraint is  a * u + b <= 0  with
            a = grad_z V . g_z(x)          (control authority on V)
            b = grad_z V . f_z(x, 0) + alpha V
        The min-norm feasible point is the classic scalar projection
            u* = u_raw - a * relu(a u_raw + b + delta) / (a^2 + reg)
        The `reg` term is a Tikhonov guard for the case a -> 0, i.e. the input
        is momentarily orthogonal to grad V and no torque can enforce decay.
        That case is not silently swallowed: `certified` in the returned stats
        goes False and the benchmark reports the rate.

        `delta = backoff * (1 + |b|)` is a strict-interior back-off, and it is
        not decoration. Projecting onto the boundary exactly puts the result at
        margin == 0 up to rounding, so roughly half of all projected steps would
        report as uncertified purely from float noise. Aiming a relative 1e-6
        inside makes the certification test measure control authority, which is
        what it is supposed to measure, instead of measuring round-off.
        """
        z, c = AgingMotorDynamics.split(x)
        if create_graph:
            # z may be a non-leaf here (x carries the policy's graph), and
            # requires_grad_ is only legal on leaves. If it already requires
            # grad, autograd.grad can differentiate through it as is; if it does
            # not, it was built from grad-free inputs and is therefore a leaf.
            if not z.requires_grad:
                z.requires_grad_(True)
        else:
            z = z.detach().requires_grad_(True)
        with torch.enable_grad():
            V = self.lyapunov(z, c)
            (gV,) = torch.autograd.grad(
                V.sum(), z, create_graph=create_graph, retain_graph=True
            )
        if not create_graph:
            V = V.detach()
            gV = gV.detach()

        drift, gz = self.dyn.drift_and_input_z(x)
        a = (gV * gz).sum(-1)
        b = (gV * drift).sum(-1) + self.alpha * V

        delta = self.backoff * (1.0 + b.abs())
        # Repair only violations that exceed the practical-stability relaxation:
        # drive a u + b to just inside `relax`, not to just inside 0.
        violation = torch.relu(a * u_raw + b + delta - self.relax)

        # Scale-aware Tikhonov term. The repair a * viol / (a^2 + reg) peaks at
        # viol / (2 sqrt(reg)) over a, so choosing sqrt(reg) >= |b| / (2 u_max)
        # bounds the repair by roughly the actuator range. Without this, a state
        # where the input is nearly orthogonal to grad V (a -> 0) produces an
        # enormous correction that saturates the actuator and destabilises the
        # plant -- the safety layer doing more damage than the thing it guards
        # against. A correction larger than the actuator range is meaningless
        # anyway, so bounding it costs nothing real.
        reg = self.reg + (b.abs() / (2.0 * self.u_max)) ** 2
        u_safe = u_raw - a * violation / (a * a + reg)
        u_safe = torch.clamp(u_safe, self.u_min, self.u_max)

        # Recompute the true margin with the command that will actually be
        # applied, including saturation. This is the number that decides
        # whether the step was certified.
        margin = a * u_safe + b
        return u_safe, {
            "V": V,
            "Vdot": a * u_safe + b - self.alpha * V,
            "margin": margin,
            "a": a,
            "b": b,
            "violated": violation > 0,
            "certified": margin <= self.relax,
        }

    def forward(self, x: torch.Tensor, create_graph: bool = False, kernels=None):
        u_raw = self.raw_action(x, kernels=kernels)
        u_safe, info = self.project(x, u_raw, create_graph=create_graph)
        info["u_raw"] = u_raw
        return u_safe, info

    @torch.no_grad()
    def audit_full_decay(self, x: torch.Tensor, u: torch.Tensor):
        """Full 100-state decay audit of the applied command.

        The certified quantity is the sub-manifold rate
            m_z = grad_z V . f_z(x, u) + alpha V,
        which holds the context c = (T, W) frozen. Along the real trajectory c
        also moves, so the true rate of V is
            dV/dt = grad_z V . f_z + grad_c V . c_dot,
        and the honest decay condition is dV/dt + alpha V <= 0.

        grad_c V is taken through the SAME network with c as the differentiated
        argument, and c_dot = (T_dot, W_dot) is read straight from the plant.
        W_dot >= 0 always, so this term is exactly the wear penalty the
        sub-manifold restriction sets aside; measuring it quantifies what the
        restriction costs instead of asserting it is zero.
        """
        z, c = AgingMotorDynamics.split(x)
        z = z.detach().requires_grad_(True)
        c = c.detach().requires_grad_(True)
        with torch.enable_grad():
            V = self.lyapunov(z, c)
            gz, gc = torch.autograd.grad(V.sum(), [z, c], retain_graph=False)

        fz = self.dyn.f_z(x, u)
        cdot = self.dyn.f(x, u)[..., 2:4]                 # (T_dot, W_dot)
        rate = (gz * fz).sum(-1)
        context_drift = (gc * cdot).sum(-1)
        margin_full = rate + context_drift + self.alpha * V
        return {
            "margin_full": margin_full,
            "context_drift": context_drift,
            "certified_full": margin_full <= self.relax,
        }

    # ------------------------------------------------------------------ #
    # deployment interface
    # ------------------------------------------------------------------ #
    def reset(self):
        self.last = ProjectionStats()

    def act(self, x) -> float:
        was_training = self.training
        if was_training:
            self.eval()
        xt = torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=DTYPE).unsqueeze(0)
        with torch.no_grad():
            u_raw = self.raw_action(xt)
        u_safe, info = self.project(xt, u_raw, create_graph=False)
        audit = self.audit_full_decay(xt, u_safe)

        self.last = ProjectionStats(
            u_raw=float(u_raw[0]),
            u_safe=float(u_safe[0]),
            V=float(info["V"][0]),
            Vdot=float(info["Vdot"][0]),
            margin=float(info["margin"][0]),
            projected=bool(info["violated"][0]),
            certified=bool(info["certified"][0]),
            margin_full=float(audit["margin_full"][0]),
            context_drift=float(audit["context_drift"][0]),
            certified_full=bool(audit["certified_full"][0]),
        )
        if was_training:
            self.train()
        return float(u_safe[0])


def make_controllers(dyn: AgingMotorDynamics, params: SystemParams, operator=None):
    """Convenience factory used by benchmark.py."""
    ctrls = [
        PIDController(dt=params.dt, u_max=params.u_max, u_min=params.u_min),
        LQRController(dynamics=dyn, u_max=params.u_max, u_min=params.u_min),
    ]
    if operator is not None:
        ctrls.append(operator)
    return ctrls


if __name__ == "__main__":
    from environment import AgingMotorEnv, configure_torch

    configure_torch(seed=0)
    p = SystemParams()
    dyn = AgingMotorDynamics(p)

    lqr = LQRController(dynamics=dyn)
    print(f"LQR gain norm       : {np.linalg.norm(lqr.K):.3f}")
    print(f"LQR k_pos, k_vel    : {lqr.K[0]:.3f}, {lqr.K[1]:.3f}")
    print(f"max closed-loop Re  : {lqr.closed_loop_eigs.real.max():.4f}")

    op = CompoundOperatorController(dynamics=dyn)
    env = AgingMotorEnv(p, scenario="B", seed=0)
    x, _ = env.reset()
    for c in [PIDController(dt=p.dt, u_max=p.u_max), lqr, op]:
        c.reset()
        u = c.act(x)
        print(f"{c.name:16s} u = {u:+.4f}")
    print(f"operator stats      : {op.last}")
