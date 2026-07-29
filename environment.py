"""
environment.py
==============

High-dimensional aging-actuator plant used throughout this package.

The plant is a single-input, 100-state continuous-time system:

    x[0]      angular position          (rad)          -- primary tracking state
    x[1]      angular velocity          (rad/s)        -- primary velocity state
    x[2]      winding temperature T     (deg C)        -- thermal state
    x[3]      structural wear factor W  (dimensionless)-- monotone, never decreases
    x[4:100]  latent cross-coupling states            -- unmodeled distributed physics

Torque efficiency collapses exponentially with thermal excess and accumulated
wear, so the input matrix B(x) is state dependent. That is the whole point of the
benchmark: a static LQR gain computed at the cold, unworn equilibrium loses
authority exactly when the plant needs it most.

Design notes that matter downstream
-----------------------------------
1. The dynamics are written once, in batched torch, in `AgingMotorDynamics.f`.
   The gym-style `AgingMotorEnv` integrates that same function with RK4, so the
   model-based controller and the simulator can never drift apart.

2. The state splits into a *regulated* part z and a *context* part c:

       z = [pos, vel, latent...]   (98 dims)  -> origin is an equilibrium
       c = [T, W]                  (2 dims)   -> T relaxes to ambient, W is monotone

   Wear is monotonically increasing, so no Lyapunov function of the full state
   can decrease. Wear and temperature are therefore treated as slowly-varying
   scheduling variables and enter the Lyapunov network through a
   partially-input-convex path (see models.InputConvexLyapunovNet). The decay
   condition is enforced on the z-subsystem only. This is stated explicitly
   rather than hidden, because it is the one place where the "hard guarantee"
   is a guarantee about a subsystem and not about all 100 states.

3. f is affine in u on the z-subsystem: only the velocity channel sees the
   input. That makes the control-barrier-style projection in controllers.py an
   exact analytical min-norm solve rather than an iterative QP.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------------------------------------------------------- #
# State layout
# --------------------------------------------------------------------------- #
STATE_DIM = 100
IDX_POS = 0
IDX_VEL = 1
IDX_TEMP = 2
IDX_WEAR = 3
IDX_LAT0 = 4
LATENT_DIM = STATE_DIM - IDX_LAT0            # 96

Z_INDEX = [IDX_POS, IDX_VEL] + list(range(IDX_LAT0, STATE_DIM))
C_INDEX = [IDX_TEMP, IDX_WEAR]
Z_DIM = len(Z_INDEX)                         # 98
C_DIM = len(C_INDEX)                         # 2

DTYPE = torch.float64


def configure_torch(threads: int | None = None, seed: int | None = None):
    """Set global torch runtime options for this workload.

    Every tensor here is small (batch 64, widths 8-256). At that size the
    intra-op thread pool costs far more in synchronisation than it recovers in
    arithmetic -- measured on a 14-thread CPU, a 64x256x256 float64 matmul runs
    2.5 ms on one thread and 17 ms on fourteen. Single-threaded is the correct
    default; override with NOC_THREADS if you are running a much larger batch.
    """
    import os

    if threads is None:
        threads = int(os.environ.get("NOC_THREADS", "1"))
    torch.set_num_threads(max(1, threads))
    torch.set_default_dtype(DTYPE)
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)


@dataclass
class SystemParams:
    """Physical constants. All SI-ish, temperatures in deg C."""

    dt: float = 0.005               # fast control period (s), 200 Hz loop
    dt_slow: float = 0.1            # slow thermal/wear update period (s), 10 Hz loop
    inertia: float = 1.0            # kg m^2
    damping: float = 0.35           # viscous friction
    stiffness: float = 2.5          # restoring torque coefficient, k*sin(theta)
    coulomb: float = 0.08           # dry friction magnitude
    coulomb_eps: float = 0.05       # tanh smoothing width for dry friction

    temp_ambient: float = 25.0      # deg C
    temp_cool: float = 0.35         # Newton cooling rate (1/s)
    temp_ohmic: float = 0.020       # heating per unit torque^2
    temp_friction: float = 0.015    # heating per unit vel^2

    wear_rate: float = 2.0e-5       # dW/dt = wear_rate * |vel| * T
    eta_temp: float = 0.020         # efficiency decay per deg C above ambient
    eta_wear: float = 0.90          # efficiency decay per unit wear

    lat_decay_min: float = 0.60     # latent eigenvalue spread
    lat_decay_max: float = 3.00
    lat_coupling: float = 0.06      # latent <-> latent nonlinear mixing
    lat_drive: float = 0.25         # mechanical -> latent forcing
    back_coupling: float = 0.35     # latent -> mechanical feedback
    thermo_mech: float = 0.010      # position/thermal cross term

    u_max: float = 12.0             # actuator torque saturation, upper (N m)
    u_min: float = -12.0            # actuator torque saturation, lower (N m)

    # Feedback-path hardware artifacts. The transport delay and dead-bands are
    # deterministic and present in every scenario (real sampled-data hardware
    # always has them); the stochastic noise/drift magnitudes are per-scenario,
    # see Scenario.
    sensor_delay_steps: int = 2     # transport delay in fast ticks (~10 ms at 200 Hz)
    deadband_pos: float = 0.002     # rad, ADC dead-band on the position reading
    deadband_vel: float = 0.004     # rad/s, ADC dead-band on the velocity reading
    seed: int = 7


class AgingMotorDynamics(nn.Module):
    """Batched, differentiable continuous-time dynamics xdot = f(x, u).

    Everything is a registered buffer so the object moves cleanly across
    devices and serializes with a checkpoint.
    """

    def __init__(self, params: SystemParams | None = None):
        super().__init__()
        self.p = params or SystemParams()
        g = torch.Generator().manual_seed(self.p.seed)

        # Latent relaxation rates: spread over a decade so the latent block has
        # both fast and slow modes.
        lam = torch.linspace(self.p.lat_decay_min, self.p.lat_decay_max, LATENT_DIM)
        lam = lam[torch.randperm(LATENT_DIM, generator=g)]

        # Sparse-ish latent mixing matrix, row-normalised so the nonlinear
        # coupling term can never overpower the diagonal relaxation.
        mix = torch.randn(LATENT_DIM, LATENT_DIM, generator=g, dtype=DTYPE)
        mask = (torch.rand(LATENT_DIM, LATENT_DIM, generator=g, dtype=DTYPE) < 0.08)
        mix = mix * mask
        mix = mix / (mix.abs().sum(dim=1, keepdim=True) + 1e-9)

        # Mechanical -> latent forcing and latent -> mechanical back reaction.
        drive_v = 0.20 * torch.randn(LATENT_DIM, generator=g, dtype=DTYPE)
        drive_p = 0.20 * torch.randn(LATENT_DIM, generator=g, dtype=DTYPE)
        back = torch.randn(LATENT_DIM, generator=g, dtype=DTYPE)
        back = back / back.norm()

        self.register_buffer("lam", lam.to(DTYPE))
        self.register_buffer("mix", mix)
        self.register_buffer("drive_v", drive_v)
        self.register_buffer("drive_p", drive_p)
        self.register_buffer("back", back)

        z_sel = torch.tensor(Z_INDEX, dtype=torch.long)
        c_sel = torch.tensor(C_INDEX, dtype=torch.long)
        self.register_buffer("z_sel", z_sel)
        self.register_buffer("c_sel", c_sel)

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def split(x: torch.Tensor):
        """Return (z, c) views of a batched state [B, 100]."""
        z = torch.cat([x[..., :2], x[..., IDX_LAT0:]], dim=-1)
        c = x[..., 2:4]
        return z, c

    @staticmethod
    def smooth_abs(v: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        return torch.sqrt(v * v + eps)

    def efficiency(self, x: torch.Tensor) -> torch.Tensor:
        """Torque transmission efficiency eta(x) in (0, 1]. Shape [B]."""
        p = self.p
        excess = F.softplus(x[..., IDX_TEMP] - p.temp_ambient, beta=0.5)
        wear = F.softplus(x[..., IDX_WEAR], beta=20.0)
        return torch.exp(-p.eta_temp * excess - p.eta_wear * wear)

    # ------------------------------------------------------------------ #
    # dynamics
    # ------------------------------------------------------------------ #
    def f(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """xdot for a batch of states.

        x : [B, 100]
        u : [B] or [B, 1]
        returns [B, 100]
        """
        p = self.p
        if u.dim() == 2:
            u = u.squeeze(-1)

        pos = x[..., IDX_POS]
        vel = x[..., IDX_VEL]
        temp = x[..., IDX_TEMP]
        lat = x[..., IDX_LAT0:]

        eta = self.efficiency(x)
        torque = eta * u
        excess = temp - p.temp_ambient

        back_reaction = lat @ self.back                       # [B]

        d_pos = vel
        d_vel = (
            torque
            - p.damping * vel
            - p.stiffness * torch.sin(pos)
            - p.coulomb * torch.tanh(vel / p.coulomb_eps)
            - p.thermo_mech * pos * excess
            + p.back_coupling * back_reaction
        ) / p.inertia

        d_temp = (
            -p.temp_cool * excess
            + p.temp_ohmic * torque * torque
            + p.temp_friction * vel * vel
        )

        # Wear is strictly non-decreasing whenever the machine is moving warm.
        d_wear = p.wear_rate * self.smooth_abs(vel) * torch.clamp(temp, min=0.0)

        d_lat = (
            -self.lam * lat
            + p.lat_coupling * (torch.tanh(lat) @ self.mix.T)
            + p.lat_drive * (
                vel.unsqueeze(-1) * self.drive_v
                + torch.sin(pos).unsqueeze(-1) * self.drive_p
            )
        )

        return torch.cat(
            [
                d_pos.unsqueeze(-1),
                d_vel.unsqueeze(-1),
                d_temp.unsqueeze(-1),
                d_wear.unsqueeze(-1),
                d_lat,
            ],
            dim=-1,
        )

    def f_z(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """Drift of the regulated subsystem only. Shape [B, 98]."""
        return self.split(self.f(x, u))[0]

    def drift_and_input_z(self, x: torch.Tensor):
        """Split the z-dynamics into f_z(x, 0) and the input column g_z(x).

        f_z is exactly affine in u because only the velocity channel is
        actuated, so f_z(x, u) = drift + g_z(x) * u holds with no residual.
        Returns (drift [B, 98], g_z [B, 98]).
        """
        zero = torch.zeros(x.shape[:-1], dtype=x.dtype, device=x.device)
        drift = self.f_z(x, zero)
        g = torch.zeros_like(drift)
        g[..., 1] = self.efficiency(x) / self.p.inertia
        return drift, g

    def rk4(self, x: torch.Tensor, u: torch.Tensor, dt: float | None = None) -> torch.Tensor:
        dt = self.p.dt if dt is None else dt
        k1 = self.f(x, u)
        k2 = self.f(x + 0.5 * dt * k1, u)
        k3 = self.f(x + 0.5 * dt * k2, u)
        k4 = self.f(x + dt * k3, u)
        return x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    def rk4_fast(self, x: torch.Tensor, u: torch.Tensor, dt: float | None = None) -> torch.Tensor:
        """RK4 on the FAST subsystem only, holding the slow context (T, W) fixed.

        The multi-rate loop advances the regulated/mechanical states at the fast
        period while temperature and wear are zero-order held until the slow
        boundary. Re-freezing (T, W) at each RK stage is what makes this a
        genuine fast-subsystem integrator rather than a full step whose slow
        result is discarded; over a 5 ms tick the slow states move by O(1e-4), so
        the frozen-context approximation sits far below the fast channel's own
        integration error.
        """
        dt = self.p.dt if dt is None else dt
        frozen = x[..., IDX_TEMP:IDX_WEAR + 1].clone()

        def hold(xx: torch.Tensor) -> torch.Tensor:
            xx = xx.clone()
            xx[..., IDX_TEMP:IDX_WEAR + 1] = frozen
            return xx

        k1 = self.f(x, u)
        k2 = self.f(hold(x + 0.5 * dt * k1), u)
        k3 = self.f(hold(x + 0.5 * dt * k2), u)
        k4 = self.f(hold(x + dt * k3), u)
        xn = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        xn[..., IDX_TEMP:IDX_WEAR + 1] = frozen
        return xn

    def euler(self, x: torch.Tensor, u: torch.Tensor, dt: float | None = None) -> torch.Tensor:
        dt = self.p.dt if dt is None else dt
        return x + dt * self.f(x, u)


# --------------------------------------------------------------------------- #
# Scenario definitions
# --------------------------------------------------------------------------- #
@dataclass
class Scenario:
    name: str
    label: str
    pos0: float = 0.80              # rad, initial tracking error
    vel0: float = 0.00
    temp0: float = 25.0
    wear0: float = 0.00
    latent_scale: float = 0.05
    sensor_noise: float = 0.0       # HF Gaussian std on the fast mechanical reading
    actuator_noise: float = 0.0     # std added to applied torque
    temp_drift: float = 0.0         # slow random-walk std on the temperature sensor
    horizon: float = 10.0           # seconds


SCENARIOS = {
    "A": Scenario(
        name="A",
        label="Nominal (cold, unworn)",
        temp0=25.0,
        wear0=0.0,
        latent_scale=0.05,
    ),
    "B": Scenario(
        name="B",
        label="Extreme thermal / wear shift",
        temp0=95.0,
        wear0=0.55,
        latent_scale=0.25,
    ),
    "C": Scenario(
        name="C",
        label="Stochastic disturbance",
        temp0=55.0,
        wear0=0.20,
        latent_scale=0.15,
        sensor_noise=0.02,
        actuator_noise=0.60,
        temp_drift=0.10,
    ),
}


class AgingMotorEnv:
    """Gymnasium-style wrapper around AgingMotorDynamics.

    Kept deliberately dependency-light: it exposes `reset`, `step` and
    `get_true_lyapunov_energy`, plus `observation_space` / `action_space`
    attributes when gymnasium happens to be installed.
    """

    def __init__(
        self,
        params: SystemParams | None = None,
        scenario: Scenario | str = "A",
        seed: int = 0,
        dynamics: AgingMotorDynamics | None = None,
    ):
        self.p = params or SystemParams()
        self.dyn = dynamics if dynamics is not None else AgingMotorDynamics(self.p)
        self.scenario = SCENARIOS[scenario] if isinstance(scenario, str) else scenario
        self.rng = np.random.default_rng(seed)
        self.state = np.zeros(STATE_DIM)
        self.t = 0.0
        # Multi-rate bookkeeping: fast ticks per slow (10 Hz) boundary.
        self.n_slow = max(1, int(round(self.p.dt_slow / self.p.dt)))
        self._tick = 0
        self._slow_accum = np.zeros(2)        # accumulated (dT, dW) over a slow interval
        self._temp_bias = 0.0                 # slow-drift bias on the temperature sensor
        self._buf: deque = deque(maxlen=self.p.sensor_delay_steps + 1)
        self._make_spaces()

    def _make_spaces(self):
        try:
            import gymnasium as gym

            self.observation_space = gym.spaces.Box(
                low=-np.inf, high=np.inf, shape=(STATE_DIM,), dtype=np.float64
            )
            self.action_space = gym.spaces.Box(
                low=-self.p.u_max, high=self.p.u_max, shape=(1,), dtype=np.float64
            )
        except Exception:  # gymnasium is optional
            self.observation_space = None
            self.action_space = None

    # ------------------------------------------------------------------ #
    @property
    def max_steps(self) -> int:
        return int(round(self.scenario.horizon / self.p.dt))

    def reset(self, seed: int | None = None, scenario: Scenario | str | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if scenario is not None:
            self.scenario = SCENARIOS[scenario] if isinstance(scenario, str) else scenario

        s = self.scenario
        x = np.zeros(STATE_DIM)
        x[IDX_POS] = s.pos0 + 0.05 * self.rng.standard_normal()
        x[IDX_VEL] = s.vel0 + 0.05 * self.rng.standard_normal()
        x[IDX_TEMP] = s.temp0 + 2.0 * self.rng.standard_normal()
        x[IDX_WEAR] = max(0.0, s.wear0 + 0.02 * self.rng.standard_normal())
        x[IDX_LAT0:] = s.latent_scale * self.rng.standard_normal(LATENT_DIM)

        self.state = x
        self.t = 0.0
        self._tick = 0
        self._slow_accum[:] = 0.0
        self._temp_bias = 0.0
        # Prefill the transport-delay buffer so the first ticks return a real
        # reading rather than an empty one.
        self._buf = deque(maxlen=self.p.sensor_delay_steps + 1)
        y0 = self._measure()
        for _ in range(self.p.sensor_delay_steps + 1):
            self._buf.append(y0)
        return self._buf[0].copy(), {"true_state": x.copy()}

    def _measure(self) -> np.ndarray:
        """Instantaneous imperfect reading of the current true state.

        The fast mechanical channels carry high-frequency Gaussian noise; the
        temperature channel carries a slowly drifting bias (a random walk stepped
        on the slow boundary, see step); the mechanical channels are then passed
        through an ADC dead-band that zeros sub-LSB readings.
        """
        y = self.state.copy()
        n = self.scenario.sensor_noise
        if n > 0:
            y[IDX_POS] += n * self.rng.standard_normal()
            y[IDX_VEL] += 4.0 * n * self.rng.standard_normal()
            y[IDX_LAT0:] += n * self.rng.standard_normal(LATENT_DIM)
        y[IDX_TEMP] += self._temp_bias
        if abs(y[IDX_POS]) < self.p.deadband_pos:
            y[IDX_POS] = 0.0
        if abs(y[IDX_VEL]) < self.p.deadband_vel:
            y[IDX_VEL] = 0.0
        return y

    def observe(self) -> np.ndarray:
        """Delayed measurement: push the current reading into the transport-delay
        buffer and return the reading from `sensor_delay_steps` fast ticks ago."""
        self._buf.append(self._measure())
        return self._buf[0].copy()

    def step(self, control_input):
        """Advance one FAST tick (dt = dt_fast). The slow subsystem (T, W) is
        zero-order held and committed only on the 10 Hz boundary, so the
        controller and the Lyapunov context gating see a piecewise-constant
        (T, W) between slow ticks."""
        u = float(np.asarray(control_input).reshape(-1)[0])
        u = float(np.clip(u, self.p.u_min, self.p.u_max))

        applied = u
        if self.scenario.actuator_noise > 0:
            applied += self.scenario.actuator_noise * self.rng.standard_normal()
            applied = float(np.clip(applied, self.p.u_min, self.p.u_max))

        temp0 = self.state[IDX_TEMP]
        wear0 = self.state[IDX_WEAR]
        with torch.no_grad():
            xt = torch.as_tensor(self.state, dtype=DTYPE).unsqueeze(0)
            ut = torch.as_tensor([applied], dtype=DTYPE)
            # Slow-channel increment for this fast tick (explicit Euler). The
            # slow states themselves stay frozen until the boundary; only the
            # accumulator moves.
            d = self.dyn.f(xt, ut).squeeze(0).numpy()
            self._slow_accum[0] += self.p.dt * d[IDX_TEMP]
            self._slow_accum[1] += self.p.dt * d[IDX_WEAR]
            # Fast subsystem advances with RK4, (T, W) held fixed.
            xn = self.dyn.rk4_fast(xt, ut, self.p.dt).squeeze(0).numpy()

        xn[IDX_TEMP] = temp0
        xn[IDX_WEAR] = wear0
        self.state = xn
        self._tick += 1
        self.t += self.p.dt

        # Slow loop (10 Hz): commit the accumulated thermal/wear change and step
        # the slow temperature-sensor drift random walk.
        slow_tick = (self._tick % self.n_slow == 0)
        if slow_tick:
            self.state[IDX_TEMP] = temp0 + self._slow_accum[0]
            # Wear is a ratchet: never let integration error walk it backwards.
            self.state[IDX_WEAR] = max(wear0 + self._slow_accum[1], wear0)
            self._slow_accum[:] = 0.0
            if self.scenario.temp_drift > 0:
                self._temp_bias += self.scenario.temp_drift * self.rng.standard_normal()

        xn = self.state
        cost = 10.0 * xn[IDX_POS] ** 2 + 1.0 * xn[IDX_VEL] ** 2 + 0.01 * u**2
        terminated = bool(not np.isfinite(xn).all() or abs(xn[IDX_POS]) > 50.0)
        truncated = self.t >= self.scenario.horizon - 1e-9

        info = {
            "true_state": xn.copy(),
            "applied_torque": applied,
            "slow_tick": slow_tick,
            "efficiency": float(
                self.dyn.efficiency(torch.as_tensor(xn, dtype=DTYPE).unsqueeze(0))[0]
            ),
            "energy": self.get_true_lyapunov_energy(),
        }
        return self.observe(), -cost, terminated, truncated, info

    def get_true_lyapunov_energy(self, state: np.ndarray | None = None) -> float:
        """Physical energy-like storage function of the regulated subsystem.

        V_true = 1/2 I v^2 + k (1 - cos theta) + 1/2 ||latent||^2

        This is the ground-truth reference against which the learned ICNN
        certificate is sanity-checked. It is not used by any controller.
        """
        x = self.state if state is None else state
        kinetic = 0.5 * self.p.inertia * x[IDX_VEL] ** 2
        potential = self.p.stiffness * (1.0 - math.cos(x[IDX_POS]))
        latent = 0.5 * float(np.dot(x[IDX_LAT0:], x[IDX_LAT0:]))
        return float(kinetic + potential + latent)


def sample_training_states(n: int, seed: int = 0) -> torch.Tensor:
    """Random states spanning all three benchmark regimes, for offline training."""
    rng = np.random.default_rng(seed)
    x = np.zeros((n, STATE_DIM))
    x[:, IDX_POS] = rng.uniform(-1.5, 1.5, n)
    x[:, IDX_VEL] = rng.uniform(-2.5, 2.5, n)
    x[:, IDX_TEMP] = rng.uniform(20.0, 110.0, n)
    x[:, IDX_WEAR] = np.abs(rng.uniform(0.0, 0.75, n))
    scale = rng.uniform(0.02, 0.30, (n, 1))
    x[:, IDX_LAT0:] = scale * rng.standard_normal((n, LATENT_DIM))
    return torch.as_tensor(x, dtype=DTYPE)


if __name__ == "__main__":
    configure_torch(seed=0)
    env = AgingMotorEnv(scenario="B", seed=0)
    obs, _ = env.reset()
    print(f"state dim        : {obs.shape}")
    print(f"initial energy   : {env.get_true_lyapunov_energy():.4f}")
    tot = 0.0
    n = 100
    for _ in range(n):
        obs, r, term, trunc, info = env.step([0.0])
        tot += r
    t_end = n * env.p.dt
    print(f"efficiency @ {t_end:.0f} s: {info['efficiency']:.4f}")
    print(f"wear   @ {t_end:.0f} s    : {env.state[IDX_WEAR]:.6f}")
    print(f"energy @ {t_end:.0f} s    : {env.get_true_lyapunov_energy():.4f}")
    print(f"open-loop cost   : {-tot:.3f}")
