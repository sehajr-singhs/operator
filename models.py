"""
models.py
=========

Four network blocks:

  ManifoldProjection        R^100 -> R^128   organised embedding coordinates
  GraphNeuralOperator       R^128 -> R       kernel-integral message passing
  InputConvexLyapunovNet    R^98 x R^2 -> R  certified-shape Lyapunov candidate
  NeuralTerminalCost        R^100 -> R_+     learned infinite-horizon cost-to-go

Precision
---------
Every matrix operation runs in float64. The safety-critical reason is the
projection, which divides by grad_z(V) . g(x): a float32 cancellation there
turns a satisfied constraint into a violated one with no visible symptom.

The policy path does not strictly need double precision -- it only *proposes* a
command, and the float64 safety layer decides what is applied -- and running it
in float32 measured roughly 3x faster on CPU here. That trade is exposed as a
single switch rather than hard-coded, so the choice is explicit and reversible:

    NOC_POLICY_DTYPE=float32 python benchmark.py

The default is float64 throughout. Nothing about the guarantees changes with the
switch; only the policy's proposal arithmetic does.
"""

from __future__ import annotations

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from environment import STATE_DIM, Z_DIM, C_DIM, DTYPE

# Policy-path precision. Defaults to float64 (same as DTYPE); see module
# docstring. The Lyapunov and projection layers are always float64 regardless.
PDTYPE = torch.float32 if os.environ.get("NOC_POLICY_DTYPE") == "float32" else DTYPE

# --------------------------------------------------------------------------- #
# 1. Manifold embedding
# --------------------------------------------------------------------------- #
# Rough per-channel magnitudes, used to whiten heterogeneous units (radians vs
# deg C vs dimensionless wear) before any learned layer touches them.
_STATE_SCALE = torch.ones(STATE_DIM, dtype=DTYPE)
_STATE_SCALE[0] = 1.5      # position, rad
_STATE_SCALE[1] = 2.5      # velocity, rad/s
_STATE_SCALE[2] = 60.0     # temperature, deg C
_STATE_SCALE[3] = 0.5      # wear
_STATE_SCALE[4:] = 0.3     # latent block

_STATE_OFFSET = torch.zeros(STATE_DIM, dtype=DTYPE)
_STATE_OFFSET[2] = 25.0    # centre temperature on ambient


class ManifoldProjection(nn.Module):
    """Maps the raw heterogeneous state onto an organised 128-d coordinate space.

    The four physical channels get a sinusoidal (random Fourier) lift so that
    the downstream operator sees them at several length scales instead of one
    flat linear feature. The 96 latent channels stay linear -- they are already
    homogeneous, and Fourier-lifting them would just cost parameters.
    LayerNorm after each block keeps the embedding on a well-conditioned shell,
    which is what makes the graph kernel below behave like a smooth operator
    rather than a random matrix.
    """

    def __init__(self, embed_dim: int = 128, n_fourier: int = 16, hidden: int = 256):
        super().__init__()
        self.embed_dim = embed_dim
        self.register_buffer("scale", _STATE_SCALE.to(PDTYPE))
        self.register_buffer("offset", _STATE_OFFSET.to(PDTYPE))

        # Log-spaced frequencies: physical channels are lifted across ~2 decades.
        freqs = torch.exp(
            torch.linspace(math.log(0.5), math.log(8.0), n_fourier, dtype=PDTYPE)
        )
        self.register_buffer("freqs", freqs)

        phys_feat = 4 + 4 * 2 * n_fourier          # raw + sin/cos per frequency
        in_feat = phys_feat + (STATE_DIM - 4)

        self.net = nn.Sequential(
            nn.Linear(in_feat, hidden, dtype=PDTYPE),
            nn.LayerNorm(hidden, dtype=PDTYPE),
            nn.GELU(),
            nn.Linear(hidden, hidden, dtype=PDTYPE),
            nn.LayerNorm(hidden, dtype=PDTYPE),
            nn.GELU(),
            nn.Linear(hidden, embed_dim, dtype=PDTYPE),
            nn.LayerNorm(embed_dim, dtype=PDTYPE),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = (x.to(PDTYPE) - self.offset) / self.scale
        phys = xn[..., :4]
        lat = xn[..., 4:]

        # [B, 4, 1] * [F] -> [B, 4, F] -> flatten
        ang = phys.unsqueeze(-1) * self.freqs
        four = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        four = four.reshape(*phys.shape[:-1], -1)

        h = torch.cat([phys, four, lat], dim=-1)
        return self.net(h)


# --------------------------------------------------------------------------- #
# 2. Graph neural operator
# --------------------------------------------------------------------------- #
class KernelIntegralLayer(nn.Module):
    """One layer of  v <- sigma( W v + (1/N) sum_y kappa(x, y) v(y) ).

    The 128 embedding dimensions are the nodes. Each node owns a learned
    coordinate in R^d_coord; the kernel kappa is an MLP of the coordinate pair,
    so the operator is discretisation-aware rather than a free N x N matrix.
    The 1/N factor is the Monte-Carlo/quadrature weight for the integral over
    the (uniformly sampled) node domain.
    """

    def __init__(self, n_nodes: int, channels: int, coord_dim: int, kernel_hidden: int = 32):
        super().__init__()
        self.n_nodes = n_nodes
        self.channels = channels
        self.local = nn.Linear(channels, channels, dtype=PDTYPE)
        self.kernel = nn.Sequential(
            nn.Linear(2 * coord_dim + 1, kernel_hidden, dtype=PDTYPE),
            nn.GELU(),
            nn.Linear(kernel_hidden, kernel_hidden, dtype=PDTYPE),
            nn.GELU(),
            nn.Linear(kernel_hidden, channels, dtype=PDTYPE),
        )
        self.norm = nn.LayerNorm(channels, dtype=PDTYPE)
        self._kernel_cache: torch.Tensor | None = None

    def clear_cache(self):
        self._kernel_cache = None

    def build_kernel(self, coords: torch.Tensor) -> torch.Tensor:
        """kappa for every ordered node pair. Returns [N, N, C].

        Depends only on the node coordinates, so it is batch independent. In
        eval mode the parameters are frozen, so the kernel is built once and
        cached; closed-loop rollouts call this at every timestep and rebuilding
        an N^2 MLP pass each time dominates the runtime otherwise.
        """
        if not self.training and self._kernel_cache is not None:
            return self._kernel_cache
        n = coords.shape[0]
        xi = coords.unsqueeze(1).expand(n, n, -1)
        yj = coords.unsqueeze(0).expand(n, n, -1)
        # The eps inside the sqrt is load-bearing, not cosmetic: the diagonal
        # pairs (i == i) have exactly zero separation, and d/dr sqrt(r) is
        # infinite at r = 0. Without it the very first backward pass through
        # the node coordinates produces NaN.
        dist = ((xi - yj).pow(2).sum(-1, keepdim=True) + 1e-12).sqrt()
        kap = self.kernel(torch.cat([xi, yj, dist], dim=-1))
        if not self.training:
            self._kernel_cache = kap.detach()
        return kap

    def forward(self, v: torch.Tensor, coords: torch.Tensor, kap: torch.Tensor | None = None) -> torch.Tensor:
        # v: [B, N, C]
        if kap is None:
            kap = self.build_kernel(coords)                 # [N, N, C]
        # Integral: for each target node i, average over source nodes j of
        # kappa(i, j) * v(j), channelwise. Written as a channel-batched matmul
        # rather than einsum -- the einsum path is several times slower here
        # for float64 on CPU and this runs once per timestep of every rollout.
        kc = kap.permute(2, 0, 1)                           # [C, N, N]
        vc = v.permute(2, 1, 0)                             # [C, N, B]
        integral = torch.bmm(kc, vc).permute(2, 1, 0) / self.n_nodes
        out = self.local(v) + integral
        return F.gelu(self.norm(out))


class GraphNeuralOperator(nn.Module):
    """Continuous kernel-integral operator over the embedding coordinate axes.

    Lifts the 128-d embedding to [N=128 nodes, C channels], runs `depth`
    kernel-integral layers, then projects to a scalar control effort. The final
    tanh gives a hard, differentiable actuator bound.
    """

    def __init__(
        self,
        n_nodes: int = 128,
        channels: int = 8,
        depth: int = 3,
        coord_dim: int = 4,
        u_max: float = 12.0,
    ):
        super().__init__()
        self.n_nodes = n_nodes
        self.channels = channels
        self.u_max = u_max

        # Learned node coordinates, initialised on a low-discrepancy line so
        # the kernel starts smooth in the node index.
        base = torch.linspace(-1.0, 1.0, n_nodes, dtype=PDTYPE).unsqueeze(-1)
        init = base.repeat(1, coord_dim) * torch.linspace(
            1.0, 0.25, coord_dim, dtype=PDTYPE
        )
        self.coords = nn.Parameter(init + 0.01 * torch.randn(n_nodes, coord_dim, dtype=PDTYPE))

        self.lift_w = nn.Parameter(torch.randn(n_nodes, channels, dtype=PDTYPE) / math.sqrt(channels))
        self.lift_b = nn.Parameter(torch.zeros(n_nodes, channels, dtype=PDTYPE))

        self.layers = nn.ModuleList(
            [KernelIntegralLayer(n_nodes, channels, coord_dim) for _ in range(depth)]
        )

        self.readout = nn.Sequential(
            nn.Linear(channels, channels, dtype=PDTYPE),
            nn.GELU(),
            nn.Linear(channels, 1, dtype=PDTYPE),
        )
        self.head = nn.Linear(n_nodes, 1, dtype=PDTYPE)
        nn.init.zeros_(self.head.bias)
        nn.init.normal_(self.head.weight, std=1.0 / math.sqrt(n_nodes))

    def train(self, mode: bool = True):
        # Only an actual mode change invalidates the frozen-parameter cache.
        # Checking this matters: the deployment path calls .eval() on every
        # timestep, and clearing unconditionally would rebuild all N^2 kernels
        # once per control step.
        if mode != self.training:
            for layer in self.layers:
                layer.clear_cache()
        return super().train(mode)

    def build_kernels(self):
        """Build every layer's kernel once, keeping the autograd graph.

        A differentiable rollout applies the operator at each of H timesteps
        with unchanged parameters, so the kernels can be built once per
        iteration and reused across the horizon. Gradients still flow and
        accumulate correctly through the shared tensors.
        """
        return [layer.build_kernel(self.coords) for layer in self.layers]

    def forward(self, embed: torch.Tensor, kernels=None) -> torch.Tensor:
        """embed: [B, 128] -> u_raw: [B]"""
        v = embed.unsqueeze(-1) * self.lift_w + self.lift_b    # [B, N, C]
        for i, layer in enumerate(self.layers):
            kap = None if kernels is None else kernels[i]
            v = v + layer(v, self.coords, kap)                 # residual operator block
        s = self.readout(v).squeeze(-1)                        # [B, N]
        u = self.head(s).squeeze(-1)                           # [B]
        # Back to float64 at the boundary: everything downstream of here (the
        # decay constraint, the projection) is safety-critical arithmetic.
        return (self.u_max * torch.tanh(u)).to(DTYPE)


# --------------------------------------------------------------------------- #
# 3. Input-convex Lyapunov network
# --------------------------------------------------------------------------- #
class InputConvexLyapunovNet(nn.Module):
    """Partially input-convex Lyapunov candidate V(z; c).

    Convex in the regulated state z, arbitrary (non-convex) in the context
    c = (temperature, wear).

    Coordinate restriction
    ----------------------
    V is a function of the 98-dimensional regulated sub-manifold ONLY. The two
    monotone/scheduling coordinates x_mono = (T, W) never enter as convex
    arguments; they enter only through the gating path. This is forced rather
    than assumed: `forward` asserts the input widths, so a caller that passes
    the full 100-state vector fails loudly instead of silently certifying a
    quantity that includes a monotonically increasing coordinate.

    The reason is structural, not stylistic. Wear satisfies dW/dt >= 0 along
    every trajectory, so any function of the full state that is positive
    definite in W cannot decrease. No amount of training fixes that; the
    coordinate has to be removed from the convex argument.

    Wear-dependent parameterisation
    -------------------------------
    The energy bowl is allowed to change shape as the machine degrades. The
    context path emits the *non-negative weights themselves*, as a rank-1
    modulation of a shared non-negative kernel:

        W_k^eff(c) = W_k^+ * ( r_k(c) (x) q_k(c) ),   r_k, q_k >= 0

    so layer k computes

        z_1     = softplus( U_0 z + b_0(c) )
        z_{k+1} = softplus( W_k^eff(c) z_k + U_k z + b_k(c) )
        out     = w_L^eff(c) . z_L + a_L . z + beta(c)

    Applying a rank-1-modulated matrix never needs a batched matmul, because

        ( W (x) (r q^T) ) h  =  r * ( W ( q * h ) )

    i.e. gate the input, apply the shared kernel, gate the output. Same
    expressive content as emitting a full per-sample weight matrix along the
    rank-1 family, at the cost of two elementwise products.

    Convexity in z survives because W_k^eff >= 0 elementwise (a product of
    non-negatives), and:
      - affine maps of z are convex,
      - a non-negative combination of convex functions is convex,
      - softplus is convex and non-decreasing, so composition preserves it.
    For fixed c every context-path term is a constant or a non-negative gain,
    so none of them can break convexity in z.

    Positive-definiteness and V(0)=0 are then enforced structurally:

        V(z; c) = relu( out(z; c) - out(0; c) ) + eps * ||z||^2

    so V(0; c) = 0 exactly and V(z; c) >= eps ||z||^2 > 0 for all z != 0, for
    any parameter values. There is no training run that can break this.
    """

    def __init__(
        self,
        z_dim: int = Z_DIM,
        c_dim: int = C_DIM,
        hidden: int = 96,
        depth: int = 3,
        eps: float = 1e-3,
        c_hidden: int = 32,
    ):
        super().__init__()
        self.z_dim = z_dim
        self.eps = eps
        self.depth = depth

        self.register_buffer(
            "c_scale", torch.tensor([60.0, 0.5], dtype=DTYPE)[:c_dim]
        )
        self.register_buffer(
            "c_offset", torch.tensor([25.0, 0.0], dtype=DTYPE)[:c_dim]
        )

        # Context path (unconstrained).
        self.c_net = nn.Sequential(
            nn.Linear(c_dim, c_hidden, dtype=DTYPE),
            nn.Tanh(),
            nn.Linear(c_hidden, c_hidden, dtype=DTYPE),
            nn.Tanh(),
        )

        # z-path: pass-through maps U_k (unconstrained) and hidden maps W_k (>= 0).
        self.U = nn.ModuleList(
            [nn.Linear(z_dim, hidden, bias=False, dtype=DTYPE) for _ in range(depth)]
        )
        self.W = nn.ModuleList(
            [nn.Linear(hidden, hidden, bias=False, dtype=DTYPE) for _ in range(1, depth)]
        )
        # Context-driven biases and non-negative gates, one per layer. Note the
        # first gate is inert: layer 0 has no incoming hidden state to scale,
        # so `_raw` only reads gate_c[1:]. Kept in the list so the gate index
        # lines up with the layer index it belongs to.
        self.bias_c = nn.ModuleList(
            [nn.Linear(c_hidden, hidden, dtype=DTYPE) for _ in range(depth)]
        )
        # Context-generated non-negative weight modulation. For each hidden
        # layer k >= 1 the context emits an input gate q_k(c) and an output gate
        # r_k(c), both passed through softplus so the effective weight
        # W_k^eff = W_k^+ * (r_k (x) q_k) stays non-negative. `q_gate[0]` /
        # `r_gate[0]` are unused (layer 0 has no incoming hidden state); kept so
        # the list index matches the layer index.
        self.q_gate = nn.ModuleList(
            [nn.Linear(c_hidden, hidden, dtype=DTYPE) for _ in range(depth)]
        )
        self.r_gate = nn.ModuleList(
            [nn.Linear(c_hidden, hidden, dtype=DTYPE) for _ in range(depth)]
        )

        self.out_w = nn.Linear(hidden, 1, bias=False, dtype=DTYPE)
        self.out_qgate = nn.Linear(c_hidden, hidden, dtype=DTYPE)   # input gate for readout
        self.out_lin = nn.Linear(z_dim, 1, bias=False, dtype=DTYPE)
        self.out_bias = nn.Linear(c_hidden, 1, dtype=DTYPE)

        self._init_nonneg()

        # Slow-boundary gating cache. The context (softplus gating) path depends
        # only on c = (T, W), which is zero-order held between 10 Hz slow ticks,
        # so in eval the gated bowl is rebuilt only when (T, W) actually changes.
        self._ctx_key: torch.Tensor | None = None
        self._ctx_cache: torch.Tensor | None = None

    def train(self, mode: bool = True):
        # A real mode change invalidates the frozen-parameter context cache.
        if mode != self.training:
            self._ctx_key = None
            self._ctx_cache = None
        return super().train(mode)

    def _context(self, c: torch.Tensor) -> torch.Tensor:
        """Context features phi(c). In eval, and only when c carries no gradient,
        the result is cached keyed on c, so the gating path re-evaluates strictly
        on the slow-loop boundary where (T, W) changes rather than every fast
        tick. When c requires grad (the full-state decay audit differentiates V
        with respect to the context) the cache is bypassed so the graph is live.
        """
        if (
            not self.training
            and not c.requires_grad
            and self._ctx_cache is not None
            and self._ctx_key is not None
            and self._ctx_key.shape == c.shape
            and torch.equal(self._ctx_key, c)
        ):
            return self._ctx_cache
        cn = (c - self.c_offset) / self.c_scale
        ctx = self.c_net(cn)
        if not self.training and not c.requires_grad:
            self._ctx_key = c.detach().clone()
            self._ctx_cache = ctx.detach()
        return ctx

    def _init_nonneg(self):
        for lin in list(self.W) + [self.out_w]:
            nn.init.uniform_(lin.weight, 0.0, 0.05)
        for lin in self.U:
            nn.init.normal_(lin.weight, std=0.1)
        nn.init.normal_(self.out_lin.weight, std=0.01)
        for lin in list(self.q_gate) + list(self.r_gate) + [self.out_qgate]:
            nn.init.zeros_(lin.weight)
            nn.init.constant_(lin.bias, 0.5)   # softplus(0.5) ~ 0.97, near unity gain

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def project_weights(self):
        """Post-optimizer-step clipping that preserves non-negativity of W_k^+.

        Called from the training loop after `optimizer.step()`.
        """
        for lin in list(self.W) + [self.out_w]:
            lin.weight.clamp_(min=0.0)

    def _raw(self, z: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        h = None
        for k in range(self.depth):
            aff = self.U[k](z) + self.bias_c[k](ctx)
            if k > 0:
                q = F.softplus(self.q_gate[k](ctx))                   # input gate  >= 0
                r = F.softplus(self.r_gate[k](ctx))                   # output gate >= 0
                # W is clamped non-negative in project_weights; clamp again in
                # the forward pass so convexity holds even mid-step or if a
                # checkpoint is loaded without a projection call. The rank-1
                # context modulation W_k^eff = W_k^+ * (r (x) q) is applied as
                # r * (W (q * h)) -- gate input, shared kernel, gate output.
                w = self.W[k - 1].weight.clamp(min=0.0)
                aff = aff + r * F.linear(h * q, w)
            h = F.softplus(aff)
        q = F.softplus(self.out_qgate(ctx))
        w = self.out_w.weight.clamp(min=0.0)
        return (
            F.linear(h * q, w)
            + self.out_lin(z)
            + self.out_bias(ctx)
        ).squeeze(-1)

    def forward(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """V(z; c). z: [B, 98], c: [B, 2] -> [B]

        The width assertions are the mechanism that enforces the coordinate
        restriction: V is defined on the 98-state regulated sub-manifold with
        the 2 scheduling coordinates entering only through c. Passing a
        full-state vector here is a bug, and it fails rather than silently
        certifying a monotone coordinate.
        """
        assert z.shape[-1] == self.z_dim, (
            f"V takes the {self.z_dim}-state regulated sub-manifold, got {z.shape[-1]}"
        )
        assert c.shape[-1] == self.c_offset.shape[0], (
            f"context must be the {self.c_offset.shape[0]} scheduling coords, got {c.shape[-1]}"
        )
        ctx = self._context(c)
        # V needs both the value at z and the value at the origin (to pin
        # V(0) = 0 exactly). Evaluate them as one stacked batch: at the batch
        # sizes used in the control loop this is dispatch-bound, so halving the
        # op count nearly halves the wall time.
        n = z.shape[0]
        both = self._raw(
            torch.cat([z, torch.zeros_like(z)], dim=0),
            torch.cat([ctx, ctx], dim=0),
        )
        raw, raw0 = both[:n], both[n:]
        return F.relu(raw - raw0) + self.eps * (z * z).sum(-1)

    def value_and_grad(self, z: torch.Tensor, c: torch.Tensor, create_graph: bool = False):
        """Return (V, dV/dz). Uses autograd so the gradient is exact."""
        z = z.requires_grad_(True) if not z.requires_grad else z
        v = self.forward(z, c)
        (grad,) = torch.autograd.grad(
            v.sum(), z, create_graph=create_graph, retain_graph=True
        )
        return v, grad


# --------------------------------------------------------------------------- #
# 4. Neural terminal cost (infinite-horizon cost-to-go)
# --------------------------------------------------------------------------- #
class NeuralTerminalCost(nn.Module):
    """Learned cost-to-go V_inf(x) appended at the end of a finite rollout.

    Why this exists
    ---------------
    A finite H-step rollout minimises sum_{t<H} c(x_t, u_t). LQR minimises the
    same running cost to t = infinity. The gap is exactly the cost the rollout
    cannot see past its horizon, and on the nominal plant that tail is where LQR
    wins: a short-horizon operator has no reason to keep bleeding error down once
    the window closes. Bolting a learned terminal cost onto the rollout end,

        L = sum_{t<H} c(x_t, u_t) + gamma^H V_inf(x_H),

    gives the operator the same long-horizon foresight without lengthening the
    rollout, which is what dominates training cost.

    Structure
    ---------
    Cost-to-go is non-negative and, for a regulation problem, zero at the
    equilibrium. Both are enforced structurally rather than hoped for in
    training, mirroring the ICNN:

        V_inf(x) = relu(net(x) - net(x_eq)) + eta * ||x_reg||^2

    - the relu(. - net(x_eq)) term is >= 0 and is exactly zero when the network
      output equals its equilibrium output, so V_inf(x_eq) = 0 exactly,
    - the eta ||x_reg||^2 quadratic floor (regulated coordinates only, since
      wear cannot be regulated to zero) keeps the value strictly positive off
      the equilibrium and gives a sensible LQR-like bowl to start from.

    The network reads the full 100-state vector so the tail estimate can depend
    on temperature and wear, but the quadratic floor is taken over the 98
    regulated coordinates only, consistent with the rest of the architecture.
    """

    def __init__(self, state_dim: int = STATE_DIM, hidden: int = 128, eta: float = 4.0):
        super().__init__()
        self.eta = eta
        self.register_buffer("scale", _STATE_SCALE.to(PDTYPE))
        self.register_buffer("offset", _STATE_OFFSET.to(PDTYPE))
        z_sel = torch.tensor([0, 1] + list(range(4, state_dim)), dtype=torch.long)
        self.register_buffer("z_sel", z_sel)

        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden, dtype=PDTYPE),
            nn.LayerNorm(hidden, dtype=PDTYPE),
            nn.GELU(),
            nn.Linear(hidden, hidden, dtype=PDTYPE),
            nn.GELU(),
            nn.Linear(hidden, 1, dtype=PDTYPE),
        )

    def _equilibrium(self, x: torch.Tensor) -> torch.Tensor:
        """Same context (T, W), regulated coordinates zeroed."""
        x_eq = x.clone()
        x_eq[..., 0] = 0.0
        x_eq[..., 1] = 0.0
        x_eq[..., 4:] = 0.0
        return x_eq

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xp = x.to(PDTYPE)
        xe = self._equilibrium(xp)
        n = xp.shape[0]
        xn = (torch.cat([xp, xe], dim=0) - self.offset) / self.scale
        both = self.net(xn).squeeze(-1)
        raw, raw0 = both[:n], both[n:]
        z = xp.index_select(-1, self.z_sel)
        val = F.relu(raw - raw0) + self.eta * (z * z).sum(-1)
        return val.to(DTYPE)


# --------------------------------------------------------------------------- #
# Convexity / positivity self-check
# --------------------------------------------------------------------------- #
def check_convexity(net: InputConvexLyapunovNet, n: int = 256, seed: int = 0) -> dict:
    """Empirical certificate check: V(0)=0, V>0, and the midpoint convexity
    inequality V((a+b)/2) <= (V(a)+V(b))/2 on random pairs."""
    g = torch.Generator().manual_seed(seed)
    a = 2.0 * torch.randn(n, net.z_dim, generator=g, dtype=DTYPE)
    b = 2.0 * torch.randn(n, net.z_dim, generator=g, dtype=DTYPE)
    c = torch.stack(
        [
            torch.rand(n, generator=g, dtype=DTYPE) * 90 + 20,
            torch.rand(n, generator=g, dtype=DTYPE) * 0.75,
        ],
        dim=-1,
    )
    with torch.no_grad():
        va, vb = net(a, c), net(b, c)
        vm = net(0.5 * (a + b), c)
        v0 = net(torch.zeros_like(a), c)
        gap = (vm - 0.5 * (va + vb)).max().item()
        return {
            "V(0) max abs": v0.abs().max().item(),
            "V min": min(va.min().item(), vb.min().item()),
            "max convexity violation": max(0.0, gap),
        }


if __name__ == "__main__":
    from environment import configure_torch

    configure_torch(seed=0)
    b = 5
    x = torch.randn(b, STATE_DIM, dtype=DTYPE)
    x[:, 2] = 60.0
    x[:, 3] = 0.3

    proj = ManifoldProjection()
    gno = GraphNeuralOperator()
    lyap = InputConvexLyapunovNet()
    vinf = NeuralTerminalCost()

    e = proj(x)
    u = gno(e)
    z = torch.cat([x[:, :2], x[:, 4:]], dim=-1)
    c = x[:, 2:4]
    v, gz = lyap.value_and_grad(z.clone(), c)
    vt = vinf(x)

    print(f"embedding      : {tuple(e.shape)}  (std {e.std().item():.3f})")
    print(f"u_raw          : {u.detach().numpy().round(4)}")
    print(f"V              : {v.detach().numpy().round(4)}")
    print(f"grad_z V norm  : {gz.norm(dim=-1).detach().numpy().round(4)}")
    print(f"V_inf          : {vt.detach().numpy().round(4)}")
    print(f"V_inf(x_eq)    : {vinf(vinf._equilibrium(x)).detach().numpy().round(6)}")
    mods = [proj, gno, lyap, vinf]
    n_params = sum(p.numel() for m in mods for p in m.parameters())
    print(f"total params   : {n_params:,}")
    for k, val in check_convexity(lyap).items():
        print(f"{k:24s}: {val:.3e}")
