"""The structured neural operator: a learned controller and a learned Lyapunov
metric, both reading the physical context (wear, winding temperature, load,
setpoint) so a single controller adapts as the plant drifts.

Two structural commitments make the stability claim checkable rather than hoped for:
  1. The Lyapunov function is V(x,c) = x_n^T M(c) x_n with M(c) = L(c)L(c)^T + rho I,
     so M is symmetric positive definite by construction, which means V >= rho|x_n|^2
     and V(0)=0 hold for every context with no training needed, and grad_x V = 2 M x_n
     is linear in the state so the only nonlinearity the verifier has to bound is the
     controller. x_n is the normalized state.
  2. The feedback magnitude is scheduled through a non-negative-weight layer of wear,
     g(w) >= 0 non-decreasing, honoring the physics that a more worn plant needs no
     less gain, not a free function that could schedule gain the wrong way.

The controller is delta_u(x,c) = -g(w) * (k(c) . x_n) + u_corr * tanh(mlp([x_n,c])),
a context-scheduled linear core plus a bounded neural correction. Stability is not
asserted from this form, it is certified per operating point over a region by CROWN
in verify.py, and the point of the architecture is that one controller holds that
certificate across the whole aging trajectory.
"""
import numpy as np
import torch
import torch.nn as nn

# state normalization = the operating-box half-widths [e_omega, e_i], so the
# normalized state lives in [-1,1]^2 at the box edge and the verifier sees O(1)
# variables, which keeps CROWN tight on a stiff electromechanical plant.
STATE_SCALE = torch.tensor([15.0, 1.5])
# context = [w, theta/100, tau_L, omega*/100]
CTX_SCALE = torch.tensor([1.0, 100.0, 1.0, 100.0])
U_CORR = 8.0     # volts, cap on the neural correction


def elu_boundable(x):
    """ELU via relu/exp identity, matches torch.nn.ELU to ~6e-8 and is boundable."""
    return torch.relu(x) - torch.relu(1.0 - torch.exp(-torch.relu(-x)))


class BoundableELU(nn.Module):
    def forward(self, x):
        return elu_boundable(x)


class MetricNet(nn.Module):
    """c -> SPD M(c) = L L^T + rho I, a 2x2 metric. PD by construction."""
    def __init__(self, ctx_dim=4, hidden=16, rho=0.5):
        super().__init__()
        self.rho = rho
        self.net = nn.Sequential(nn.Linear(ctx_dim, hidden), nn.Tanh(),
                                 nn.Linear(hidden, 3))

    def forward(self, c):
        p = self.net(c)                       # (..., 3): l11, l21, l22
        l11 = torch.nn.functional.softplus(p[..., 0]) + 1e-2
        l21 = p[..., 1]
        l22 = torch.nn.functional.softplus(p[..., 2]) + 1e-2
        m11 = l11 * l11 + self.rho
        m21 = l21 * l11
        m22 = l21 * l21 + l22 * l22 + self.rho
        return m11, m21, m22


class GainNet(nn.Module):
    """Context-scheduled linear feedback gains k(c) (2 vector) and a non-negative,
    non-decreasing-in-wear scalar schedule g(w) via a non-negative-weight layer."""
    def __init__(self, ctx_dim=4, hidden=16):
        super().__init__()
        self.k = nn.Sequential(nn.Linear(ctx_dim, hidden), nn.Tanh(),
                               nn.Linear(hidden, 2))
        # monotone non-negative schedule of wear: g(w) = w_raw @ softplus(W)+b, W>=0
        self.gw1 = nn.Linear(1, hidden)
        self.gw2 = nn.Linear(hidden, 1)

    def gain_vec(self, c):
        return 1.0 + 0.5 * torch.tanh(self.k(c))     # around 1.0, bounded

    def schedule(self, w):
        # enforce non-negative weights so g is monotone non-decreasing in w
        W1 = torch.nn.functional.softplus(self.gw1.weight)
        W2 = torch.nn.functional.softplus(self.gw2.weight)
        h = torch.tanh(torch.nn.functional.linear(w, W1, self.gw1.bias))
        g = torch.nn.functional.linear(h, W2, self.gw2.bias)
        return 1.0 + torch.nn.functional.softplus(g)   # >= ~1, increasing in w


class CorrectionNet(nn.Module):
    """Bounded neural correction u_corr * tanh(mlp([x_n, c])). A single tanh hidden
    layer, chosen because auto_LiRPA bounds tanh natively and tightly, which keeps
    the closed-loop certificate fast where a deeper relu/exp graph is not."""
    def __init__(self, in_dim=6, hidden=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(),
                                 nn.Linear(hidden, 1))

    def forward(self, xc):
        return U_CORR * torch.tanh(self.net(xc))


class Operator(nn.Module):
    """Full structured operator. delta_u and V share the context encoder inputs."""
    def __init__(self, ctx_dim=4, hidden=32):
        super().__init__()
        self.metric = MetricNet(ctx_dim, hidden=16)
        self.gain = GainNet(ctx_dim, hidden=16)
        self.corr = CorrectionNet(in_dim=2 + ctx_dim, hidden=hidden)
        self.register_buffer("state_scale", STATE_SCALE.clone())
        self.register_buffer("ctx_scale", CTX_SCALE.clone())

    def xn(self, x):
        return x / self.state_scale

    def cn(self, c):
        return c / self.ctx_scale

    def V(self, x, c):
        xn = self.xn(x)
        m11, m21, m22 = self.metric(self.cn(c))
        e0, e1 = xn[..., 0], xn[..., 1]
        return (m11 * e0 * e0 + 2 * m21 * e0 * e1 + m22 * e1 * e1).unsqueeze(-1)

    def delta_u(self, x, c):
        xn = self.xn(x); cn = self.cn(c)
        k = self.gain.gain_vec(cn)                       # (...,2)
        g = self.gain.schedule(c[..., 0:1])              # (...,1) from raw wear
        core = -(g * (k * xn).sum(-1, keepdim=True))
        # subtract the correction at x=0 so delta_u(0,c)=0 and the error origin is a
        # true equilibrium, which a valid decrease certificate requires
        corr = self.corr(torch.cat([xn, cn], dim=-1))
        corr0 = self.corr(torch.cat([torch.zeros_like(xn), cn], dim=-1))
        return core + (corr - corr0)


class FrozenController(nn.Module):
    """Operator controller with the context c baked in as constants, taking the
    NORMALIZED state x_n directly. The constant context is folded into the first
    layer's bias so the graph is a pure function of x_n with no concat, which is what
    auto_LiRPA can bound. Returns the correction voltage delta_u, with delta_u(0)=0."""
    def __init__(self, operator, c):
        super().__init__()
        op = operator
        with torch.no_grad():
            cn = (c / op.ctx_scale).reshape(1, -1)
            self.register_buffer("kvec", op.gain.gain_vec(cn).reshape(-1))
            self.register_buffer("gsched", op.gain.schedule(c.reshape(1, -1)[:, 0:1]).reshape(()))
            net = op.corr.net
            l0, l2 = net[0], net[2]
            cn_flat = cn.reshape(-1)
            self.register_buffer("W0x", l0.weight[:, :2].clone())          # (H,2)
            self.register_buffer("b0", (l0.weight[:, 2:] @ cn_flat + l0.bias).clone())  # (H,)
            self.register_buffer("W2", l2.weight.clone()); self.register_buffer("c2", l2.bias.clone())
            # correction at x_n = 0 (a constant), subtracted so delta_u(0)=0
            z0 = self._mlp(torch.zeros(1, 2))
            self.register_buffer("corr0", (U_CORR * torch.tanh(z0)).reshape(()))

    def _mlp(self, xn):
        h = torch.tanh(torch.nn.functional.linear(xn, self.W0x, self.b0))
        return torch.nn.functional.linear(h, self.W2, self.c2)

    def forward(self, xn):
        core = -(self.gsched * (self.kvec * xn).sum(-1, keepdim=True))
        corr = U_CORR * torch.tanh(self._mlp(xn))
        return core + (corr - self.corr0)


class FrozenMetric(nn.Module):
    """M(c) baked to constants; V and grad take the NORMALIZED state x_n, so
    V(x_n) = x_n^T M x_n and grad_{x_n} V = 2 M x_n."""
    def __init__(self, operator, c):
        super().__init__()
        with torch.no_grad():
            m11, m21, m22 = operator.metric((c / operator.ctx_scale).reshape(1, -1))
            self.register_buffer("M", torch.tensor([[float(m11), float(m21)],
                                                    [float(m21), float(m22)]]))

    def V(self, xn):
        return (xn * (xn @ self.M)).sum(-1, keepdim=True)

    def grad_x_V(self, xn):
        return 2.0 * (xn @ self.M)
