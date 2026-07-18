"""The certifiable condition as a boundable scalar F(x).

At a fixed operating point (wear w, temperature theta) the fast error dynamics are
linear in the state, xdot = A x + B delta_u, with A,B from plant.linearized(w). The
controller delta_u(x) is the only nonlinearity. The exponential-decrease certificate
is

    Vdot(x) = grad_x V(x) . (A x + B delta_u(x))
    F(x)    = -( Vdot(x) + alpha V(x) )    >= -eps   over the operating box,

so certifying F >= 0 proves Vdot <= -alpha V, i.e. the closed loop contracts at rate
alpha. Every op here (linear, elementwise mul, ELU via relu/exp, tanh) has an
auto_LiRPA bound class, so CROWN bounds F soundly. The same module serves the linear
baselines by passing a linear controller as `controller`.
"""
import numpy as np
import torch
import torch.nn as nn


class DecreaseCondition(nn.Module):
    def __init__(self, A, B, controller, metric, alpha):
        """A: (2,2), B: (2,1) numpy or tensor. controller(x)->(...,1) delta_u.
        metric: object with V(x) and grad_x_V(x). alpha: scalar decrease rate."""
        super().__init__()
        self.register_buffer("A", torch.as_tensor(np.asarray(A), dtype=torch.float32))
        self.register_buffer("B", torch.as_tensor(np.asarray(B), dtype=torch.float32).reshape(2, 1))
        self.controller = controller
        self.metric = metric
        self.alpha = float(alpha)

    def xdot(self, x):
        du = self.controller(x)                       # (...,1)
        return x @ self.A.t() + du @ self.B.t()       # (...,2)

    def vdot(self, x):
        return (self.metric.grad_x_V(x) * self.xdot(x)).sum(-1, keepdim=True)

    def forward(self, x):
        return -(self.vdot(x) + self.alpha * self.metric.V(x))


class LinearController(nn.Module):
    """delta_u = -K x, K a (1,2) gain. Saturation optional (piecewise-linear, still
    boundable) via clamping to +/- u_lim about the operating point."""
    def __init__(self, K, u_lim=None):
        super().__init__()
        self.register_buffer("K", torch.as_tensor(np.asarray(K), dtype=torch.float32).reshape(1, 2))
        self.u_lim = u_lim

    def forward(self, x):
        du = -(x @ self.K.t())                        # (...,1)
        if self.u_lim is not None:
            du = torch.clamp(du, -self.u_lim, self.u_lim)
        return du


class SaturatedController(nn.Module):
    """Wrap a base controller with the real voltage limit. Total voltage is
    u* + base(x), clipped to [-u_max, u_max], so the effective error-frame control is
    v(x) = clip(u* + base(x), -u_max, u_max) - u*. Clip is piecewise linear and
    boundable, and as wear raises u* the upper headroom u_max - u* shrinks, which is
    the physical reason the safe region contracts with age."""
    def __init__(self, base, u_star, u_max):
        super().__init__()
        self.base = base
        self.u_star = float(u_star)
        self.u_max = float(u_max)

    def forward(self, x):
        u = self.u_star + self.base(x)
        u = torch.clamp(u, -self.u_max, self.u_max)
        return u - self.u_star


class QuadMetric(nn.Module):
    """Fixed quadratic V(x) = x^T P x for the linear baselines, P from the Lyapunov
    equation of the fresh closed loop. grad_x V = 2 P x."""
    def __init__(self, P):
        super().__init__()
        self.register_buffer("P", torch.as_tensor(np.asarray(P), dtype=torch.float32).reshape(2, 2))

    def V(self, x):
        return (x * (x @ self.P)).sum(-1, keepdim=True)

    def grad_x_V(self, x):
        return 2.0 * (x @ self.P)
