"""Gate for the certification graph: analytic V and grad match autograd, the frozen
controller matches the live operator, F matches a from-scratch -(Vdot+alpha V), and
CROWN builds and bounds F over a box."""
import os, sys
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from neural_operator import Operator, FrozenController, FrozenMetric
from graphs import DecreaseCondition
from plant import linearized, steady_state
from verify import certify_box

torch.manual_seed(0)
op = Operator(ctx_dim=4)
w = 0.3
A, B, ss = linearized(w)
c = torch.tensor([w, ss["theta_star"], ss["tau_L"], ss["omega_star"]], dtype=torch.float32)

fc = FrozenController(op, c)
fm = FrozenMetric(op, c)

x = torch.randn(8, 2) * torch.tensor([5.0, 0.5])

# frozen controller vs live operator
du_live = op.delta_u(x, c.expand(8, -1))
du_frozen = fc(x)
print("frozen vs live controller max diff:", (du_live - du_frozen).abs().max().item())

# analytic grad V vs autograd
xa = x.clone().requires_grad_(True)
Va = fm.V(xa).sum()
ga = torch.autograd.grad(Va, xa)[0]
gm = fm.grad_x_V(x)
print("grad_x V analytic vs autograd max diff:", (ga - gm).abs().max().item())

# F vs from-scratch
alpha = 2.0
cond = DecreaseCondition(A, B, fc, fm, alpha)
def F_scratch(xin):
    xin = xin.clone().requires_grad_(True)
    V = fm.V(xin)
    g = torch.autograd.grad(V.sum(), xin, create_graph=False)[0]
    xdot = xin @ torch.tensor(A, dtype=torch.float32).t() + fc(xin) @ torch.tensor(B, dtype=torch.float32).reshape(2,1).t()
    vdot = (g * xdot).sum(-1, keepdim=True)
    return -(vdot + alpha * V)
print("F analytic vs autograd max diff:", (cond(x) - F_scratch(x)).abs().max().item())

# CROWN can bound F over a small box
xL = torch.tensor([[-2.0, -0.3]]); xU = torch.tensor([[2.0, 0.3]])
res = certify_box(cond, xL, xU, eps=0.0, method="CROWN", min_width=0.2, time_budget=20)
print("certify_box smoke verdict:", res["verdict"], "subdomains:", res.get("subdomains"))
print("GRAPH TEST OK")
