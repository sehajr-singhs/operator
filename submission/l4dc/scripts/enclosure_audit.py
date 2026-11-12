"""Soundness audit of every interval enclosure used by the certifiers.

For each primitive (i_linear, i_tanh, i_mul, saturation clip) and each composite
bound used to certify (pilot F_interval; v2 _feasible_interval and _decrease_interval),
draw random boxes, sample each box densely, and count boxes where a sampled value falls
outside the claimed enclosure (beyond 1e-9). A count > 0 means the enclosure is unsound.
No certifier encloses a derivative of tanh: every certificate is quadratic in the state,
so grad V = 2 P x is linear. The endpoint rule for tanh' is tested only for reference.
Output: results/enclosure_audit.json. Run from the repository root.
"""
import os, sys, json
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch
import sound_bab as sb
sys.path.insert(0, sb.PILOT_SRC); sys.path.insert(0, sb.ARCH)
from ibp_cert import i_linear, i_tanh, i_mul, F_interval

rng = np.random.default_rng(0)
TOL = 1e-9
out = {}


def boxes(n, scale=2.0, wmax=1.0, dim=2):
    c = rng.uniform(-scale, scale, (n, dim)); w = rng.uniform(1e-3, wmax, (n, dim))
    return c - w / 2, c + w / 2


def samples(lo, hi, k=400):
    t = rng.uniform(0, 1, (k,) + lo.shape)
    t[0] = 0.0; t[1] = 1.0                      # include both corners
    return lo + t * (hi - lo)                    # (k, N, dim)


def outside(S, lo, hi):
    return int(((S < lo - TOL) | (S > hi + TOL)).reshape(S.shape[0], S.shape[1], -1).any(-1).any(0).sum())


# ---- primitives
lo, hi = boxes(2000, wmax=3.0, dim=3); W = rng.normal(size=(4, 3)); b = rng.normal(size=4)
ylo, yhi = i_linear(lo, hi, W, b); Y = samples(lo, hi) @ W.T + b
out["i_linear"] = outside(Y, ylo, yhi)
lo1, hi1 = boxes(5000, scale=3.0, wmax=4.0, dim=1)
tl, th = i_tanh(lo1, hi1); out["i_tanh"] = outside(np.tanh(samples(lo1, hi1)), tl, th)
a_lo, a_hi = boxes(5000, wmax=4.0, dim=1); b_lo, b_hi = boxes(5000, wmax=4.0, dim=1)
ml, mh = i_mul(a_lo, a_hi, b_lo, b_hi)
out["i_mul"] = outside(samples(a_lo, a_hi) * samples(b_lo, b_hi), ml, mh)
us, um = 18.0, 24.0
cl, ch = np.clip(us + lo1, -um, um) - us, np.clip(us + hi1, -um, um) - us
out["clip"] = outside(np.clip(us + samples(lo1, hi1), -um, um) - us, cl, ch)
d = lambda x: 1 - np.tanh(x) ** 2
out["reference_endpoint_tanh_prime_not_used_anywhere"] = outside(
    d(samples(lo1, hi1)), np.minimum(d(lo1), d(hi1)), np.maximum(d(lo1), d(hi1)))

# ---- composite: pilot F_interval (5 seeds + 2 baselines, 3 wear levels)
from neural_operator import Operator as PilotOp
from cert import baseline_P, operator_P
from baselines import lqr
from plant import linearized, steady_state
bad = 0; tot = 0
K0, _ = lqr(*linearized(0.0)[:2])
for w in [0.0, 0.45, 0.9]:
    ss = steady_state(w)
    c = torch.tensor([w, ss["theta_star"], ss["tau_L"], ss["omega_star"]], dtype=torch.float32)
    Ps = [baseline_P(w, K0, 4.0)[0], baseline_P(w, lqr(*linearized(w)[:2])[0], 4.0)[0]]
    for k in range(5):
        op = PilotOp(ctx_dim=4)
        op.load_state_dict(torch.load(os.path.join(sb.PILOT_SRC, "..", "results", f"operator_seed{k}.pt"))); op.eval()
        Ps.append(operator_P(op, w, c, 4.0)[0])
    for P in Ps:
        lo, hi = boxes(300, scale=2.5, wmax=0.6)
        Flo, Fhi = F_interval(lo, hi, P)
        S = samples(lo, hi, 200); k_, N, _ = S.shape; X = S.reshape(-1, 2)
        Fs = F_interval(X, X, P)[0].reshape(k_, N)
        bad += int(((Fs < Flo - TOL) | (Fs > Fhi + TOL)).any(0).sum()); tot += N
out["pilot_F_interval"] = dict(unsound_boxes=bad, boxes=tot)

# ---- composite: v2 CLF-feasibility upper bound and nominal decrease upper bound
import compound
from compound import Operator, context_features, np2t
from certify import freeze, _feasible_interval, _decrease_interval
feas = dict(original_unsound_boxes=0, corrected_unsound_boxes=0, boxes=0)
dec = 0
for k in range(5):
    op = Operator(); op.load_state_dict(torch.load(os.path.join(sb.ARCH, f"operator_v2_seed{k}.pt"))); op.eval()
    for w in [0.0, 0.6, 1.0]:
        c = np2t(context_features(w)[0]).reshape(1, 8)
        An, Bn, ss = compound.normalized_dynamics(w); An = An.astype(np.float64); Bn = Bn.astype(np.float64)
        ulo, uhi = -op.u_max - float(ss["ustar"]), op.u_max - float(ss["ustar"])
        F = freeze(op, c)
        lo, hi = boxes(300, scale=2.4, wmax=0.4)
        S = samples(lo, hi, 200); k_, N, _ = S.shape; X = S.reshape(-1, 2)
        tv = sb.feasible_exact(X, F, An, Bn, op.alpha, ulo, uhi).reshape(k_, N)
        ub = _feasible_interval(lo, hi, F, An, Bn, op.alpha, ulo, uhi)
        ub2 = sb.feasible_upper_corrected(lo, hi, F, An, Bn, op.alpha, ulo, uhi)
        feas["original_unsound_boxes"] += int((tv > ub + TOL).any(0).sum())
        feas["corrected_unsound_boxes"] += int((tv > ub2 + TOL).any(0).sum())
        feas["boxes"] += N
        db = _decrease_interval(lo, hi, F, An, Bn, op.alpha)
        dv = _decrease_interval(X, X, F, An, Bn, op.alpha).reshape(k_, N)
        dec += int((dv > db + TOL).any(0).sum())
out["v2_feasible_interval"] = feas
out["v2_decrease_interval_unsound_boxes"] = dec
json.dump(out, open(os.path.join(HERE, "..", "results", "enclosure_audit.json"), "w"), indent=2)
print(json.dumps(out, indent=1))
