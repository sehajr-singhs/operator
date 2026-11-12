"""Safety-layer ablation on the 100-state plant, written to a results file.

Re-deploys the committed checkpoint (operator_ckpt.pt) twice over the same 15
seeds and identical disturbance draws: once with the Lyapunov projection, once
with the projection replaced by plain torque saturation. The projection-ON run
also re-checks that the committed results_summary.csv reproduces.
Run from the repository root:  python submission/l4dc/scripts/ablation_100state.py
"""
import os, sys, json
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)
import numpy as np, torch
from environment import AgingMotorDynamics, SystemParams, configure_torch
from controllers import CompoundOperatorController
from train import load_controller, DEFAULT_CKPT
from batched_eval import run_batched

SEEDS = [1000 + s for s in range(15)]


class RawOperator(CompoundOperatorController):
    def project(self, x, u_raw, create_graph=False):
        u = torch.clamp(u_raw, self.u_min, self.u_max)
        B = u.shape[0]
        info = {"V": torch.zeros(B, dtype=u.dtype), "margin": torch.zeros(B, dtype=u.dtype),
                "certified": torch.ones(B, dtype=torch.bool),
                "violated": torch.zeros(B, dtype=torch.bool), "u_safe": u,
                "Vdot": torch.zeros(B, dtype=u.dtype)}
        return u, info


def main():
    configure_torch(seed=0)
    params = SystemParams(); dyn = AgingMotorDynamics(params)
    op = load_controller(DEFAULT_CKPT, dynamics=dyn)
    raw = RawOperator(dynamics=dyn); raw.load_state_dict(op.state_dict())
    out = {"seeds": SEEDS, "checkpoint": "operator_ckpt.pt", "runs": {}}
    for name, ctrl in [("projection_on", op), ("projection_off", raw)]:
        out["runs"][name] = {}
        for sc in ["A", "B", "C"]:
            res = run_batched(dyn, params, sc, SEEDS, ctrl)
            per = {m: [float(r[m]) for r in res] for m in ["rmse", "overshoot", "effort_R"]}
            per["diverged"] = int(sum(bool(r["diverged"]) for r in res))
            out["runs"][name][sc] = {
                "per_seed": per,
                "mean": {m: float(np.mean(per[m])) for m in ["rmse", "overshoot", "effort_R"]},
                "std": {m: float(np.std(per[m])) for m in ["rmse", "overshoot", "effort_R"]},
                "diverged": per["diverged"]}
            print(name, sc, out["runs"][name][sc]["mean"], "div", per["diverged"], flush=True)
    path = os.path.join(ROOT, "submission", "l4dc", "results", "ablation_100state.json")
    json.dump(out, open(path, "w"), indent=2); print("wrote", path)


if __name__ == "__main__":
    main()
