"""Re-certify every region claim with the corrected BaB driver (sound_bab.py).

Part 1 (2-state pilot, single quadratic V = x^T M(c) x): 5 operator seeds plus
fixed and gain-scheduled LQR at 7 wear levels, alpha = 4, search ceiling 3.0,
under the archived relaxed condition (Vdot <= -alpha V + 1e-2) and the strict
condition (Vdot <= -alpha V - 1e-2). Also re-runs the rate and wear boundary
rungs of experiments/boundary.py on seed 0.
Part 2 (switched v2, max of 4 quadratics, CLF feasibility within the rail):
5 seeds at w in {0, 0.3, 0.6, 0.9, 0.95, 1.0}, search ceiling 2.5.
Run from the repository root.
"""
import os, sys, json, time
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
import numpy as np, torch
import sound_bab as sb
sys.path.insert(0, sb.PILOT_SRC)

ALPHA = 4.0
WEARS = [0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9]


def part1():
    from neural_operator import Operator
    from cert import baseline_P, operator_P
    from baselines import lqr
    from plant import linearized, steady_state
    K0, _ = lqr(*linearized(0.0)[:2])
    res = {"alpha": ALPHA, "rho_max": 3.0, "wears": WEARS, "relaxed": {}, "strict": {}}
    t_total = 0.0; n = 0
    ops = []
    for seed in range(5):
        op = Operator(ctx_dim=4)
        op.load_state_dict(torch.load(os.path.join(sb.PILOT_SRC, "..", "results", f"operator_seed{seed}.pt")))
        op.eval(); ops.append(op)
    for mode, thr in [("relaxed", 1e-2), ("strict", -1e-2)]:
        tab = {"fixed_lqr": [], "gs_lqr": [], **{f"operator_seed{k}": [] for k in range(5)}}
        for w in WEARS:
            ss = steady_state(w)
            c = torch.tensor([w, ss["theta_star"], ss["tau_L"], ss["omega_star"]], dtype=torch.float32)
            Pf, _ = baseline_P(w, K0, ALPHA); tab["fixed_lqr"].append(sb.pilot_region(Pf, thr=thr))
            Kg, _ = lqr(*linearized(w)[:2]); Pg, _ = baseline_P(w, Kg, ALPHA)
            tab["gs_lqr"].append(sb.pilot_region(Pg, thr=thr))
            for k, op in enumerate(ops):
                Po, _ = operator_P(op, w, c, ALPHA)
                t0 = time.perf_counter(); r = sb.pilot_region(Po, thr=thr); dt = time.perf_counter() - t0
                r["seconds"] = round(dt, 3); t_total += dt; n += 1
                tab[f"operator_seed{k}"].append(r)
            print(mode, w, {kk: v[-1]["certified_rho"] for kk, v in tab.items()}, flush=True)
        res[mode] = tab
    res["operator_bisection_mean_seconds"] = round(t_total / n, 3)
    # boundary rungs (seed 0), relaxed semantics as archived
    op = ops[0]
    def verdict(w, a, rho):
        ss = steady_state(w)
        c = torch.tensor([w, ss["theta_star"], ss["tau_L"], ss["omega_star"]], dtype=torch.float32)
        P, _ = operator_P(op, w, c, a)
        v = sb.pilot_annulus(P, rho, thr=1e-2)
        return {k: v[k] for k in v if k in ("verdict", "reason", "g_at_ce")}
    res["boundary_seed0"] = {
        "rate_rho1.5_w0": {str(a): verdict(0.0, a, 1.5) for a in [2, 4, 8, 16]},
        "wear_rho1.5_alpha4": {str(w): verdict(w, 4.0, 1.5) for w in [0.9, 1.0, 1.1, 1.3, 1.5]}}
    print(res["boundary_seed0"], flush=True)
    return res


def part2():
    for m in [m for m in list(sys.modules) if m in ("plant", "certify", "compound")]:
        pass
    sys.path.insert(0, sb.ARCH)
    from compound import Operator, context_features, np2t
    out = {"rho_max": 2.5, "wears": [0.0, 0.3, 0.6, 0.9, 0.95, 1.0], "seeds": {}}
    for k in range(5):
        op = Operator(); op.load_state_dict(torch.load(os.path.join(sb.ARCH, f"operator_v2_seed{k}.pt"))); op.eval()
        rows = []
        for w in out["wears"]:
            c = np2t(context_features(w)[0]).reshape(1, 8)
            t0 = time.perf_counter(); rho = sb.v2_rho_clf(op, c); dt = time.perf_counter() - t0
            t0 = time.perf_counter(); rho_c = sb.v2_rho_clf_corrected(op, c); dt_c = time.perf_counter() - t0
            rows.append(dict(wear=w, certified_rho_clf_original_enclosure=rho,
                             certified_rho_clf=rho_c, seconds=round(dt + dt_c, 3)))
        out["seeds"][str(k)] = rows
        print("v2 seed", k, [(r["certified_rho_clf_original_enclosure"], r["certified_rho_clf"]) for r in rows], flush=True)
    return out


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    path = os.path.join(ROOT, "submission", "l4dc", "results", "recertify_sound.json")
    out = json.load(open(path)) if os.path.exists(path) else {}
    if which in ("1", "both"):
        out["pilot"] = part1()
    if which in ("2", "both"):
        out["v2"] = part2()
    json.dump(out, open(path, "w"), indent=2); print("wrote", path)
