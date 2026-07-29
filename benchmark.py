"""
benchmark.py
============

End-to-end entry point. Running

    python benchmark.py

trains the compound operator on synthetic states (unless a checkpoint already
exists), evaluates PID, LQR and the operator across three scenarios and several
seeds, prints the performance matrix, and writes per-episode and summary CSVs.

Scenarios
---------
A  Nominal                     cold, unworn, small latent excitation
B  Extreme thermal / wear      95 C, wear 0.55  -> torque efficiency ~0.2,
                               i.e. far outside the linearisation LQR was
                               designed at
C  Stochastic disturbance      warm and worn, plus Gaussian sensor noise on the
                               state feedback and Gaussian actuation noise on
                               the applied torque

Metrics
-------
RMSE          root-mean-square position error over the episode (rad)
Settle (s)    last time the position leaves the +/- 2% settling band, plus one
              step; reported as the horizon if it never settles
Overshoot     peak excursion past the setpoint on the far side (rad)
Effort        integral of u^2 dt (N^2 m^2 s), the control energy
Wear          accumulated structural wear at the end of the episode
Cert %        (operator only) fraction of steps where the commanded torque
              provably satisfied the Lyapunov decay condition, evaluated at the
              measured state. In scenario C the measured state carries sensor
              noise and the plant adds actuation noise after the command is
              issued, so certification there is a statement about the commanded
              torque at the measured state, not about the realised torque at
              the true state. Read scenario C's Cert % accordingly.
Proj %        fraction of steps where the raw operator command violated the
              condition and the projection had to intervene
"""

from __future__ import annotations

import os

# OpenMP duplicate-runtime guard. Must run before torch (or environment, which
# imports torch) is imported; otherwise this machine's conda + MKL stack aborts
# at import with "OMP: Error #15".
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import csv
import math
import time

import numpy as np
import torch

from environment import (
    AgingMotorEnv,
    AgingMotorDynamics,
    SystemParams,
    SCENARIOS,
    configure_torch,
    IDX_POS,
    IDX_WEAR,
)
from controllers import PIDController, LQRController, CompoundOperatorController
from train import train, load_controller, DEFAULT_CKPT
from batched_eval import run_batched

HERE = os.path.dirname(os.path.abspath(__file__))
EPISODE_CSV = os.path.join(HERE, "results_episodes.csv")
SUMMARY_CSV = os.path.join(HERE, "results_summary.csv")
PARETO_CSV = os.path.join(HERE, "pareto_frontier_data.csv")


# --------------------------------------------------------------------------- #
# Episode execution and metrics
# --------------------------------------------------------------------------- #
def run_episode(env: AgingMotorEnv, ctrl, seed: int, scenario: str) -> dict:
    ctrl.reset()
    obs, info = env.reset(seed=seed, scenario=scenario)

    dt = env.p.dt
    pos0 = env.state[IDX_POS]
    positions, efforts = [], []
    certified = 0
    certified_full = 0
    projected = 0
    effort_R = 0.0                       # exact cumulative integral of u^T R u dt
    steps = 0
    R = 1.0                              # scalar control-weight; u^T R u = R u^2

    for _ in range(env.max_steps):
        u = ctrl.act(obs)
        obs, _, term, trunc, info = env.step(u)
        positions.append(env.state[IDX_POS])
        efforts.append(u * u * dt)
        effort_R += R * u * u * dt
        steps += 1
        if isinstance(ctrl, CompoundOperatorController):
            certified += int(ctrl.last.certified)
            certified_full += int(ctrl.last.certified_full)
            projected += int(ctrl.last.projected)
        if term:
            break

    pos = np.asarray(positions)
    if not np.isfinite(pos).all():
        pos = np.nan_to_num(pos, nan=1e3, posinf=1e3, neginf=-1e3)

    rmse = float(np.sqrt(np.mean(pos**2)))

    # Settling: 2% of the initial displacement, with an absolute floor so a
    # tiny initial error does not demand impossible precision.
    band = max(0.02 * abs(pos0), 0.01)
    outside = np.nonzero(np.abs(pos) > band)[0]
    if len(outside) == 0:
        settle = 0.0                     # started and stayed inside the band
    elif outside[-1] >= steps - 1:
        settle = float("inf")            # still outside at the final sample
    else:
        settle = float((outside[-1] + 1) * dt)

    # Overshoot: peak excursion past the setpoint on the opposite side of the
    # initial displacement.
    overshoot = float(max(0.0, -np.sign(pos0) * np.min(np.sign(pos0) * pos)))

    is_op = isinstance(ctrl, CompoundOperatorController)
    return {
        "rmse": rmse,
        "settle": settle,
        "overshoot": overshoot,
        "effort": float(np.sum(efforts)),
        "effort_R": float(effort_R),     # integral of u^T R u dt, R = 1
        "wear": float(env.state[IDX_WEAR]),
        "final_pos": float(pos[-1]),
        "energy": env.get_true_lyapunov_energy(),
        "cert_pct": 100.0 * certified / max(1, steps) if is_op else float("nan"),
        "cert_full_pct": 100.0 * certified_full / max(1, steps) if is_op else float("nan"),
        "proj_pct": 100.0 * projected / max(1, steps) if is_op else float("nan"),
        # The boundary-jump statistics are instrumented in the batched evaluator,
        # which is what main() uses; the single-instance path keeps the keys so
        # both paths return the same schema.
        "jump_mean_abs": float("nan"),
        "jump_max_pos": float("nan"),
        "jump_mean": float("nan"),
        "diverged": bool(not np.isfinite(pos).all() or abs(pos[-1]) > 5.0),
    }


def fmt(v: float, w: int = 8, p: int = 3) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return " " * (w - 1) + "-"
    if isinstance(v, float) and math.isinf(v):
        return f"{'n/a':>{w}}"
    return f"{v:>{w}.{p}f}"


def export_pareto(rows: list, agg: dict):
    """Write the overshoot-vs-effort Pareto data.

    The architecture's claim is not "lower RMSE" -- it does not beat a tuned LQR
    on RMSE. The claim is a better trade on the axis a machine operator actually
    cares about: mechanical strain (overshoot amplitude, which drives fatigue and
    wear) against energy spent to achieve it (integral of u^T R u). This file is
    the raw data for that frontier.

    Two granularities are written:
      - one row per (scenario, controller, seed): the point cloud,
      - the per-controller means are recoverable from results_summary.csv.

    The `dominated_by` column flags, for each operator point, whether any
    classical point in the same scenario beats it on BOTH overshoot and effort
    at once (i.e. strictly dominates it). An empty flag means the operator point
    sits on or below the classical frontier -- the quantitative proof that the
    overshoot reduction is not bought with excess energy.
    """
    # Group episode points by scenario for the domination test.
    by_scenario: dict = {}
    for r in rows:
        by_scenario.setdefault(r["scenario"], []).append(r)

    out = []
    for r in rows:
        sc = r["scenario"]
        classical = [q for q in by_scenario[sc]
                     if q["controller"] in ("PID", "LQR")]
        dominated_by = ""
        if r["controller"] == "NeuralOperator":
            for q in classical:
                # strict domination: classical no worse on both axes, better on
                # at least one.
                le = (q["overshoot"] <= r["overshoot"] and q["effort_R"] <= r["effort_R"])
                lt = (q["overshoot"] < r["overshoot"] or q["effort_R"] < r["effort_R"])
                if le and lt:
                    dominated_by = q["controller"]
                    break
        out.append({
            "scenario": sc,
            "controller": r["controller"],
            "seed": r["seed"],
            "overshoot_rad": r["overshoot"],
            "control_effort_uRu": r["effort_R"],
            "rmse_rad": r["rmse"],
            "settle_s": r["settle"] if math.isfinite(r["settle"]) else "",
            "wear_final": r["wear"],
            "cert_pct": r["cert_pct"] if not math.isnan(r["cert_pct"]) else "",
            "cert_full_pct": r["cert_full_pct"] if not math.isnan(r["cert_full_pct"]) else "",
            "dominated_by": dominated_by,
        })

    with open(PARETO_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)

    # Console summary of the frontier claim: overshoot reduction vs effort ratio
    # against the best classical baseline, per scenario, on the means.
    print()
    print("=" * 78)
    print("PARETO SUMMARY  (operator vs best classical, mean over seeds)")
    print("=" * 78)
    print(f"{'Scenario':<10}{'dOvershoot':>13}{'dEffort(uRu)':>15}{'verdict':>28}")
    print("-" * 66)
    for k in ["A", "B", "C"]:
        op = agg[(k, "NeuralOperator")]
        # best classical on overshoot is the fair reference for a strain claim
        cls = min([agg[(k, "PID")], agg[(k, "LQR")]], key=lambda s: s["overshoot"])
        d_over = 100.0 * (op["overshoot"] - cls["overshoot"]) / max(cls["overshoot"], 1e-9)
        d_eff = 100.0 * (op["effort_R"] - cls["effort_R"]) / max(cls["effort_R"], 1e-9)
        if d_over < 0 and d_eff <= 5:
            verdict = "strain down, energy not up"
        elif d_over < 0:
            verdict = "strain down, energy up"
        else:
            verdict = "no strain improvement"
        print(f"{k:<10}{d_over:>12.1f}%{d_eff:>14.1f}%{verdict:>28}")


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="PID vs LQR vs compound neural operator.")
    ap.add_argument("--seeds", type=int, default=15, help="episodes per scenario")
    ap.add_argument("--train", action="store_true", help="force retraining")
    ap.add_argument("--iters", type=int, default=330, help="training iterations")
    ap.add_argument("--ckpt", type=str, default=DEFAULT_CKPT)
    ap.add_argument("--no-train", action="store_true", help="fail rather than train")
    a = ap.parse_args()

    configure_torch(seed=0)
    params = SystemParams()
    dyn = AgingMotorDynamics(params)

    # --- operator: load or train ------------------------------------- #
    if a.train or not os.path.exists(a.ckpt):
        if a.no_train:
            raise SystemExit(f"no checkpoint at {a.ckpt} and --no-train was set")
        print("=" * 78)
        print("TRAINING COMPOUND OPERATOR (no checkpoint found or --train given)")
        print("=" * 78)
        t0 = time.time()
        train(iters=a.iters, out=a.ckpt)
        print(f"training wall time: {time.time() - t0:.1f} s\n")

    operator = load_controller(a.ckpt, dynamics=dyn)
    print(f"loaded operator checkpoint: {a.ckpt}")

    lqr = LQRController(dynamics=dyn, u_max=params.u_max, u_min=params.u_min)
    print(f"LQR designed at T={lqr.temp0:.1f} C, W={lqr.wear0:.2f}; "
          f"|K| = {np.linalg.norm(lqr.K):.2f}, "
          f"max Re(eig) = {lqr.closed_loop_eigs.real.max():.3f}\n")

    controllers = {
        "PID": PIDController(dt=params.dt, u_max=params.u_max, u_min=params.u_min),
        "LQR": lqr,
        "NeuralOperator": operator,
    }

    rows = []
    agg: dict = {}
    for sc_key in ["A", "B", "C"]:
        sc = SCENARIOS[sc_key]
        print("=" * 78)
        print(f"SCENARIO {sc_key}: {sc.label}")
        print(f"  T0 = {sc.temp0:.0f} C   W0 = {sc.wear0:.2f}   "
              f"sensor sigma = {sc.sensor_noise:.3f}   act sigma = {sc.actuator_noise:.2f}   "
              f"horizon = {sc.horizon:.0f} s")
        print("=" * 78)
        header = (f"{'controller':<16}{'RMSE':>9}{'Settle(s)':>11}{'Overshoot':>11}"
                  f"{'Effort':>11}{'Wear':>10}{'Cert%':>8}{'CertF%':>8}{'Proj%':>8}")
        print(header)
        print("-" * len(header))

        for name, ctrl in controllers.items():
            seed_list = [1000 + s for s in range(a.seeds)]
            per_seed = run_batched(dyn, params, sc_key, seed_list, ctrl)
            for s, m in zip(seed_list, per_seed):
                rows.append({"scenario": sc_key, "controller": name, "seed": s, **m})

            def stat(key):
                # NaN and inf mean different things and must not collapse
                # together: NaN is "not applicable to this controller" (the
                # certification columns for PID and LQR), inf is "never settled
                # within the episode". Statistics are taken over the finite
                # values only; sigma is the population std across the seed sweep.
                vals = [m[key] for m in per_seed]
                if all(math.isnan(v) for v in vals):
                    return float("nan"), float("nan")
                finite = [v for v in vals if np.isfinite(v)]
                if not finite:
                    return float("inf"), float("nan")
                return float(np.mean(finite)), float(np.std(finite))

            summary = {}
            for k in ["rmse", "settle", "overshoot", "effort", "effort_R", "wear",
                      "cert_pct", "cert_full_pct", "proj_pct",
                      "jump_mean_abs", "jump_max_pos", "jump_mean"]:
                mu, sd = stat(k)
                summary[k] = mu
                summary[k + "_std"] = sd
            summary["diverged"] = sum(m["diverged"] for m in per_seed)
            summary["n_seeds"] = len(per_seed)
            agg[(sc_key, name)] = summary

            print(f"{name:<16}{fmt(summary['rmse'],9,4)}{fmt(summary['settle'],11,2)}"
                  f"{fmt(summary['overshoot'],11,4)}{fmt(summary['effort'],11,2)}"
                  f"{fmt(summary['wear'],10,5)}{fmt(summary['cert_pct'],8,1)}"
                  f"{fmt(summary['cert_full_pct'],8,1)}{fmt(summary['proj_pct'],8,1)}")
        print()

    # --- headline comparison ----------------------------------------- #
    print("=" * 78)
    print("RMSE MATRIX  (rad, mean over seeds; lower is better)")
    print("=" * 78)
    print(f"{'controller':<16}" + "".join(f"{'Scen ' + k:>14}" for k in ['A', 'B', 'C']))
    print("-" * 58)
    for name in controllers:
        line = f"{name:<16}"
        for k in ["A", "B", "C"]:
            line += f"{agg[(k, name)]['rmse']:>14.4f}"
        print(line)

    print()
    print("relative to the best classical baseline per scenario:")
    for k in ["A", "B", "C"]:
        best_cls = min(agg[(k, "PID")]["rmse"], agg[(k, "LQR")]["rmse"])
        op = agg[(k, "NeuralOperator")]["rmse"]
        delta = 100.0 * (op - best_cls) / best_cls
        verdict = "better" if delta < 0 else "worse"
        print(f"  Scenario {k}: operator {abs(delta):5.1f}% {verdict} "
              f"(operator {op:.4f} vs best classical {best_cls:.4f})")

    # --- mean +/- std matrix over the seed sweep --------------------- #
    print()
    print("=" * 78)
    print(f"MEAN +/- STD OVER {a.seeds} SEEDS")
    print("=" * 78)
    for metric, label, prec in [("rmse", "RMSE (rad)", 4),
                                ("overshoot", "Max overshoot (rad)", 4),
                                ("effort_R", "Control effort  int u^2 dt", 3)]:
        print(f"\n{label}")
        print(f"{'controller':<16}" + "".join(f"{'Scen ' + k:>22}" for k in ['A', 'B', 'C']))
        print("-" * 82)
        for name in controllers:
            line = f"{name:<16}"
            for k in ["A", "B", "C"]:
                s = agg[(k, name)]
                line += f"{s[metric]:>11.{prec}f} +/-{s[metric + '_std']:>7.{prec}f}"
            print(line)

    # --- safety-wrapper robustness across the whole sweep ------------- #
    print()
    print("=" * 78)
    print("SAFETY WRAPPER ROBUSTNESS (operator, all seeds)")
    print("=" * 78)
    total_div = 0
    total_ep = 0
    for k in ["A", "B", "C"]:
        s = agg[(k, "NeuralOperator")]
        total_div += s["diverged"]
        total_ep += s["n_seeds"]
        print(f"  Scenario {k}: {s['diverged']}/{s['n_seeds']} episodes diverged | "
              f"mean cert {s['cert_pct']:.1f}% (full-state {s['cert_full_pct']:.1f}%) | "
              f"mean projection rate {s['proj_pct']:.1f}%")

    # Certificate boundary jump Delta_k at the 10 Hz context switch (manuscript
    # Remark 2). This is the discrete quantity the chained comparison bound pays
    # for. max_pos is the per-episode worst positive jump, i.e. the empirical
    # candidate for Delta_bar; the implied episode-level bound follows from
    #     limsup V <= eps/alpha + Delta_bar / (1 - exp(-alpha * T_s)).
    alpha, T_s, eps_relax = 0.5, 0.1, 1e-4
    amp = 1.0 / (1.0 - math.exp(-alpha * T_s))
    print()
    print("=" * 78)
    print("CERTIFICATE BOUNDARY JUMP  (operator, at each 10 Hz context switch)")
    print("=" * 78)
    print(f"{'Scenario':<10}{'mean |dV|':>12}{'mean dV':>12}"
          f"{'worst +dV':>12}{'implied limsup V':>20}")
    print("-" * 66)
    for k in ["A", "B", "C"]:
        s = agg[(k, "NeuralOperator")]
        implied = eps_relax / alpha + max(s["jump_max_pos"], 0.0) * amp
        print(f"{k:<10}{s['jump_mean_abs']:>12.3e}{s['jump_mean']:>12.3e}"
              f"{s['jump_max_pos']:>12.3e}{implied:>20.3e}")
    print(f"  amplification 1/(1-exp(-alpha*T_s)) = {amp:.2f} "
          f"at alpha={alpha}, T_s={T_s}s")
    blocked = total_ep - total_div
    print(f"  Overall: {blocked}/{total_ep} operator episodes finished without boundary "
          f"divergence ({100.0 * blocked / max(1, total_ep):.1f}%).")

    # --- CSV exports --------------------------------------------------- #
    with open(EPISODE_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    with open(SUMMARY_CSV, "w", newline="") as fh:
        fields = ["scenario", "controller", "n_seeds",
                  "rmse", "rmse_std", "settle", "overshoot", "overshoot_std",
                  "effort", "effort_R", "effort_R_std", "wear",
                  "cert_pct", "cert_full_pct", "proj_pct",
                  "jump_mean_abs", "jump_max_pos", "jump_mean", "jump_max_pos_std",
                  "diverged"]
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for (sc_key, name), s in agg.items():
            w.writerow({"scenario": sc_key, "controller": name, **s})

    export_pareto(rows, agg)

    print(f"\nwrote {EPISODE_CSV}")
    print(f"wrote {SUMMARY_CSV}")
    print(f"wrote {PARETO_CSV}")


if __name__ == "__main__":
    main()
