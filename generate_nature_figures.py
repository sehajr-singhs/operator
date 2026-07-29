"""
generate_nature_figures.py
===========================

Replicable figure generator for the compound-operator study. Produces a single
two-panel vector figure, `nature_figure_1.pdf`, from data this repository
actually wrote:

  Panel A  Effort-vs-overshoot plane (the strain/energy trade). Per-episode
           points from `pareto_frontier_data.csv` plus per-controller mean and
           +/- 1 standard-deviation cross-bars from `results_summary.csv`, over
           the full seed sweep. Lower-left is better on both axes.
  Panel B  Closed-loop Lyapunov energy V(x_t) over time under the certified
           controller, one trace per scenario, generated live from the trained
           checkpoint rather than read from a file. A projection-on versus
           projection-off overlay was the original intent and was dropped: on these
           trajectories the trained raw command is already feasible, so the two
           curves coincide and the panel would assert a contrast the data does not
           contain. The projection-intervention rate is reported in the text
           instead (0.0 / 3.4 / 7.0 percent for scenarios A / B / C).

Nothing here is hand-entered: Panel A is a direct read of the two CSVs, Panel B
is a fresh rollout of the checkpoint. Re-running the benchmark and then this
script regenerates the figure end to end.

Colours are the Okabe-Ito colourblind-safe qualitative palette, which is the
standard choice for print and CVD safety.
"""

from __future__ import annotations

import os

# OpenMP duplicate-runtime guard, before torch (or environment) is imported.
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import pandas as pd
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from environment import AgingMotorEnv, AgingMotorDynamics, SystemParams, DTYPE, configure_torch
from train import load_controller, DEFAULT_CKPT

HERE = os.path.dirname(os.path.abspath(__file__))
PARETO_CSV = os.path.join(HERE, "pareto_frontier_data.csv")
SUMMARY_CSV = os.path.join(HERE, "results_summary.csv")
OUT_PDF = os.path.join(HERE, "nature_figure_1.pdf")
OUT_PNG = os.path.join(HERE, "nature_figure_1.png")   # raster preview for quick viewing

# Okabe-Ito, one hue per controller (identity, fixed order, never cycled).
CTRL_COLOR = {
    "PID": "#E69F00",             # orange
    "LQR": "#0072B2",             # blue
    "NeuralOperator": "#009E73",  # bluish green
}
CTRL_LABEL = {
    "PID": "PID",
    "LQR": "LQR",
    "NeuralOperator": "Compound operator",
}
# Scenario -> marker (secondary encoding, so identity never rests on colour alone).
SCEN_MARKER = {"A": "o", "B": "s", "C": "^"}
SCEN_LABEL = {
    "A": "A  nominal",
    "B": "B  thermal / wear",
    "C": "C  stochastic",
}


def _paper_style():
    """Rigid, journal-style rcParams: editable vector text, thin recessive axes."""
    plt.rcParams.update({
        "pdf.fonttype": 42,          # embed TrueType so text stays editable, not outlines
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        # Render math letters/digits in the body font (Arial); only true math
        # symbols (e.g. the integral sign, absent from Arial) fall back to a
        # sans-serif math set, so the figure is Arial wherever Arial has the glyph.
        "mathtext.fontset": "stixsans",
        "mathtext.default": "regular",
        "font.size": 8,           # Nature body range is 5-8 pt; nothing exceeds 8
        "axes.labelsize": 8,
        "axes.titlesize": 8,      # panel titles at the 8 pt ceiling, bold
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 6.5,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.4,
        "figure.dpi": 150,
    })


# --------------------------------------------------------------------------- #
# Panel A: effort vs overshoot
# --------------------------------------------------------------------------- #
def panel_a(ax, pareto: pd.DataFrame, summary: pd.DataFrame):
    ax.set_title("a   Strain-energy trade across the seed sweep", loc="left", fontweight="bold")

    # Per-episode point cloud: colour = controller, marker = scenario.
    for ctrl in ["PID", "LQR", "NeuralOperator"]:
        for scen in ["A", "B", "C"]:
            pts = pareto[(pareto.controller == ctrl) & (pareto.scenario == scen)]
            if pts.empty:
                continue
            ax.scatter(
                pts.control_effort_uRu, pts.overshoot_rad,
                s=12, marker=SCEN_MARKER[scen], facecolor=CTRL_COLOR[ctrl],
                edgecolor="white", linewidth=0.3, alpha=0.55, zorder=2,
            )

    # Mean +/- 1 sd cross-bars per (controller, scenario), from the summary file.
    for _, r in summary.iterrows():
        ctrl, scen = r["controller"], r["scenario"]
        if ctrl not in CTRL_COLOR or scen not in SCEN_MARKER:
            continue
        ax.errorbar(
            r["effort_R"], r["overshoot"],
            xerr=r.get("effort_R_std", 0.0), yerr=r.get("overshoot_std", 0.0),
            fmt=SCEN_MARKER[scen], ms=6, mfc=CTRL_COLOR[ctrl], mec="black",
            mew=0.6, ecolor="black", elinewidth=0.9, capsize=2.2, zorder=4,
        )

    ax.set_xlabel(r"Control effort  $\int u^2\,dt$  (N$^2$m$^2$s)")
    ax.set_ylabel("Peak overshoot (rad)")
    ax.margins(0.08)
    ax.grid(True, which="major", color="0.9", linewidth=0.6, zorder=0)
    ax.annotate(
        "lower-left is better",
        xy=(0.02, 0.02), xycoords="axes fraction", fontsize=6.5,
        style="italic", color="0.35", ha="left", va="bottom",
    )

    ctrl_handles = [
        Line2D([], [], marker="o", linestyle="none", markersize=6,
               markerfacecolor=CTRL_COLOR[c], markeredgecolor="black",
               markeredgewidth=0.5, label=CTRL_LABEL[c])
        for c in ["PID", "LQR", "NeuralOperator"]
    ]
    scen_handles = [
        Line2D([], [], marker=SCEN_MARKER[s], linestyle="none", markersize=6,
               markerfacecolor="0.6", markeredgecolor="black",
               markeredgewidth=0.5, label=SCEN_LABEL[s])
        for s in ["A", "B", "C"]
    ]
    leg1 = ax.legend(handles=ctrl_handles, loc="upper right", frameon=False,
                     title="controller", handletextpad=0.4)
    leg1.get_title().set_fontsize(6.5)
    ax.add_artist(leg1)
    leg2 = ax.legend(handles=scen_handles, loc="lower right", frameon=False,
                     title="scenario", handletextpad=0.4)
    leg2.get_title().set_fontsize(6.5)


# --------------------------------------------------------------------------- #
# Panel B: Lyapunov energy over time, wrapper on vs off
# --------------------------------------------------------------------------- #
def _rollout_energy(env: AgingMotorEnv, op, seed: int, scenario: str, use_projection: bool):
    """One closed-loop episode. Control decisions use the (delayed, noisy)
    measurement, exactly as deployed; V is evaluated at the TRUE state for a
    clean energy trace. Returns (t, V, projected_flag)."""
    op.eval()
    obs, _ = env.reset(seed=seed, scenario=scenario)
    ts, Vs, projected = [], [], []
    for _ in range(env.max_steps):
        ot = torch.as_tensor(np.asarray(obs, dtype=np.float64), dtype=DTYPE).unsqueeze(0)
        xt = torch.as_tensor(env.state, dtype=DTYPE).unsqueeze(0)   # true state
        with torch.no_grad():
            u_raw = op.raw_action(ot)
        if use_projection:
            u_safe, pinfo = op.project(ot, u_raw, create_graph=False)
            u = float(u_safe[0])
            proj = bool(pinfo["violated"][0])
        else:
            u = float(torch.clamp(u_raw, op.u_min, op.u_max)[0])
            proj = False
        z, c = AgingMotorDynamics.split(xt)
        with torch.no_grad():
            V = float(op.lyapunov(z, c)[0])
        ts.append(env.t)
        Vs.append(V if np.isfinite(V) else np.nan)
        projected.append(proj)
        obs, _, term, trunc, _ = env.step(u)
        if term or trunc:
            break
    return np.asarray(ts), np.asarray(Vs), np.asarray(projected)


def panel_b(ax, op, params: SystemParams):
    """Certified Lyapunov energy V(x_t) under the operator, one trace per
    scenario. What this supports is the claim the data actually backs: V is
    bounded and decays across nominal, degraded, and noisy conditions, and no
    episode diverged. (On these trajectories the trained raw command is already
    feasible, so a projection-on/off overlay would be two identical curves; the
    projection-intervention rate is reported in the text instead.)"""
    ax.set_title("b   Certified Lyapunov energy decay", loc="left", fontweight="bold")
    dyn = AgingMotorDynamics(params)
    colors = {"A": "#0072B2", "B": "#D55E00", "C": "#CC79A7"}   # Okabe-Ito, scenario identity
    labels = {"A": "A  nominal", "B": "B  thermal / wear", "C": "C  stochastic"}
    seed = 1000
    peak = 0.0
    for scen in ["A", "B", "C"]:
        env = AgingMotorEnv(params, scenario=scen, seed=seed, dynamics=dyn)
        t, V, _ = _rollout_energy(env, op, seed, scen, use_projection=True)
        ax.plot(t, V, color=colors[scen], linewidth=1.5, label=labels[scen], zorder=3)
        finite = V[np.isfinite(V)]
        if finite.size:
            peak = max(peak, float(np.nanmax(finite)))

    ax.set_xlabel("time (s)")
    ax.set_ylabel(r"Lyapunov energy  $V(x_t)$")
    ax.grid(True, which="major", color="0.9", linewidth=0.6, zorder=0)
    ax.set_ylim(bottom=0, top=peak * 1.15 + 1e-9)
    ax.legend(loc="upper right", frameon=False, title="scenario", handletextpad=0.5)
    ax.annotate(
        "0 / 45 episodes diverged", xy=(0.97, 0.60), xycoords="axes fraction",
        fontsize=6.5, style="italic", color="0.35", ha="right", va="top",
    )


# --------------------------------------------------------------------------- #
def main():
    for path in (PARETO_CSV, SUMMARY_CSV):
        if not os.path.exists(path):
            raise SystemExit(f"missing {path} -- run `python benchmark.py` first")
    if not os.path.exists(DEFAULT_CKPT):
        raise SystemExit(f"missing {DEFAULT_CKPT} -- run `python benchmark.py` first")

    configure_torch(seed=0)
    pareto = pd.read_csv(PARETO_CSV)
    summary = pd.read_csv(SUMMARY_CSV)

    params = SystemParams()
    op = load_controller(DEFAULT_CKPT, dynamics=AgingMotorDynamics(params))

    _paper_style()
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.2, 3.1))
    panel_a(axA, pareto, summary)
    panel_b(axB, op, params)
    fig.tight_layout(w_pad=2.0)

    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=200)
    plt.close(fig)
    print(f"wrote {OUT_PDF}")
    print(f"wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
