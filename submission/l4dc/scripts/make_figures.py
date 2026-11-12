"""Figures for the L4DC submission, drawn only from results files:
  results/recertify_sound.json  (2-state pilot and switched v2 radii, corrected BaB)
  ../../results_episodes.csv     (100-state per-seed episode metrics)
Run from the repository root:  python submission/l4dc/scripts/make_figures.py
"""
import os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
SUB = os.path.join(ROOT, "submission", "l4dc")
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif",
                     "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
                     "axes.titlesize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "lines.linewidth": 1.3})
BLUE, ORANGE, GREEN, PINK, GREY = "#0072B2", "#E69F00", "#009E73", "#CC79A7", "0.45"

R = json.load(open(os.path.join(SUB, "results", "recertify_sound.json")))

# ---------------- Figure 1: certified radius across wear ----------------
fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.3))
p = R["pilot"]; W = p["wears"]; st = p["strict"]
for k in range(5):
    y = [r["certified_rho"] for r in st[f"operator_seed{k}"]]
    a.plot(W, np.array(y) + (k - 2) * 0.012, "-o", ms=2.5, color=GREEN if y[-1] > 0 else PINK,
           alpha=0.85, label=("learned, 4 seeds" if k == 0 else ("learned, seed 2" if k == 2 else None)))
a.plot(W, [r["certified_rho"] for r in st["fixed_lqr"]], "-s", ms=2.5, color=BLUE, label="fixed LQR")
a.plot(W, [r["certified_rho"] for r in st["gs_lqr"]], "--^", ms=2.5, color=ORANGE, label="gain-scheduled LQR")
a.axhline(2.956, color=GREY, lw=0.7, ls=":"); a.text(0.0, 3.03, "search ceiling (2.956)", fontsize=6, color=GREY)
a.set_xlabel("wear $w$"); a.set_ylabel(r"certified radius $\rho$ (normalized)")
a.set_title(r"(a) single quadratic, $\alpha=4$, strict condition"); a.set_ylim(-0.1, 3.25)
a.legend(loc=(0.42, 0.22), frameon=False)

v = R["v2"]; W2 = v["wears"]
cols = [GREEN, "#56B4E9", ORANGE, BLUE, PINK]
for k in range(5):
    y0 = [r["certified_rho_clf_original_enclosure"] for r in v["seeds"][str(k)]]
    b.plot(W2, np.array(y0) + (k - 2) * 0.012, ":", lw=0.9, color=cols[k], alpha=0.55)
    y = [r["certified_rho_clf"] for r in v["seeds"][str(k)]]
    b.plot(W2, np.array(y) + (k - 2) * 0.03, "o", ms=3.5, color=cols[k], label=f"seed {k}")
b.axhline(2.463, color=GREY, lw=0.7, ls=":"); b.text(0.0, 2.52, "search ceiling (2.463)", fontsize=6, color=GREY)
b.axvspan(0.9, 1.02, color="0.92", lw=0); b.text(0.905, 1.0, "past\ntraining", fontsize=6, color=GREY)
b.text(0.35, 1.55, "dotted: unsound enclosure\n(archived values)", fontsize=6, color=GREY)
b.set_xlabel("wear $w$"); b.set_ylabel(r"CLF-feasible radius $\rho$")
b.set_title("(b) max of 4 quadratics, CLF feasibility"); b.set_ylim(-0.1, 2.75); b.set_xlim(-0.03, 1.02)
b.legend(loc=(0.02, 0.18), frameon=False, ncol=2)
fig.tight_layout(w_pad=1.5)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(SUB, "figures", f"fig_radius.{ext}"), dpi=220)
plt.close(fig)

# ---------------- Figure 2: 100-state paired per-seed differences ----------------
df = pd.read_csv(os.path.join(ROOT, "results_episodes.csv"))
fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.0))
specs = [("rmse", "rel", "RMSE vs LQR (%)"), ("overshoot", "abs", "overshoot minus LQR (rad)"),
         ("effort", "rel", r"effort $\int u^2dt$ vs LQR (%)")]
rng = np.random.default_rng(0)
for ax, (m, kind, lab) in zip(axes, specs):
    for i, sc in enumerate("ABC"):
        op = df[(df.scenario == sc) & (df.controller == "NeuralOperator")].set_index("seed")[m]
        lq = df[(df.scenario == sc) & (df.controller == "LQR")].set_index("seed")[m]
        d = (op - lq) / lq * 100 if kind == "rel" else op - lq
        x = i + rng.uniform(-0.12, 0.12, len(d))
        ax.scatter(x, d.values, s=7, color=[GREEN if t < 0 else PINK for t in d.values], lw=0)
        ax.plot([i - 0.22, i + 0.22], [d.mean()] * 2, color="k", lw=1.0)
    ax.axhline(0, color=GREY, lw=0.7)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["A nominal", "B hot+worn", "C noisy"])
    ax.set_title(lab)
fig.tight_layout(w_pad=1.0)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(SUB, "figures", f"fig_paired.{ext}"), dpi=220)
plt.close(fig)
print("figures written")
