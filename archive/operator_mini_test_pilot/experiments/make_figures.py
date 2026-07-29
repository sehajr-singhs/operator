"""Regenerate every figure from results/*.json. Clean matplotlib, no chartjunk,
every figure produced by a script and traceable to a JSON. Figures are written to
both static/figures (site) and paper/figures (paper)."""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUTS = [os.path.join(ROOT, "static", "figures"), os.path.join(ROOT, "paper", "figures")]
for o in OUTS:
    os.makedirs(o, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True,
    "font.family": "DejaVu Sans",
})
C = dict(fixed="#c0392b", gs="#2e86de", op="#1e8449", accent="#8e44ad", warm="#e67e22")


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def save(fig, name):
    for o in OUTS:
        fig.savefig(os.path.join(o, name), bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def fig_plant_drift():
    d = load("plant_validation.json")
    if not d:
        return
    ol = d["open_loop"]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot(ol["fresh"]["t"], ol["fresh"]["omega"], color=C["gs"], label="fresh (w=0)")
    ax[0].plot(ol["aged"]["t"], ol["aged"]["omega"], color=C["fixed"], label="aged (w=0.8)")
    ax[0].axhline(d["params"]["omega_star"], ls="--", color="gray", lw=1)
    ax[0].set_xlabel("time (s)"); ax[0].set_ylabel("speed (rad/s)")
    ax[0].set_title("same input voltage, different speed"); ax[0].legend(frameon=False)
    ax[1].plot(ol["fresh"]["t"], ol["fresh"]["theta"], color=C["gs"], label="fresh")
    ax[1].plot(ol["aged"]["t"], ol["aged"]["theta"], color=C["fixed"], label="aged")
    ax[1].set_xlabel("time (s)"); ax[1].set_ylabel("winding rise (degC)")
    ax[1].set_title("the aged machine runs hotter"); ax[1].legend(frameon=False)
    save(fig, "plant_drift.png")


def fig_margin_vs_wear():
    """Headline: certified safe region vs wear, operator (per seed) vs baselines."""
    d0 = load("operator_across_aging_seed0.json")
    if not d0:
        return
    rows0 = d0["rows"]
    wears = [r["wear"] for r in rows0]
    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    ax.plot(wears, [r["fixed_lqr_rho"] for r in rows0], "o-", color=C["fixed"], lw=2,
            label="fixed LQR (blind to wear)")
    ax.plot(wears, [r["gs_lqr_rho"] for r in rows0], "s--", color=C["gs"], lw=1.6,
            label="gain-scheduled LQR (adaptive)")
    first = True
    for s in range(5):
        d = load(f"operator_across_aging_seed{s}.json")
        if not d:
            continue
        w = [r["wear"] for r in d["rows"]]; rho = [r["operator_rho"] for r in d["rows"]]
        ax.plot(w, rho, "-", color=C["op"], alpha=0.55, lw=1.4,
                label="operator (per seed)" if first else None)
        first = False
    ax.set_xlabel("wear level w"); ax.set_ylabel(r"certified safe region $\rho$")
    ax.set_title("certified safe region under saturation, across aging")
    ax.legend(frameon=False, fontsize=9.5); ax.set_ylim(bottom=-0.05)
    ax.annotate("one seed fails to\ncertify at high wear", xy=(0.9, 0.05), xytext=(0.55, 0.7),
                fontsize=8.5, color=C["op"],
                arrowprops=dict(arrowstyle="->", color=C["op"], lw=1))
    save(fig, "margin_vs_wear.png")


def fig_pi_transient():
    d = load("baseline_across_aging.json")
    if not d:
        return
    rows = d["rows"]
    w = [r["wear"] for r in rows]
    settle = [r["pi_transient"]["settling_s"] for r in rows]
    iae = [r["pi_transient"]["iae"] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot(w, settle, "o-", color=C["fixed"]); ax[0].set_xlabel("wear w")
    ax[0].set_ylabel("settling time (s)"); ax[0].set_title("fixed PID settles slower with age")
    ax[1].plot(w, iae, "o-", color=C["warm"]); ax[1].set_xlabel("wear w")
    ax[1].set_ylabel("integrated tracking error"); ax[1].set_title("and tracks worse")
    save(fig, "pi_transient.png")


def fig_bound_ladder():
    d = load("operator_certify.json")
    if not d:
        return
    bl = d["bound_ladder"]
    names = ["IBP", "CROWN", "CROWN-Optimized"]
    vals = [bl[n]["lower_bound"] for n in names]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    cols = [C["fixed"] if v < 0 else C["op"] for v in vals]
    ax.bar(names, vals, color=cols)
    ax.axhline(0, color="black", lw=1)
    ax.set_ylabel("certified lower bound on F")
    ax.set_title("only the tightest bound certifies")
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.1f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
    save(fig, "bound_ladder.png")


def fig_pole_drift():
    d = load("plant_validation.json")
    if not d:
        return
    pd = d["pole_drift"]
    w = pd["wear"]; poles = np.array(pd["poles"])
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.plot(w, poles[:, 0], "-", color=C["gs"], label="slow (mechanical) pole")
    ax.set_xlabel("wear w"); ax.set_ylabel("slow pole real part (1/s)")
    ax.set_title("aging speeds the mechanical mode (more damping)")
    ax.legend(frameon=False)
    save(fig, "pole_drift.png")


if __name__ == "__main__":
    fig_plant_drift()
    fig_pole_drift()
    fig_pi_transient()
    fig_margin_vs_wear()
    print("figures done")
