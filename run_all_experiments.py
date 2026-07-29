"""
run_all_experiments.py
======================

Single-command replication of the entire study:

    python run_all_experiments.py

It trains the compound operator from scratch (330 iterations with on-policy
aggregation), runs the 15-seed vectorized evaluation, regenerates the figure, and
synchronizes the web portal. Every artifact the manuscript cites is produced here:
operator_ckpt.pt, results_summary.csv, pareto_frontier_data.csv,
results_episodes.csv, and nature_figure_1.pdf / .png.

The portal sync (sync_site) rebuilds the 15-seed table inside index.html directly
from results_summary.csv and stages the page, its stylesheet, the figure and the
data into docs/ for GitHub Pages. The table is generated rather than transcribed,
so the published numbers cannot drift from the ones the evaluation just measured.

Reproducibility notes for this machine:
  - KMP_DUPLICATE_LIB_OK=TRUE is set before torch is imported (conda + MKL stack;
    without it torch aborts at import with "OMP: Error #15").
  - The script uses the interpreter that launched it (sys.executable), so run it
    with the environment's python (here, the Anaconda interpreter that has torch).
  - Training occasionally hits a native OpenMP abort under that duplicate-lib
    workaround. train.py checkpoints every 25 iterations, and this script
    auto-resumes from the last checkpoint until the run reaches the target, so a
    single command completes cleanly regardless of those aborts.

Quick smoke test (small run into the same filenames):
    NOC_ITERS=35 NOC_SEEDS=2 python run_all_experiments.py
"""

import os

# OpenMP duplicate-runtime guard, before anything imports torch.
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import csv
import io
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PYTHON = sys.executable
CKPT = os.path.join(HERE, "operator_ckpt.pt")

# Web portal. index.html carries the narrative and is hand-written; the data table
# inside it is machine-generated from results_summary.csv on every run, so the page
# can never quote a number the pipeline did not just produce. DOCS is the
# self-contained GitHub Pages publish folder.
SITE_HTML = os.path.join(HERE, "index.html")
SITE_CSS = os.path.join(HERE, "styles.css")
DOCS = os.path.join(HERE, "docs")
DATA_BEGIN = "<!-- DATA:BEGIN -->"
DATA_END = "<!-- DATA:END -->"

ITERS = int(os.environ.get("NOC_ITERS", "330"))
SEEDS = int(os.environ.get("NOC_SEEDS", "15"))
TRACKING_WEIGHT = 20.0
RELAX = 1e-4
MAX_TRAIN_ATTEMPTS = 40


def _rule(ch="="):
    print(ch * 78, flush=True)


def _ckpt_iters():
    """Iterations completed in the current checkpoint, 0 if none/unreadable."""
    if not os.path.exists(CKPT):
        return 0
    try:
        import torch
        d = torch.load(CKPT, map_location="cpu", weights_only=False)
        return int(d.get("iters_done", 0))
    except Exception:
        return 0


def run_step(cmd, desc):
    _rule()
    print(f"STEP: {desc}", flush=True)
    print(f"  $ {' '.join(cmd)}", flush=True)
    _rule("-")
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=HERE)
    print(f"  -> exit {proc.returncode} in {time.time() - t0:.1f}s", flush=True)
    return proc.returncode


def train_to_target():
    """Train from scratch to ITERS, auto-resuming past native OpenMP aborts.

    The checkpoint is removed once at the start so the run is genuinely from
    scratch; each attempt then resumes from the most recent 25-iteration
    autosave, so intermittent native aborts cost at most 25 iterations, never the
    whole run.
    """
    if os.path.exists(CKPT):
        os.remove(CKPT)
    done = 0
    attempts = 0
    while done < ITERS:
        attempts += 1
        if attempts > MAX_TRAIN_ATTEMPTS:
            raise SystemExit(
                f"training stuck at {done}/{ITERS} after {MAX_TRAIN_ATTEMPTS} attempts")
        remaining = ITERS - done
        resume = done > 0 and os.path.exists(CKPT)
        cmd = [PYTHON, "-u", "train.py",
               "--iters", str(remaining),
               "--tracking-weight", str(TRACKING_WEIGHT),
               "--onpolicy-every", "10",
               "--seed", "0"]
        if resume:
            cmd.append("--resume")
        rc = run_step(cmd, f"train to {ITERS} (have {done}, attempt {attempts})")
        new_done = _ckpt_iters()
        if new_done <= done and rc != 0:
            print("  (native abort with no progress; retrying resume)", flush=True)
        done = max(done, new_done)
    print(f"training complete: {done} iterations", flush=True)


def summary_block():
    import csv
    path = os.path.join(HERE, "results_summary.csv")
    if not os.path.exists(path):
        print("no results_summary.csv to summarize", flush=True)
        return
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    _rule()
    print(f"FINAL EXECUTION SUMMARY  (mean over {SEEDS} seeds)", flush=True)
    _rule()
    print(f"{'scenario':<10}{'controller':<16}{'RMSE':>9}{'overshoot':>11}"
          f"{'effort':>10}{'cert%':>8}{'div':>6}", flush=True)
    print("-" * 70, flush=True)
    for r in rows:
        cert = r.get("cert_pct", "")
        cert = "" if cert in ("", "nan") else f"{float(cert):.1f}"
        print(f"{r['scenario']:<10}{r['controller']:<16}"
              f"{float(r['rmse']):>9.4f}{float(r['overshoot']):>11.4f}"
              f"{float(r['effort_R']):>10.2f}{cert:>8}{int(float(r['diverged'])):>6}",
              flush=True)


CTRL_LABEL = {"PID": "PID", "LQR": "LQR", "NeuralOperator": "Operator"}
NA_CELL = '<td class="na">&ndash;</td>'


def _cell(mu, sd, prec):
    """One numeric cell: mean at `prec` decimals with its standard deviation in a
    muted span. Blank sigma for metrics the sweep reports without one."""
    if mu is None or mu != mu:                       # None or NaN
        return NA_CELL
    txt = f"{mu:.{prec}f}"
    if sd is None or sd != sd:
        return f"<td>{txt}</td>"
    return f'<td>{txt} <span class="sd">&plusmn;{sd:.{prec}f}</span></td>'


def _table_rows():
    """Build the <tbody> rows of the 15-seed matrix from results_summary.csv.

    This is the data binding: the page's table is derived from the artifact the
    evaluation just wrote, so a stale number cannot survive a run. Row identity
    (`data-scen`) is what the page's scenario filter reads.
    """
    path = os.path.join(HERE, "results_summary.csv")
    if not os.path.exists(path):
        return None
    with open(path, newline="") as fh:
        rows = {(r["scenario"], r["controller"]): r for r in csv.DictReader(fh)}

    def num(r, key):
        v = r.get(key, "")
        if v in ("", "nan", "NaN"):
            return float("nan")
        return float(v)

    out = []
    for scen in ["A", "B", "C"]:
        for i, ctrl in enumerate(["PID", "LQR", "NeuralOperator"]):
            r = rows.get((scen, ctrl))
            if r is None:
                continue
            cls = []
            if ctrl == "NeuralOperator":
                cls.append("op")
            if i == 0:
                cls.append("scen-edge")
            attr = f' class="{" ".join(cls)}"' if cls else ""
            cells = [
                f"<td>{scen}</td>",
                f"<td>{CTRL_LABEL[ctrl]}</td>",
                _cell(num(r, "rmse"), num(r, "rmse_std"), 4),
                _cell(num(r, "overshoot"), num(r, "overshoot_std"), 4),
                _cell(num(r, "effort_R"), num(r, "effort_R_std"), 2),
                _cell(num(r, "cert_pct"), None, 1),
                _cell(num(r, "cert_full_pct"), None, 1),
                _cell(num(r, "proj_pct"), None, 1),
                f'<td>{int(float(r["diverged"]))}/{r["n_seeds"]}</td>',
            ]
            out.append(f'        <tr data-scen="{scen}"{attr}>')
            out.extend(f"          {c}" for c in cells)
            out.append("        </tr>")
    return "\n".join(out)


def sync_site():
    """Bind the freshly measured results into the web portal, then stage it.

    Two steps, in order:
      1. Rewrite the marked table block in index.html from results_summary.csv, so
         the frontend and the PyTorch run can never disagree.
      2. Copy the page, its stylesheet, the regenerated figure and the summary CSV
         into docs/, which GitHub Pages can serve directly with no build step.
    """
    _rule()
    print("STEP: sync web portal", flush=True)
    _rule("-")

    rows = _table_rows()
    if rows is None:
        print("  no results_summary.csv; skipping data binding", flush=True)
    elif not os.path.exists(SITE_HTML):
        print(f"  no {SITE_HTML}; skipping data binding", flush=True)
    else:
        html = io.open(SITE_HTML, encoding="utf-8").read()
        i, j = html.find(DATA_BEGIN), html.find(DATA_END)
        if i == -1 or j == -1 or j < i:
            print("  DATA markers missing from index.html; leaving table untouched",
                  flush=True)
        else:
            new = html[:i + len(DATA_BEGIN)] + "\n" + rows + "\n" + html[j:]
            changed = new != html
            if changed:
                io.open(SITE_HTML, "w", encoding="utf-8", newline="\n").write(new)
            n = rows.count("<tr ")
            print(f"  index.html table: {n} rows bound from results_summary.csv "
                  f"({'updated' if changed else 'already current'})", flush=True)

    # Stage the publishable folder.
    os.makedirs(DOCS, exist_ok=True)
    staged = []
    for name in ["index.html", "styles.css", "nature_figure_1.png",
                 "nature_figure_1.pdf", "results_summary.csv",
                 "pareto_frontier_data.csv"]:
        src = os.path.join(HERE, name)
        if not os.path.exists(src):
            print(f"  [skip] {name} not present", flush=True)
            continue
        shutil.copy2(src, os.path.join(DOCS, name))
        staged.append(name)
    print(f"  staged {len(staged)} files -> {DOCS}", flush=True)
    for name in staged:
        size = os.path.getsize(os.path.join(DOCS, name))
        print(f"    {name:26s} {size:>9,d} B", flush=True)
    # GitHub Pages for this repository is configured to serve the branch root, so
    # the root index.html is what goes live and docs/ is a staged mirror kept for
    # repositories (or a future reconfiguration) that publish from a subfolder.
    print("  publish: Pages serves the branch root; docs/ is a staged mirror",
          flush=True)


def main():
    _rule()
    print("NEURAL-OPERATOR CONTROL: FULL REPLICATION PIPELINE", flush=True)
    _rule()
    print(f"  python           : {PYTHON}", flush=True)
    print(f"  directory        : {HERE}", flush=True)
    print(f"  plant            : 100-state aging actuator, single input", flush=True)
    print(f"  fast loop        : 200 Hz mechanical (dt = 0.005 s)", flush=True)
    print(f"  slow loop        : 10 Hz thermal/wear (dt = 0.1 s)", flush=True)
    print(f"  projection relax : epsilon = {RELAX}", flush=True)
    print(f"  tracking weight  : {TRACKING_WEIGHT}", flush=True)
    print(f"  training iters   : {ITERS}   (override with NOC_ITERS)", flush=True)
    print(f"  eval seeds       : {SEEDS}   (override with NOC_SEEDS)", flush=True)
    print(f"  KMP guard        : KMP_DUPLICATE_LIB_OK="
          f"{os.environ['KMP_DUPLICATE_LIB_OK']}", flush=True)
    t0 = time.time()

    train_to_target()

    if run_step([PYTHON, "-u", "benchmark.py", "--no-train", "--seeds", str(SEEDS)],
                f"vectorized {SEEDS}-seed evaluation") != 0:
        raise SystemExit("evaluation step failed")

    if run_step([PYTHON, "-u", "generate_nature_figures.py"],
                "publication figure") != 0:
        raise SystemExit("figure step failed")

    sync_site()

    summary_block()

    _rule()
    print(f"PIPELINE COMPLETE in {time.time() - t0:.1f}s. Artifacts:", flush=True)
    for f in ["operator_ckpt.pt", "results_summary.csv", "pareto_frontier_data.csv",
              "results_episodes.csv", "nature_figure_1.pdf", "nature_figure_1.png",
              "index.html", "styles.css",
              os.path.join("docs", "index.html"),
              os.path.join("docs", "nature_figure_1.png"),
              os.path.join("docs", "results_summary.csv")]:
        tag = "OK" if os.path.exists(os.path.join(HERE, f)) else "MISSING"
        print(f"  [{tag}] {f}", flush=True)
    _rule()


if __name__ == "__main__":
    main()
