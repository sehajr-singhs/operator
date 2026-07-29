# Archive: Operator Mini Test (pilot study)

This directory is a verbatim copy of the pilot study that preceded OPERATOR. It is
kept in full, not as a summary, so the result quoted in the lineage section of the
parent repository can be reproduced rather than taken on trust.

## Provenance

| | |
| --- | --- |
| Source working tree | `C:\Users\sehaj\operator` |
| Source repository | `https://github.com/sehajr-singhs/operator` |
| Commit at time of copy | `ed94632667b3a9449133b5a69bc88b3f75e19712` |
| Live site at time of copy | `https://sehajr-singhs.github.io/operator/` |
| Copied | 2026-07-29 |
| Author | Sehaj Singh |

**Recognition.** The Operator pilot line was a **semifinalist in an MIT
competition**. That credential belongs to this work, on this plant, and is recorded
here rather than on the parent repository, which is a different and later study.

## What is included

The complete tree: `src/` (9 modules, including `ibp_cert.py`, the vectorized
interval branch-and-bound certifier, and `verify.py`), `experiments/` (8 scripts,
including `cert_crosscheck.py`, the CROWN soundness cross-check), `tests/`,
`results/`, `data/`, `colab/`, `static/`, `paper/` with `main.tex` and a `main.pdf`
recompiled under the current title, `index.html`, `README.md`, `NOTES.md`,
`Makefile`, and `requirements.txt`.

## What is excluded, and why

- `.git/` and `__pycache__/`, which carry no research content.
- `arch/`, the switched, geometry-first v2 rebuild. It was untracked and unpublished
  in the source repository at the time of copy, so it is deliberately not duplicated
  into a repository that may be published. If it should ship, copy it in explicitly.

## What the pilot established

A permanent-magnet DC motor with a cited electrical, thermal, and
Arrhenius/Montsinger insulation-aging model, reduced to a 2-state error subsystem
(speed error, current error), with wear and winding temperature entering the
controller as explicit inputs.

- **The plant behaves.** Under identical voltage the fully worn machine reaches
  74.7 rad/s where the fresh one reaches 100, at a 62 °C winding rise against 26 °C,
  and voltage headroom to the rail falls from 8.9 V to 6.0 V.
- **The baseline degrades.** Fixed and gain-scheduled LQR lose **13% of their
  certified safe region** across aging (rho 1.99 to 1.73, and 1.99 to 1.69). The
  fixed PID's settling time doubles, 0.34 s to 0.72 s.
- **The operator holds the region.** On **four of five seeds** it certifies the full
  rho = 2.96 envelope from fresh to fully worn, roughly 70% larger than the baseline
  at full wear and flat across aging, cross-checked against CROWN with zero soundness
  contradictions over 24 boxes. The fifth seed certifies fresh and fails at high wear,
  a genuine violation, reported straight.
- **The scope of the claim, fixed here.** In closed-loop simulation both the operator
  and the fixed LQR recover from large disturbances. The operator's edge is therefore
  a larger *provable* region, a certificate that survives aging, and not a more stable
  controller. OPERATOR inherits that discipline about what a certificate does and does
  not buy.

## Why OPERATOR exists

The pilot answered whether a certificate can be held flat across an aging trajectory
at all, on 2 states, with a fixed envelope, under idealised feedback. It could not
answer whether the construction survives dimension, time-scale separation, or real
sampled-data hardware. OPERATOR is that question: 100 states, a 200 Hz mechanical and
10 Hz thermal split, a certificate that reshapes with the machine instead of staying
flat, and a feedback path with transport delay, ADC dead-bands, saturation, and
sensor drift. Its open problem, training reliability, was also named here first.

## Running the archived pilot

Self-contained. From this directory:

```bash
pip install -r requirements.txt
make all
```

The parent repository's pipeline (`run_all_experiments.py`) does not read anything in
this directory, and nothing here imports from the parent.
