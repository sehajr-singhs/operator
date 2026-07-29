# Operator Mini Test: certified neural control for machines that wear out

> **Scope note.** This is the small-scale pilot in the Operator line: a 2-state
> error subsystem on a wearing DC motor, used to establish that a certificate can
> be held flat across an aging trajectory at all. The full system, a 100-state
> multi-rate actuator with a sub-manifold certificate and hardware-realistic
> feedback, is **OPERATOR**. Read this one as the experiment that justified
> building that one.

A structured neural controller for a system whose dynamics drift as the hardware
ages, with a wearing DC motor as the testbed. The controller reads the physical
wear and winding temperature as explicit inputs and is certified, not just tested,
to keep a Lyapunov exponential-decrease condition over a region of the state as the
plant drifts, so its stability holds over the aging trajectory rather than only on
the fresh machine a fixed controller was tuned for.

Sehaj Singh, 2026. Simulation only.

## The one claim

A controller tuned for a fresh machine loses its safety margin as the machine wears,
above all because the voltage it needs just to hold the operating point creeps toward
the supply rail so there's less authority left to reject a disturbance, and a
Lyapunov-structured neural controller that takes wear and temperature as explicit
inputs can hold a certified safe region across the aging trajectory where the fixed
controller loses it. The question this repo answers with measured numbers is how much
region the operator keeps that the baseline gives up, and where the operator does not
win, because a controller that ties a strong baseline while carrying a certificate the
baseline lacks is still the result, and an honest boundary is worth more than a tuned
average.

## What is measured, what is assumed

The plant is a permanent-magnet DC motor with the standard electrical, mechanical, and
lumped-thermal model, cited to the drives literature, with the copper resistance
temperature coefficient every reference carries. The aging is a scalar wear index whose
form is grounded in cited physics, the Arrhenius / Montsinger ten-degree rule for
insulation thermal aging, with recognized mechanisms (bearing lubrication loss,
contamination, brush and magnet degradation) setting the drift directions. The coupling
coefficients that set how fast each parameter drifts are assumed within plausible ranges
and labeled as such everywhere, not presented as measured. No dataset is downloaded; the
run-to-failure repositories (NASA/IMS, CWRU) inform the shape of the wear curve, not its
numbers. Full provenance is in `data/PROVENANCE.md`.

## The certification

At each operating point the certificate is the exponential-decrease condition
`Vdot(x) <= -alpha V(x)` over an operating box, certified on an annulus that excludes
the equilibrium. The primary verifier is a fast sound interval-arithmetic
branch-and-bound (`src/ibp_cert.py`): interval arithmetic over-approximates the range of
`F = -(Vdot + alpha V)`, so a box whose interval lower bound clears the tolerance is
genuinely certified, and deep vectorized splitting tightens it. Because the whole point
is soundness, this is cross-checked against auto_LiRPA's CROWN with zero soundness
contradictions over 24 boxes (`experiments/cert_crosscheck.py`), the same discipline as
the predecessor project's analytic-vs-JacobianOP check. Every failure is labeled a
genuine violation (a counterexample exists) or verifier incompleteness (the bound stayed
loose), never conflated.

## Results, in the numbers that matter

- The plant behaves: driven by the same voltage, the fully worn machine reaches
  74.7 rad/s where the fresh one reaches 100, and runs at a 62 degC winding rise vs
  26 degC, and the voltage headroom to the rail falls from 8.9 V to 6.0 V with wear.
- The baseline degrades: the fixed PID's settling time doubles (0.34 s to 0.72 s) and
  its tracking error doubles across aging, and the fixed and gain-scheduled LQR lose
  13% of their certified safe region (rho 1.99 to 1.73 and 1.99 to 1.69).
- The operator holds the region: on four of five seeds it certifies the full rho=2.96
  envelope from the fresh machine to the fully worn one, about 70% larger than the
  baseline at full wear, flat across aging, cross-checked against CROWN with zero
  soundness contradictions over 24 boxes. The fifth seed certifies fresh but fails at
  high wear, a genuine violation, reported straight. In closed-loop simulation both the
  operator and the fixed LQR recover from large disturbances, so the operator's edge is
  a larger provable region, a certificate that survives aging, not a more stable
  controller. See `results/` and `static/figures/margin_vs_wear.png`.

## Layout

```
src/         plant.py, baselines.py, neural_operator.py, train.py,
             graphs.py, cert.py, ibp_cert.py (fast certifier), verify.py (CROWN)
experiments/ plant_validation, baseline_across_aging, operator_certify,
             operator_across_aging, boundary, cert_crosscheck, make_figures
paper/       main.tex, refs.bib -> main.pdf     index.html   colab/operator.ipynb
results/     per-seed JSON, every number traces here     data/PROVENANCE.md
```

## Reproduce

```
pip install -r requirements.txt
pip install --ignore-requires-python git+https://github.com/Verified-Intelligence/auto_LiRPA.git
export KMP_DUPLICATE_LIB_OK=TRUE

make quick     # smoke-test every path in minutes
make full      # every study, all seeds
make figures   # regenerate every figure from results/*.json
make paper     # compile the whitepaper PDF
```

The dev host is Windows 11, Anaconda Python 3.13.9, CPU only, no GPU. Pass
`PYTHON=C:/Users/sehaj/anaconda3/python.exe` to the Makefile if `python` is not the
interpreter you want. Every number in the paper, the site, or this README traces to a
per-seed JSON a script wrote.
