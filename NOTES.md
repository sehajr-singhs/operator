# NOTES, running log of decisions, discrepancies, pins, and dead ends

Kept so the artifact is reproducible and honest. Everything here is something the
code or the physics forced, not something the plan predicted. Dead ends logged as
carefully as successes.

## Plant and aging-data decision (2026-07-17, before any code)

The credibility of the project rests on the plant being a recognized model, so this
was settled first.

**Base dynamics.** A permanent-magnet DC motor, electrical plus mechanical plus a
lumped thermal node, the standard textbook model. Electrical
`L di/dt = u - R(w,theta) i - Ke(w) omega`, mechanical
`J domega/dt = Kt(w) i - B(w) omega - tau_L`, lumped thermal
`Cth dtheta/dt = R(w,theta) i^2 - theta / Rth(w)` with theta the winding rise above
ambient. Resistance is temperature dependent, `R = R0 (1 + alpha theta)(...)`, with
the copper coefficient `alpha = 0.00393 /degC` (0.39 %/degC), which is the
temperature term every DC-motor reference carries. Validated in tests against
hand-computed steady states.

**Aging model, and why it is parametric not dataset-fit.** I looked at the recognized
run-to-failure repositories, the NASA PCoE / IMS bearing set (Center for Intelligent
Maintenance Systems, University of Cincinnati) and the CWRU bearing set. They are the
right references for the SHAPE of degradation, but they are fixed-operating-point
vibration and acceleration recordings, not a controllable motor plant that exposes a
wear state you can feed to a controller and integrate in a closed loop, so they do
not drop into a control-and-certify simulation. So the wear model here is parametric,
and I ground its FORM in cited physics rather than drawing a curve:

  - Thermal aging of the winding insulation follows the Arrhenius law, a first-order
    oxidation reaction (Dakin 1948), which reduces to Montsinger's 1930 ten-degree
    rule, insulation life halves for every ~10 degC of temperature rise. The wear
    rate is `dw/dt = k_age * 2^((theta+theta_amb - theta_ref)/10)`, non-negative, so
    w is monotone non-decreasing by construction, and it accelerates with temperature
    exactly as the ten-degree rule says. Normalized so a machine held near its rated
    winding temperature reaches w = 1 ("insulation end of life") after a nominal
    service horizon. See IEEE Std 117 and the 2025 review in Energies 18(3):576.
  - As w grows the plant drifts: R rises (brush, commutator, and winding
    degradation), B rises (bearing lubrication degradation, a recognized mechanism),
    Rth rises (contamination reduces cooling, reported at 20-50 % over years), and
    Kt = Ke fall slightly (magnet aging and brush drop). Each coupling is a linear
    `(1 +/- c * w)` term.

The coupling coefficients `c_R, c_B, c_Rth, c_K` are ASSUMED, inside physically
plausible ranges, and the paper says so plainly. What is cited is the FORM (Arrhenius
aging, copper temperature coefficient, bearing and contamination mechanisms) and the
monotone-accelerating SHAPE, which is what the NASA IMS run-to-failure data shows
qualitatively. No assumed quantity is presented as measured. Provenance and the
constants live in `data/PROVENANCE.md`.

## Control and certification design

The fast closed loop that carries the stability certificate is 2-D, the electrical
and mechanical error states `x = [omega - omega*, i - i*]` around the speed setpoint.
Temperature theta and wear w drift on slower timescales and enter as parameters that
the controller also reads, so the controller input is the richer physical vector the
problem actually exposes (speed error, current, wear, winding temp, load torque,
commanded speed, run-time, supply voltage) while the dynamics that need a Lyapunov
proof stay low-dimensional, which is the scope discipline this project committed to.

**The margin metric, apples to apples.** For every controller and every wear level
the closed loop is handed to the SAME CROWN + branch-and-bound verifier, and the
certified stability margin is the largest exponential decrease rate `alpha` (units
1/s) for which `Vdot(x) <= -alpha V(x)` certifies over the operating box, found by
bisection. For the fixed baselines the closed loop is linear-with-saturation so CROWN
bounds it tightly, and as w grows the fixed gains no longer match the drifted plant so
the certified alpha shrinks and eventually the decrease condition fails somewhere in
the box. For the operator the controller re-tunes with (w, theta) so alpha is held.
The classical dominant closed-loop pole is reported alongside as a cheap cross-check.

## Certification speed: auto_LiRPA too slow, fast interval BaB is the primary path

The ported auto_LiRPA CROWN certifier is correct but far too slow on this problem on
CPU. compute_bounds is ~50 ms per call, the neural-controller-in-loop product graph is
loose so branch-and-bound needs 100+ subdomains per box, and the normalized electrical
dynamics have a large Bn entry (the fast current loop, 1/L = 200) that makes the product
relaxation looser still, so a single operator region scan took minutes and a five-seed
aging sweep was hours. Fix: a hand-rolled vectorized interval-arithmetic branch-and-bound
in numpy (src/ibp_cert.py). Interval arithmetic is a sound over-approximation, so it never
over-certifies, and deep vectorized splitting (cheap) tightens it. The whole five-seed
sweep now runs in about a second. Soundness is validated two ways: a 300-box check that
the interval [Flo, Fhi] brackets the dense true min/max (0 violations), and a cross-check
against auto_LiRPA CROWN on 24 boxes where neither sound lower bound exceeds the dense
minimum (0 contradictions, results/cert_crosscheck.json). Same discipline as the prior
project's analytic-vs-JacobianOP check: the fast path is validated, not merely trusted.

## The aging story is saturation headroom, not linear spectral margin

First framing assumed aging erodes the linear closed loop's stability margin. It does
not: more friction and resistance add damping, so the spectral abscissa actually improves
with wear. The honest, physics-supported mechanism is that the operating-point voltage
rises with wear (measured 15.1 -> 18.0 V), so the headroom to the 24 V rail shrinks
(8.9 -> 6.0 V) and there is less authority to reject a disturbance before saturating. So
the metric is the certified safe region under input saturation, which the fixed and
gain-scheduled linear controllers lose (rho 1.99 -> 1.73 / 1.69) as headroom shrinks.

## Matched-metric certification tried and rejected

Considered replacing the operator's learned Lyapunov metric M with the matched quadratic
from the closed-loop linearization (operator_P_matched, kept for the record). It fails:
the neural correction is trained against the learned M, so under a metric it was not
trained on the decrease condition is violated and almost nothing certifies. The learned
metric, trained jointly with the controller, is the right one.

## Operator training reliability is the open problem

Across five seeds the operator's certified region is not uniform: some seeds hold a
region well above the baseline across aging, others train to a controller that ties or
underperforms the strong LQR baseline. This is reported straight in the results and the
paper rather than hidden by picking a seed, because the certificate is the contribution
and an honest boundary is worth more than a tuned average. Reliable certified training,
differentiating through the region bound during training, is the clear next step.
