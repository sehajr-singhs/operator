# L4DC 2027 submission: RESULT

**Title.** Certificates That Age With the Machine: Context-Scheduled Convex Lyapunov Functions and Sound Interval Branch-and-Bound for Neural Control Under Degradation

**Template.** Official L4DC 2027 class `l4dc2027.cls` (v1.0, 2026/10/05, wraps `jmlr` with `pmlr`), downloaded from the template link on l4dc2027.control.ee.ethz.ch. Built with the `anon` option and an anonymous author block.

**Pages.** 12 total: main text pages 1 to 10 (limit is 10 PMLR pages), references pages 11 to 12 (unlimited). pdflatex + bibtex, no overfull boxes, all fonts embedded (checked with pdffonts). No appendix.

## Abstract
See `main.tex` (lines 24 to 43). In short: degradation coordinates must parameterize, not enter, the certificate (Proposition 1); a single-quadratic learned controller on a 2-state aging PMDC error model certifies the full searched region at every wear level on 4 of 5 seeds while LQR loses 15%; the switched (max-of-quadratics) variant is certified on 1 of 5 seeds; on a 100-state actuator the learned controller beats nominal LQR on RMSE only in the degraded scenario; two bugs in our own certifier are reported and fixed.

## What is certified
1. Single quadratic, 2-state motor, frozen context: Vdot <= -4V - 1e-2 with saturation on 0.2 <= |x_n|_inf <= 2.956 at w in {0, .15, .3, .45, .6, .75, .9}, seeds 0, 1, 3, 4. Seed 2: nothing (verifier incompleteness, no counterexample on a dense grid).
2. Switched controller: CLF feasibility within the rail on 0.15 <= |x_n|_inf <= 2.463 for seed 0 at w in {0, .3, .6, .9, .95, 1.0}; seed 3 at w = 0.3 only. Nothing else.
3. 100-state plant: nothing over a region. Per-step enforcement only.

## Claims and sources (all paths relative to the repo root)
| Claim | File |
| --- | --- |
| Pilot radii, strict and relaxed, all seeds, LQR fixed/GS; LQR loss 15.3% (13.2% relaxed fixed); op/LQR at w=0.9 >= 1.75 | `submission/l4dc/results/recertify_sound.json`, `results/derived_numbers.json` |
| Archived pilot radii reproduce with the original driver; mean 1.09 s per bisection | `submission/l4dc/results/pilot_cert_timing.json`, `recertify_sound.json` |
| Rate boundary alpha 8 ok / 16 counterexample; wear ok to 1.3, counterexample at 1.5 | `recertify_sound.json` (boundary_seed0), archived `archive/operator_mini_test_pilot/results/boundary.json` |
| Seed 2 failure is incompleteness (max G = -0.049 on dense grid) | `submission/l4dc/results/seed2_verdicts.json` |
| CROWN cross-check 24 boxes 0 contradictions; bound ladder | `archive/.../results/cert_crosscheck.json`, `operator_certify.json` |
| Both controllers recover from 15 and 30 rad/s | `archive/.../results/closed_loop.json` |
| Headroom 8.887 to 5.988 V, u* 15.1 to 18.0 V | `archive/.../results/plant_validation.json` |
| v2 corrected radii (and archived unsound ones) | `submission/l4dc/results/recertify_sound.json` (key v2) |
| v2 genuine counterexamples (dense grid) | `submission/l4dc/results/v2_dense_check.json` |
| Enclosure audit (0 violations except v2 feasibility: 2182/4500 boxes) | `submission/l4dc/results/enclosure_audit.json` |
| One hyperplane cell across wear for 4/5 seeds; active-quadratic fractions | `submission/l4dc/results/v2_switching_usage.json` |
| Nominal-net radius 0 | `arch/smoke_metrics.json` |
| Regime boundary w=0.927, 61x, s=0.847 | `arch/task3b_metrics.json` |
| IMS knee, R2 = -9.87, friction share 2.4% | `arch/task3_metrics.json` |
| PI vs switched controller recovery, startup, residual | `arch/pid_benchmark.json` |
| 100-state means | `results_summary.csv` |
| Paired per-seed wins, ranges, t | `submission/l4dc/results/paired_stats_100state.json` |
| Cert %, full-state %, projection %, worst jumps, implied limsup V | `results_episodes.csv`, `submission/l4dc/results/derived_numbers.json` |
| Projection ablation | `submission/l4dc/results/ablation_100state.json` |

## Soundness audit (requested)
- No certifier encloses a derivative of tanh: every certificate is quadratic in the state, so grad V = 2Px is linear. The endpoint rule for tanh' is unsound (1655/5000 random boxes), but it is not used anywhere.
- Primitives i_linear, i_tanh (tanh itself is monotone), i_mul, clip: 0 violations. Pilot composite bound F_interval: 0/6300 boxes over 7 controllers x 3 wear levels. v2 nominal decrease bound: 0 violations.
- **Unsound:** `arch/certify.py::_feasible_interval` bounded m(g) = min(g u_lo, g u_hi) above by its smallest corner value. m is concave with peak 0 at g = 0 (same failure pattern as the tanh' bug). 2182/4500 random boxes violated. Fixed in `submission/l4dc/scripts/sound_bab.py` (upper bound = 0 if 0 in [g_l, g_h], else m at the endpoint nearest 0); corrected bound 0 violations. Consequence: the archived v2 claim "rho = 2.463 flat across aging on 4-5 seeds" is false; only seed 0 survives. This is stated in the paper.
- Separate driver bug (both certifiers): narrow unresolved boxes were discarded while wider ones remained. Fixed; changed GS-LQR at w=0.9 from 1.731 to 1.688.

## Changes to archived claims the author should know about
- Archived arch/ results (`smoke_metrics.json`, `task1_metrics.json`, `task3b_metrics.json`, `pid_benchmark.json` per-seed rho) all used the unsound feasibility bound. The REPORT.md and memory note statements "all 5 seeds CLF-feasible" and "certificate survives past the knee" hold only for seed 0. Those files were NOT modified.
- The archived pilot paper says seed 2 fails with a "genuine violation". The corrected certifier plus a dense grid say it is verifier incompleteness.
- The MLForSys draft says the operator "matches tuned LQR on tracking in every regime". Paired per-seed data show it is worse than LQR on every seed in A and C. That draft's "worst observed positive jump" column used the mean of per-seed maxima; the true worst is ~2x larger in B. Not modified (other paper).
- `arch/` imports `../src`, which now lives in `archive/operator_mini_test_pilot/src`; the new scripts add that path explicitly.

## Open gaps
- No region certificate for the 100-state plant; no gain-scheduled LQR baseline there; one trained checkpoint only (15 evaluation seeds, not training seeds).
- Certificates are pointwise in wear, frozen thermal context; thresholds are absolute (scale dependent).
- Whether finer branching certifies pilot seed 2 or v2 seeds 1/3/4 at the levels where the dense grid finds no violation is untested.
- The multiple-Lyapunov regime ordering is a linear analysis, not verified by BaB.

## Author must check before submitting
1. **Generative AI disclosure.** The L4DC 2027 template includes a "Generative AI Use" section asking authors to describe any use of generative AI tools. It was omitted here; the author must write it truthfully.
2. **Blind policy.** The official author-information page says "L4DC reviewing is single-blind", while the brief asked for anonymization. The PDF is anonymized; if single-blind is correct, add the real author block (`\Name{...}`) or keep anonymous, per the CFP.
3. Read the honesty changes above; the switched-controller headline is now negative.
4. Supplementary material (code) may be uploaded on OpenReview; the paper avoids repo links.
5. Confirm the Krishnan, Dakin, Montsinger, Qiu et al. and IMS citations against the originals.

## Files
`main.tex`, `main.pdf`, `refs.bib`, `l4dc2027.cls`, `figures/fig_radius.{pdf,png}`, `figures/fig_paired.{pdf,png}`, `scripts/*.py`, `results/*.json`.
