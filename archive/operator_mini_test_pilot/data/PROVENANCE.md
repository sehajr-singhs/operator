# Data provenance

This project uses no downloaded dataset. The plant is a simulation whose form is
grounded in cited physics, and every constant is recorded here so the model is
reproducible and honest about what is measured and what is assumed.

## What is cited (the form of the model)

- DC-motor electrical and mechanical dynamics: the standard permanent-magnet DC
  machine model, `L di/dt = u - R i - Ke omega`, `J domega/dt = Kt i - B omega -
  tau_L`, from any electric-drives reference (e.g. Krishnan, Electric Motor Drives).
- Temperature-dependent resistance: the copper coefficient `alpha = 0.00393 /degC`
  (0.39 %/degC), the term every DC-motor reference carries.
- Lumped thermal node: the standard electrical-analogy thermal model, `Cth dtheta/dt
  = R i^2 - theta/Rth`.
- Thermal aging of the winding insulation: the Arrhenius law as a first-order
  oxidation reaction (Dakin 1948), which reduces to Montsinger's (1930) ten-degree
  rule, insulation life halves per ~10 degC. Encoded as `dw/dt = k_age *
  2^(((theta+theta_amb)-theta_ref)/10)`, non-negative so wear is monotone
  non-decreasing. See IEEE Std 117 and the review in Energies 2025, 18(3):576.
- Degradation mechanisms behind the parameter drift: brush/commutator/winding
  resistance rise, bearing lubrication degradation raising friction, contamination
  raising thermal resistance (reported at 20-50 % over years), and magnet aging /
  brush drop lowering the torque constant. All are recognized motor-aging modes.

## What is assumed (and labeled as such everywhere)

The coupling coefficients that set how fast each parameter drifts with wear,
`cR=0.35, cB=1.5, cRth=0.40, cK=0.10`, are ASSUMED within physically plausible
ranges. They are not measured. What is cited is the functional form of each drift
and the monotone-accelerating shape of the wear curve, which matches what run-to-
failure repositories (NASA PCoE / IMS bearing data, CWRU bearing data) show
qualitatively. No assumed quantity is presented as measured. The full constant set
is in `src/plant.py` PARAMS and is echoed into `results/plant_validation.json`.

## Datasets considered and why they are not used directly

The NASA PCoE / IMS bearing set and the CWRU bearing set are the standard run-to-
failure references, but they are fixed-operating-point vibration and acceleration
recordings, not a controllable motor plant that exposes a wear state to feed a
controller and integrate in a closed loop, so they cannot be dropped into a control-
and-certify simulation. They inform the shape of the wear curve, not its numbers.
