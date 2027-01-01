# Paired start checks

[Plan](PLAN.md) · [Input verification](../../../../e1/gyrofluid/node/panel.py) · [Field rule](../../../../e1/gyrofluid/twist/connection.hpp)

Before integration, the ten files matched the original B packets,
geometry and clocks, byte for byte. Only these files and the solver
enter the worker. The two maps use the same conserved states. The cold
starts have no added perturbation. At the measured-slope starts the
[existing radial contrast](../../../../e1/gyrofluid/limiter/panel.py)
preserves the cell means, nonzero y modes and charge while changing
some zonal slopes. These are not the rejected native polynomials.

For each of four starts, invoke the [executable](../../../../e1/gyrofluid/node/evolve.cpp)
in a separate empty directory with the corresponding packet, geometry,
schedule, C or N, 1,000 steps per interval and a **zero** time allowance.
This only evaluates the origin. All eight inspections passed density,
temperature, face and vertex checks. The x0 states agreed exactly with
the given conserved inputs. C and N saved identical electron means.

| Shape | Start | Largest C vs N potential difference (V) |
|---|---|---:|
| NT | cold | 6.63 × 10⁻¹³ |
| PT | cold | 3.98 × 10⁻¹³ |
| NT | measured slopes, frame 4 | 0.001783 |
| PT | measured slopes, frame 6 | 0.020338 |

Independently assemble the free perpendicular planes from nodal ion
minus electron density using [real-space Q1 elements](../../../../e1/gyrofluid/geometric/reference.py).
Apply the [requested interpolation](../../../../e1/gyrofluid/twist/reference.py)
at the closed lower end. Evaluate the polynomial at all Gauss points.
The largest difference from the portable C++ field was below
5.36 × 10⁻¹² V across the eight solves. C also agreed with the prior B
origin fields (relative tolerance 10⁻¹⁰, absolute tolerance 3 × 10⁻⁹ V).
No measured potential enters the calculation. The C vs N differences
on nonuniform states are intentional, not differences in the input plasma.
