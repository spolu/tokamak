# Four moments · primary result: 0/6 reached 2 ms

**Subsequent correction:** the fluid's core target was one sixth of the
deck value. [Source-stream check](POWER.md). Not power-matched.

All [six frozen cases](BASELINE.md) stopped between **168 and 204 µs**. In each
case the first invalid stage produced negative ion parallel temperature on
an open field line. No density floor, clipping, state replacement or retry.
None reached the first planned comparison window. The cause of the last
negative step is numerical; this is **not** a rejection of four moments as
a physical closure.

| Run | Last good output (µs) | Start of failed step (µs) | Cell x,z | T⊥i (eV) | Internal rate | With shared work |
|---|---:|---:|---|---:|---:|---:|
| 00194 | 188 | 188.352 | 25,0 | 326 | −.172 | +.083 |
| 00222 | 166 | 167.952 | 23,4 | 367 | −.076 | +.269 |
| 00046 | 204 | 204.120 | 29,3 | 403 | −.076 | +.225 |
| 00050 | 184 | 185.480 | 28,4 | 371 | −.087 | +.222 |
| 00226 | 190 | 190.160 | 24,0 | 354 | −.169 | +.105 |
| 00254 | 172 | 172.368 | 23,4 | 336 | −.077 | +.243 |

Last two columns: **same state**, two instantaneous tendencies, not two
trajectories. The diagnostic recomputed the failed first SSPRK stage from
the last substep, including a comparison against the saved failed state.
All reported first cells have y=0 (scan order on nearly uniform rings).
The 6 jobs took 371–450 s each concurrently on a CPU worker. Maximum
relative number defect <1.2e−13, energy defect <4.9e−7 through accepted
outputs. These are **global** checks; they miss local overcooling.

![Binormal fluctuations and first-stage energy audit](diagnosis.png)

Left: full-grid RMS about the instantaneous ring means, first nonzero output
onward, normalized to 2 × 10¹⁹ m⁻³. Right: derivative at the first failing
cell, measured **before** its failed step. [Plot code](diagnosis.py) ·
[complete model and deviations from the reference](METHOD.md).

## Why a conservative scheme failed

In solver units write M = nu, H = n(u² + T∥)/2 + P, P = nT⊥. The parallel
thermal reservoir is I = H − P − M²/(2n). We evaluate (2/n) dI/d(cₛt),
not dT∥/dt. The discrete total-energy flux pays the electric work of the
actual numerical particle flux. The perpendicular equation transports P/B.
The parallel force uses cell-centred gradients. Their work does not cancel
locally, even though particle and total energy budgets close.

Let C = ρ₀ J curl b / B with ρ₀ = mᵢcₛ/e, L = J/b_z, r = √(mᵢ/mₛ),
σ = sign(q), q⊥ the central mixed third moment in species velocity units.
Combining the three continuum work terms gives the non-divergence source
of I (including J, before collisions and particle sources):

$$S_I = -n T_\parallel C\cdot\nabla\phi
-r L q_\perp\partial_z\ln B
-\sigma (P T_\parallel+u q_\perp) C\cdot\nabla\ln B.$$

Parallel acceleration cancels parallel flow work; the E×B contribution to
magnetic work cancels electric work on grad-B drift. For the chosen heat
closure this source approaches zero as T∥ → 0. At the six failing cells,
its magnitude in rate units is ≤5.92e−5, but the corresponding **discrete**
work differs by −0.255 to −0.345. That error alone flips the sign of the
internal rate in all six. This identifies the last-step mechanism, not the
cause of all prior changes in temperature or turbulence.

## A second problem precedes the stop

Over the last 40 outputs shared by a fixed early cut (frames 41–80, 82–160 µs),
whole-grid RMS density fluctuations about each instantaneous binormal ring
mean are 0.097–0.141 times n₀ in Gkeyll vs 5.3e−15–4.3e−13 in the fluid.
At cell 12 the corresponding Gkeyll mean instantaneous binormal particle
covariance is 1.74–3.41 × 10²¹ m⁻² s⁻¹. The float32 fluid plane cannot
resolve a nonzero covariance. These are exploratory startup statistics, not
100-frame transport scores. No imposed seed. The archived moment state
omits kinetic and subcell structure; this does not isolate a closure error.

## Next variant · shared numerical work

Define R = discrete work on I − S_I, using identical rate units. Add
R P/(P+I) to the P equation, leaving number, momentum and H unchanged.
The remaining residual in I scales as I/(P+I). This is an explicit
**numerical exchange**: it changes the magnetic-moment budget and is not
an extra physical collision. Log signed and absolute integrated exchange
per species divided by initial energy. No temperature trigger, positivity
floor or reset. This does not guarantee positive temperature.

Run the same six cold cases through 2 ms or first failure with this change
only. Compare the 8 ns and 4 ns pilot solutions through 250 µs where
available. Use the same profile/transport windows and budget flag. These
are post hoc cases, not untouched validation. Report this variant separately
regardless of outcome. Do not silently substitute it for the primary.

[Stops and budgets](primary/runs.csv) · [cell audit](primary/cells.csv) ·
[onset](primary/onset.csv) · [planned windows, including unsupported ones](primary/errors.csv) ·
[available reference profiles](primary/profiles.csv). All 816 validation
endpoint estimates (4 × 34 × 6) match the existing [E3 reference](../../../E3/fig11.csv).
[Scorer](../../../../e1/gyrofluid/benchmark.py) · [failure probe](../../../../e1/gyrofluid/probe.cpp).
Primary deployment `79eb339`, logical job `four04`. Reference: Hoffmann et al.,
[paper](https://doi.org/10.1088/1741-4326/ae4eff),
[dataset](https://doi.org/10.5281/zenodo.20146930).
