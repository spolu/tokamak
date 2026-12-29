# E10 · The same ion heat flux can look uphill or downhill

**Of 149 Gkeyll training cases with inward conductive ion heat at the first
open cell, 113 had hotter ions one cell farther out.** On a 23.3 mm
baseline, every one looked uphill. On the adjacent 3.3 mm baseline, 113
looked downhill. This changes the interpretation of a negative *effective*
diffusivity, not the measured flux.

[Gyrofluid dynamics](README.md) · [Frozen test](HEAT-PLAN.md) ·
[Validation cases](heat-validation.csv) · [All gradients](gradients.csv) ·
[Heat scores](heat.csv) · [Dense map](dense.png)

![Gkeyll gradients at two scales, the validation check and matched model errors](heat.png)

## What changes with scale?

[Hoffmann et al., Eqs. 10–13](https://arxiv.org/abs/2605.01117) use an
edge-to-separatrix difference to define transport coefficients. We follow
the same physical distinction between signed **conductive** ion heat and
total energy flow. We use our standard cell-mean reconstruction, not their
full panel or an exact recreation of their native diagnostics.

Hold the heat measurement fixed: outboard midplane z=8, x=12, the first
open sample, 1.67 mm outside the separatrix. Positive is outward. Change
only the temperature difference, inside minus outside. Match Gkeyll and
the network by frame; for Gkeyll this caps nine longer runs at 2 ms.

| Ion temperature drop | Distance | Downhill | Inward and downhill | Rank correlation with heat |
|---|---:|---:|---:|---:|
| Edge → first open (5→12) | 23.3 mm | 71/220 | 0/149 | −.345 |
| Centered across boundary (11→13) | 6.7 mm | 160/220 | 89/149 | +.916 |
| First → second open (12→13) | 3.3 mm | **182/220** | **113/149** | **+.904** |

The centered difference shares no temperature sample with the heat
measurement. The one-sided difference stays on open lines but is centered
half a cell farther out. In the **uncapped** archive, moving the one-cell
gradient to the preceding, disjoint 200 µs window still gives rank
correlation +.722 with final heat (+.903 simultaneous). That reduces the
shared-sampling concern, not the possibility of a common driver. **36 of
149 inward cases still go uphill on the one-cell measure.** Neither a
pointwise Fourier law nor the absence of a pinch follows.

## A two-cell estimate of the signed residual

A shared radial displacement suggests a temperature response proportional
to the ratio of temperature and density gradients. Unlike the
[earlier anisotropy test](../xl/README.md), predict the **sum** of the
opposing contributions. With electron density n, scalar ion temperature T
in eV, elementary charge e, and turbulent electron E×B particle flux Γ,
all at 12, define Δ from 12 to 13. The rounded training rule in SI is

$$
\widehat Q_i=e\Gamma\left(n\frac{\Delta T}{\Delta n}-\frac{T}{40}\right).
$$

For outward Γ and falling density it predicts inward heat when
$(n/T)\Delta T/\Delta n < 0.025$. At n=9×10¹⁸ m⁻³, Δn=1.5×10¹⁸ m⁻³
and T=160 eV, only a **0.67 eV** outward drop separates the two signs.
Small profile errors can matter even when the absolute temperatures
look similar.

We explored multiple regressions on the atlas, then [fixed the rule](https://github.com/spolu/tokamak/commit/118614db04a864169dfa85b5b5d5db30659409ae)
before testing these heat comparisons on 16 Gkeyll validation runs. Those
runs have been studied for other questions. They span only two pairs of
opposite triangularity. The atlas and dense scan are exploratory, **not**
additional validation.

| Gkeyll validation · final 200 µs | Correct signs | MAE (kW/m²) |
|---|---:|---:|
| Zero heat | — | 1.367 |
| Training median by power | 12/16 | .792 |
| Same formula, edge → first open | 4/16 | 2.606 |
| One cell, no T/40 term | 11/16 | 1.030 |
| Centered, with T/40 | 15/16 | .621 |
| **One cell, with T/40** | **16/16** | **.570** |
| Post hoc: replace Γ by constant-D particle diffusion | 16/16 | .638 |
| Post hoc: linear shape fit at each power | 16/16 | .544 |
| Post hoc: nearest training shapes at same power | 15/16 | **.433** |

**Do not read 16/16 as decisive.** Only seven validation cases had both
measurement and estimate more than two block SEs from zero. One measured
+0.019 ± 0.16 kW/m². Four of 16 had a short-sampling flag and 14 a drift
flag on heat or either temperature. We retained them all. The simpler
shape controls also do well. Across 220 training cases, leaving out each
(κ, |δ|) group with all powers and refitting the two coefficients gave
.609 MAE vs .686 for nearest shapes. This checks coefficient transfer
after feature exploration, not independent model selection.

**Time is a harder test.** Using both windows' inputs to estimate the
*change* in heat between them got the direction of change right in 14/16
validation runs, .405 MAE. But using the earlier window alone to forecast
later heat gave .711 MAE, **worse than persistence at .581**. The rule is
a same-window diagnostic, not yet a predictive transport closure.

## What the offset contains

The [independent reconstruction](../../../e1/gyrofluid/channels.py)
splits the observed covariance exactly. Let v be radial E×B velocity,
g the radial grad-B factor for positive ions, primes deviations from the
binormal/time mean. Then

$$
\frac{Q_i}{1.5e} = \bar n_i\langle T'v'\rangle
+ \bar v\langle T'n_i'\rangle
+ \langle T'n_i'v'\rangle
+ \langle T'(n_i g T_{i\perp})'\rangle.
$$

Project each contribution onto the same two quantities
$X=e\Gamma n\Delta T/\Delta n$ and $Y=e\Gamma T$ without an intercept.
The coefficients add because the projection is linear. Uncapped Gkeyll
training window B, 220 runs:

| Contribution | Mean kW/m² | Coefficient of X | Coefficient of Y |
|---|---:|---:|---:|
| Mean density × temperature–velocity covariance | −1.515 | 1.028 | −.0476 |
| Mean drift × temperature–density covariance | +.023 | −.017 | +.0007 |
| **Triple correlation** | **+.553** | −.011 | **+.0223** |
| Grad-B | +.052 | −.050 | +.0014 |
| **Total** | **−.888** | **.949** | **−.0232** |

The triple term points **outward in 218/220** and all 16 validation runs.
It cancels nearly half the fitted inward offset of the leading term.
In the preceding window the corresponding coefficients are −.0500 and
+.0218. A closure dropping the triple correlation would miss an
outward contribution comparable to the net heat. This is a decomposition,
not a causal identification of the remaining offset.

Another exact split gives +4.519 parallel and −5.407 perpendicular kW/m²
on average. The small residual is the difference of two much larger
contributions. The **1/40 is not universal**: separate descriptive fits
give coefficients on Y of −.0233 on matched Gkeyll, −.0437 on the 16
validation cases, −.0118 on matched Deep XL and −.0165 on dense Deep XL.

## What the neural map gets wrong

In the same 220 windows, Deep XL MSE turns a slight median outward ion
temperature rise of 0.09 eV into 1.57 eV. It predicts a rise in **209 vs
115** cases, and inward heat in **210 vs 149**. In 189/220 pairs the
model error in the one-cell drop and the error in heat have the same
sign (rank correlation .779). The corresponding correlations range from
.690 to .869 **within power**. Differences of the rounded rule track
heat errors with .949 kW/m² MAE vs 1.800 for predicting zero error. This
uses both solutions; it is not a deployable correction.

![Local temperature drop, ion heat and density drop across all 1,020 neural cases](dense.png)

At 2 ms all 1,020 neural cases support cells 12 and 13. **963** have
hotter ions farther out; **977** have inward conductive heat; **940**
have both. The rounded rule gives .770 kW/m² MAE, worse here than .728
without the offset. Always predicting inward beats its sign accuracy
(977 vs 958). The network does not reproduce the full response.

A separate warning sign: **all 36 inward particle fluxes** coincide with
a reversed electron density gradient. Only one other case has such a
reversal. Median density at 12 is 0.67×10¹⁸ m⁻³ in those 37 cases versus
8.85×10¹⁸ otherwise. No such gradient reversal in 220 matched or 16
validation Gkeyll windows. Treat this as a model failure diagnostic,
not a new physical regime. [Dense experiment](https://github.com/spolu/tokamak/tree/shaping-colors-2912/results/E5/shaping):
no dense trajectory passes the full physical screen.

**Next falsification.** Perturb the short ion-temperature slope while
holding the broad drop, particle flow and density slope fixed at the
origin. Measure signed total, directional and triple terms against
unchanged kinetic restarts. A regression on observed profiles cannot
replace that intervention.

## Evidence and reproduction

[Uncertainty and periodic-derivative check](audit.csv) · [Covariances](channels.csv) ·
[Descriptive fits](heat-fits.csv) · [Controls](controls.csv) ·
[Matched errors](heat-errors.csv) · [Changes](changes.csv) ·
[Density reversals](reversals.csv)

* A and B are consecutive 100-frame windows. G and M are matched Gkeyll
  and model windows. Dense A and B end at 1.8 and 2 ms. Warm is a separate
  100-step prediction from true history. All weights, flags and invalid
  windows follow the original diagnostics. The centered neural stencil
  lacks 7/220 matched and 45/1,020 dense cases. CSVs give paired counts
  and zero errors on that support. Flat density makes the ratio undefined;
  near-flat estimates can be extreme and are not clipped.
* Rebuilt all 472 Gkeyll case-windows at 12–13 independently using E0
  cutouts and the actual metric. The alternate periodic y derivative
  with uniform y weights retained 16/16 signs and gave .571 validation
  MAE. Delete one of five contiguous 40 µs blocks and recompute **both**
  the estimate and measurement, including their means. Two-SE counts are
  descriptive, not coverage guarantees. In changes and errors CSVs
  negative means a decrease, not an absolute direction of heat.
* The constant-D check uses Γ = (2 m²/s) Δn / (1/300 m). It uses the
  profiles, not turbulence. Nearest controls use Euclidean distance in
  units of one original grid step in each shape coordinate, averaging ties.
* Use the environment in [METHOD](METHOD.md), with Matplotlib 3.11.2
  for figures. Keep the reconstruction private. No inference, new
  simulation, or native test outcomes. Data and credit: Antoine C. D.
  Hoffmann and the [Gkeyll TCV team](https://doi.org/10.5281/zenodo.20146930).

```sh
python -m gyrofluid.heat "$PRIVATE" "$OUT/tables"
python -m gyrofluid.channels "$PRIVATE" "$OUT/check"
python -m gyrofluid.contrasts "$PRIVATE" "$OUT/check/private-channels.csv" "$OUT/tables"
python results/E10/gyrofluid/plot.py "$PRIVATE" "$OUT/check/private-channels.csv" "$OUT/plots"
python -m pytest -q e1/tests/test_gyrofluid*.py
```
