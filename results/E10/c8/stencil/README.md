# E10 · A two-token rule for FAFT’s most density-sensitive head

**Block 2, head 11 acts mostly like a one-step delay in learned coordinates.** Replace its eight-way attention with a blend of its two newest values and it retains **99.58%** of its effect on the next nine-field forecast. The worst of 16 validation simulations retains **96.55%**. The formula works inside the network. A scalar density derivative or electric-drift calculation does not explain the same correction in physical space.

[Replacement plots](stencil.png) · [Radial dependence](radial.png) · [Methods and reproduction](METHOD.md) · [Previous head screen](../heads/README.md) · [Plan](PLAN.md)

## The rule

The [previous study](../heads/README.md) found that removing this head’s direct access to history hurt seven of nine fields more than removing any other head tested. We froze the same startup-reweighted **FAFT XL C8 B8**. At a spatial patch, let V be the head’s 32 learned values before output projection. Consecutive tokens are separated by 2 µs.

$$
\widehat O_t = V_t + b_t (V_{t-1} - V_t).
$$

Two choices of the multiplier are informative:

- **Fixed:** `b = 0.90104`, one number fit on eight training pilots. The head returns approximately 10% of the current value plus 90% of the preceding value. Its contribution *relative to using the current value alone* is a scaled backward difference with a minus sign.
- **Adaptive:** retain the learned query and just the two newest keys. With the original rotary positions applied, use `b = sigmoid(Q_t · (K_{t−1} − K_t) / √32)`. This is exactly softmax over two tokens. What we measured is how little the other six direct connections matter to this head.

The rest of the model still sees eight frames. Even V at a single time can contain information from earlier times through block 1. There is no claim of a two-frame simulator or an end-to-end speedup.

![Recovery of the head’s contribution to the joint forecast, worst cases, and change in Gkeyll error after four steps](stencil.png)

## How close is the substitution?

We replaced only the newest query on 64 histories, four per validation simulation. Set the head output to its current value alone to define **0% recovery**; matching intact FAFT gives **100%**. Recovery measures how much of the squared discrepancy from intact FAFT the substitute removes. It is not accuracy against Gkeyll. The last column measures that separately. Each number is the median of 16 within-run comparisons.

| Substitute | Head signal recovered | Density correction recovered | Nine-field correction recovered | Density MSE change vs Gkeyll |
|---|---:|---:|---:|---:|
| Current value only | 0% | 0% | 0% | +43.12% |
| 50/50 blend | 78.22% | 72.04% | 75.10% | +11.48% |
| Pilot mean attention over eight tokens | 87.26% | 83.79% | 85.21% | +6.02% |
| **One fixed coefficient** | **97.42%** | **97.63%** | **97.61%** | **+1.55%** |
| Seven fitted coefficients | 97.49% | 97.72% | 97.74% | +1.50% |
| One coefficient, differences from separately encoded frames | 93.30% | 95.56% | 95.01% | +2.72% |
| **Adaptive two-token rule** | **99.75%** | **99.70%** | **99.58%** | **+0.21%** |

**Allowing the coefficient to vary matters more than adding fixed lags.** The one- and seven-coefficient filters passed our [median thresholds](PLAN.md) but each met the same thresholds in only **11/16** individual runs. The five misses all came from the κ = 1.2, |δ| = 0.15 group. In the worst case (δ = +0.15, 1 MW), the single coefficient was farther from intact FAFT than removing the direct history signal altogether: **−13.46%** joint recovery. The adaptive rule met all four thresholds in **16/16**. Its joint MSE against Gkeyll changed by −0.04% in the median and at most +0.35% on these histories.

Keeping only the original lag-one term, without renormalizing attention, recovered 99.55% of the joint correction. An even stronger control shifted the weights by half the periodic binormal interval while retaining all actual values: 99.85%. That control still computes eight-way attention. It suggests that where the head is in the plasma matters more than the exact binormal position of the sampled weight.

## Why 90% when mean attention is 58%?

Mean attention counts every patch equally. The fitted coefficient gives more weight to patches where the learned value **actually changes**. On the training pilots:

| Calculation | Lag-one coefficient |
|---|---:|
| Average attention to the preceding token | 0.57835 |
| Weight by squared change after the head’s output projection | 0.87846 |
| Add the projection of all older terms | +0.02258 |
| **Optimal fixed coefficient** | **0.90104** |

This is an exact least-squares decomposition, not a physical energy balance. We checked it again on 64 [separate histories](GATES.md). There the average was 0.5474, the change-weighted mean 0.8432, and the post-hoc optimal coefficient 0.8699. We did **not** substitute the latter for the pilot estimate.

![Projected signal energy concentrates inside the last closed surface; the fitted coefficient falls sharply beyond it](radial.png)

**The closed region occupies one third of the radial grid but contributes 91.0% of the projected history signal’s squared norm.** On the separate validation histories the regional coefficients estimated for diagnosis were 0.911 inside the last closed surface and 0.643 in the scrape-off layer. The fitted coefficient falls from 0.922 just inside the surface to 0.818 and then 0.567 in the first two patches outside. None of these percentages measures particle or heat transport.

The spatial pattern transfers imperfectly. On those histories, using the pilot coefficient for each radial patch recovered **98.56%** of the joint forecast correction; reversing the same 18 coefficients recovered **59.26%**. A map computed with geometry and controls but no dynamic input recovered 78.92%. Computing the adaptive weight using only the latest state, while still applying it to the real two-value difference, recovered 98.97%. The original two-token rule recovered 99.64%. [All gate controls](gates.csv)

## Is it a physical time derivative or advection law?

We tried two distinct tests.

1. **Replace the head using only measured patch variables.** Linear maps from the latest nine-field increment recovered 42.06% of the joint forecast correction; seven successive increments recovered 53.49%. Adding transverse E×B advection at the two latest times raised this to **66.96%** versus 54.58% with a same-axis control. For electron density the corresponding comparison was **71.89% vs 50.66%**. These are multi-coefficient maps and can fail badly on individual geometries. [Replacements](replacements.csv) · [By field](fields.csv)
2. **Predict the final density correction with a scalar law.** We fit the difference between intact and history-disabled forecasts, not the total density change. The preceding density increment explained **2.09%** of this correction, current E×B advection **4.90%**, and seven increments plus two drift terms **4.29%**. None was reliable across runs. [Physical expressions](density.csv)

The head is simple **after** FAFT has encoded the plasma. That does not make the encoding, downstream computation or moment closure simple. The evidence favors a delayed learned feature over a standalone scalar update of electron density.

## What happens when predictions feed back?

We next replaced this head at **every query in every step**, not just the latest query. Each variant started at the same warm origin with eight true frames, then used its own predictions. The adaptive formula was a [follow-up](TWO.md) after viewing the newest-query results. We did not refit FAFT.

| +8 µs, step four | Joint correction recovered | Median joint MSE change vs Gkeyll | Range across runs | Median density MSE change |
|---|---:|---:|---:|---:|
| Current value only | 0% | +66.85% | −18.23% to +305.24% | +114.60% |
| One coefficient | 98.06% | +1.49% | −13.86% to +20.45% | +2.25% |
| Seven coefficients | 98.01% | +1.91% | −11.41% to +20.11% | +2.65% |
| **Adaptive two-token rule** | **99.63%** | **−0.39%** | **−6.52% to +13.61%** | **+0.90%** |

The adaptive replacement preserved the original calculation closely. The small negative median error change does not establish a better model. Even this rule raised one run’s joint error by 13.61%. Four warm steps do not test cold startup, sustained turbulence or the long-run shaping response. [Fixed filters](feedback.csv) · [Two-token check](two.csv)

**Scope:** one selected head, one checkpoint, two validation geometry groups. The interventions are causal inside this network. They do not establish that the real plasma obeys a two-time-level closure. [E10-C8-V · What the 32 values encode](../values/README.md) examines the signal *before* this delay is applied.

[Code and reproduction](METHOD.md) · [Coefficients and checks](summary.json) · [Training and validation radial profiles](radial.csv) · [TCV scan](https://doi.org/10.5281/zenodo.20146930) · [Hoffmann et al.](https://doi.org/10.1088/1741-4326/ae4eff). Scientific review only.
