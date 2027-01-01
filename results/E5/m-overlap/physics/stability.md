# What the realizability penalty fixes

**Use fixed 2×2×2 patches for the next controlled comparison.** D is the better starting point for warm transport and profile coverage. Keep A as the cold accuracy control. Neither is reliable enough for autonomous shaping. E passes the warm grid check most often, but the failures it retains are more severe in one geometry.

[![Warm validity, radial alternation and cold temperature drift](stability.png)](stability.png)

A and D use fixed radial pairs. C and E overlap them. D and E add the same [moment penalty](../PLAN.md). Same initialization within A/D and C/E, same draws across all four. This is a retrospective analysis of the terminal 400k replays, one seed each. The radial and geometry splits are exploratory. All 128 trajectories finished. Numerical completion, local physical validity and transport accuracy answer different questions.

## The first forecast already fails

One warm prediction from four **observed** frames per validation run, before any predicted frame enters the input. The six outermost radii (x30–35) occupy one sixth of the volume. They barely contribute to standardized squared error but contain almost all the nonpositive parallel electron temperatures.

| Fit | Outer six: share of first MSE | Outer six: nonpositive T∥e / all such cells | Late T∥e failures per frame | Warm grid passes | Warm stable |
|---|---:|---:|---:|---:|---:|
| A · 222 | 0.374% | 605 / 628 | 119.0 | 0/16 | 0/16 |
| C · overlap | 0.371% | 873 / 898 | 172.8 | 0/16 | 0/16 |
| D · 222 + R | 0.378% | 279 / 290 | 25.4 | 5/16 | 5/16 |
| E · overlap + R | 0.383% | 153 / 157 | 53.9 | 10/16 | 8/16 |

First MSE share pools squared errors over nine fields, cells and 16 runs. It is not the full reset scan. Late means warm steps 51–100, averaged across runs. Nonpositive density is counted separately, not as temperature. Both penalized fits reduced warm T∥e and T⊥e violation counts over the full 100 steps in **16/16** paired cases. Neither achieved a cold grid pass.

For density $n>0$, positive parallel temperature requires $nM_{2\parallel}>M_1^2$. A small absolute error can cross this boundary at low density. MSE fits the fields separately; it does not enforce the inequality. The penalty acts directly on this joint condition. The change on the first step rules out feedback as the sole explanation. It does not show which individual moment caused each violation. Overlap averages two moment vectors, not temperatures. The cone of admissible moment vectors is convex: averaging two admissible predictions preserves admissibility. An invalid average therefore implicates at least one invalid component prediction, up to rounding.

## Fixed pairs leave an alternating pattern

Panel b shows the SOL before the outer six cells. For each odd radius x13, 15, …, 27, compare its warm T∥e count against the mean of the two neighboring even radii. This removes a linear radial trend. Odd cells are the second output position of fixed pairs. Pool all 100 warm frames. The ratio divides the summed odd counts by the summed neighbor means; the last column repeats the comparison separately within each run.

| Fit | Odd count | Neighbor equivalent | Ratio | Higher on odd cells |
|---|---:|---:|---:|---:|
| A | 16,045 | 9,435.5 | 1.70 | 16/16 |
| C | 43,694 | 41,769 | 1.05 | 7/16 |
| D | 2,647 | 1,384 | 1.91 | 13/16 |
| E | 11,520 | 11,018.5 | 1.05 | 8/16 |

D reduces the **absolute** count but not the relative alternation. Overlap weakens the alternation without necessarily lowering the count. The contrast is regional: extending the odd centers through x33 gives A 1.08, C 0.91, D 2.57 and E 0.70. This is consistent with sensitivity to patch position, not proof of a cause or a recurrence of the [earlier density stripe](https://github.com/spolu/tokamak/tree/shaping-stripe-3012/results/E5/shaping/stripe).

## Pass counts hide severe failures

The four κ = 1.8, δ = +0.60 simulations cover 0.1, 0.5, 1 and 5 MW. They account for **99.8% of C's and 91.9% of E's** warm nonpositive electron densities. On this geometry alone E has 0/4 warm grid passes. Averages below use cells per frame per run across the last 50 warm predictions.

| Fit | T∥e failures: other 12 runs | T∥e failures: these 4 | nₑ failures: these 4 |
|---|---:|---:|---:|
| A | 103.4 | 165.7 | 25.2 |
| C | 58.2 | 516.7 | 421.6 |
| D | 27.0 | 20.7 | 9.8 |
| E | 17.9 | 162.1 | 204.8 |

The D/E ranking reverses by geometry. E has fewer late T∥e failures on the other 12 runs *on average*, but nearly eight times D's on the four above. The four powers are not four independent geometries. Do not infer the effect of κ or δ alone.

## A valid profile can still be too hot

Panel d uses the same four powers, cold starts, separatrix cell 12. Model minus Gkeyll Tₑ, averaged over complete 50-frame bins and then powers. At **800–998 µs**, mean bias is **+33.8 / +33.7 / +120.0 / +135.5 eV** for A/C/D/E. All four runs support the temperature measurement in each bin. No extrapolation. At the final 100 frames of those runs D's cold bias is +127.6 eV versus +18.3 eV warm; E's is +153.5 versus +19.3 eV. The comparison changes both initialization and forecast length; it does not identify a causal pathway.

Across all 16 cases, D covers every interior radius in both final windows. Warm separatrix particle flux falls within 20% of Gkeyll in 13/16 versus 8/16 for A. Yet A → D raises cold Separatrix Error from .4770 to .6936. **Ion heat flux accounts for 95% of that increase**, not electron temperature. C → E raises it from .7477 to .9276 on 15 matched cases. See the [signed decomposition and uncertainty flags](README.md#which-quantity-changed-the-error). Positive moments do not constrain heat-flux covariance or the response to power.

## Decision

Test a weaker penalty on **222** first. An intermediate weight such as 0.1 is a test point, not an estimated optimum. Keep the 0 and 1 controls, sampler, batch, seed, budget and original physical gates fixed. Compare violation severity by geometry as well as pass counts. Require cold temperature, signed ion heat, particle flux and matched site errors alongside support. If admissibility improves but drift persists, test short autonomous thermal and transport errors separately rather than increasing the penalty. Replicate a promising setting before scaling. No new fits were run.

[Summary](stability.csv) · [Series](stability-series.csv) · [Reducer](../stability.py) · [Four-fit PDF](../TCV-ACDE.pdf) · [Per-run grid tests](violations.csv) · [Separatrix estimates](transport.csv)

Rebuild with the same verified evidence as the [terminal report](README.md) and Matplotlib 3.11.2: `python stability.py CONTROLS CE DF OUT`. In the series file `first` and `last` are inclusive warm leads, radial indices or cold frame IDs as indicated by the metric. One step is 2 µs. The cold trace starts at G₁; the reference starts at G₀.
