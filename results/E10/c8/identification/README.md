# E10-C8-I · Pressure changes predict motion, but the electron explanation is not unique

**Pressure adds information beyond a fixed spatial map. Which pressure works best depends on the question.** Inside the last closed flux surface, half the electron pressure drift beats the signed ion rule in 13/16 simulations when predicting the next rotation of Gkeyll density. When predicting **how that rotation changes at the same location**, the ion rule wins in **16/16**. Its median advantage is small, 2.7%, but grows to 10.6% where the rules disagree and electric drift barely changes.

[Plan](PLAN.md) · [Methods](METHOD.md) · [Post-hoc forecast check](SPLIT.md) · [Main comparisons](paired.csv) · [Figure](identification.png)

![Comparing two pressure corrections after removing each location's persistent phase offset](identification.png)

## The test that removes the map

The [earlier observation](../diamagnetic/README.md) had two explanations: a pressure correction or a lookup table indexed by radius and position along the magnetic field. A fixed table could predict the usual motion without reading pressure at all.

Take two observations of the **same site, mode and simulation**. For each, measure how far the density pattern rotates in the next 2 µs. Now subtract the two rotations. Any fixed correction cancels, even if it is different for every wavelength. If the electric drift E hardly changes while the pressure gradient changes substantially, does the pattern move differently in the predicted direction?

**Yes, on average.** In the 3,797 comparisons meeting both conditions on closed surfaces, the half-electron rule cuts the remaining phase-difference loss by **11.9%** vs E, with 14/16 wins. Reversing the correction increases loss by 36.7%. The matched comparisons represent only 2.5% of the typical run’s amplitude weight. Across **all** 131,328 closed comparisons, the improvement is smaller: **3.9%**, 15/16 wins. Both [predeclared checks](PLAN.md) pass. This does not mean that pressure explains 11.9% of all turbulent motion.

| Closed density comparison | ½ electron vs E | Signed ion vs E | Lower loss: electron / ion |
|---|---:|---:|---:|
| Single-origin rotation | +69.5% | +66.3% | 13 / 3 |
| All changes | +3.9% | +6.2% | 0 / 16 |
| Similar E alone | +3.3% | +4.1% | 8 / 8 |
| Similar E, large electron correction change | +11.9% | +12.1% | 4 / 12 |
| Similar E, corrections disagree | −2.1% | +3.6% | 4 / 12 |
| Largest 20% disagreement, no E restriction | +5.2% | +11.4% | 1 / 15 |

Positive = lower error. Each row has its own support and denominator. These are medians of paired loss reductions, not differences of medians. A single-origin score and a difference score are **different tasks**. The latter is not a fraction of the former. [Support](support.csv) · [Individual cases](cases.csv)

## Which species?

The rules are $E+0.5 S_e$ and $E-0.6855 S_i$, where S is the signed drift from the gradient of each species’ mean perpendicular pressure. Both coefficients come from the original eight training pilots. Electron and ion drifts tend to point in opposite directions, so the **negative** ion coefficient usually points the correction in the electron direction. This is not a measurement of particles propagating with the ion drift.

- **The electron-specific prediction failed.** Against the half-electron rule, the ion rule lowers change loss by a median **10.6%** in the matched disagreement set (12/16 wins, 2,097 comparisons) and **8.1%** on the largest disagreements without E matching (15/16). This second comparison avoids conditioning on similar E. The first carries only 1.0% of typical density weight.
- **The result reverses outside.** In the open region the electron rule beats the signed ion rule in 13/16 on all changes and 16/16 on matched disagreements. On those matched disagreements **both** are worse than using E alone in the median. Low ion pressures and sheath physics further limit interpretation there.
- **Two other signals show the closed-region reversal.** For the frozen FAFT feature pair, the electron rule wins 15/16 on levels and 1/16 on changes. For potential it wins 10/16 and 1/16. These are readings of Gkeyll trajectories, not edits to FAFT or evidence that it calculates ion drift.

The best predictor of a difference can be a poor predictor of the baseline. For example, a pressure profile with a persistent offset could track changes well while missing the mean. This experiment removes constant offsets, **not** time-varying confounders. The species share gradients, fields and numerical evolution. A signed ion proxy winning does not identify a causal species.

## Where does the extra information come from?

Using the [density-gradient term N and remainder H](../theory/README.md) separately, half N improves all-pair closed-density differences by **4.1%**, half H by **0.3%**. The pilot-only fit $0.572N+0.329H$ improves them by 4.1%, just 0.31% better than half the combined pressure drift. On the primary matched set it ties the simpler rule at 8 wins each. These comparisons do not support adding two tuned coefficients.

| Power | All changes: ½ electron / signed ion | Matched large pressure change: ½ electron / signed ion |
|---|---:|---:|
| 0.1 MW | +3.1% / +4.8% | +7.7% / +10.0% |
| 0.5 MW | +4.2% / +6.0% | +13.3% / +13.8% |
| 1 MW | +4.6% / +8.0% | +11.1% / +14.3% |
| 5 MW | +3.5% / +6.8% | +10.8% / +10.9% |

Each cell compares with E only, four runs per power. Gains for ½ electron persist in nonoverlapping early and late halves (+4.0% and +3.5%). They range from 0.7% at mode 1 to 6.0% at mode 4 on all pairs. `00254` is the all-pair exception, +4.4% error. It and `00044` lose on the primary matched test, by 8.9% and 33.2%. [Powers](powers.csv) · [Modes](modes.csv)

## Can we turn the reversal into a better forecast?

[After seeing the reversal](SPLIT.md), use the average of all **earlier sampled** electron drifts as a background. Correct it using the current ion drift’s departure from its own earlier average. Test this on the 18 later single-origin rotations per run:

$$d_t=E_t+0.5\,\overline{S_e}_{<t}-0.6855\,(S_{i,t}-\overline{S_i}_{<t}).$$

The ion correction beats that background alone in **16/16** inside (median 5.0%). But against the original instantaneous electron rule it gains only **0.88%** inside (9/16), **0.04%** overall (9/16), and **loses 2.36%** outside (2/16). It needs a longer history. **Keep the simple rule as the baseline.** [History check](history.csv) · [Per case](history-cases.csv)

**Next:** [R](../replication/PLAN.md) tests the fixed half rule on all 220 available training runs, separating the original pilots. We also [froze the reversal and history checks](SPLIT.md) before new R scores. The validation evidence here covers two geometry groups, not 16 independent geometries. No new solver runs, training or sealed cases. [Verification](verification.json) · [Decision](summary.json) · [TCV scan](https://doi.org/10.1088/1741-4326/ae4eff).
