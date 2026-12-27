# E10-C8-D · Half the electron diamagnetic drift improves phase prediction

**A single pressure-gradient term beat all three speed-only controls in 16/16 validation simulations**, both for the rotation of FAFT’s learned pair and for electron density forecasts with that rotation substituted inside the network. The simplest rule we tested was

$$
\widehat v_{\rm phase}^y = \overline{v_E^y} + 0.5\,v_{*e}^y .
$$

Here y is the periodic binormal direction, the bar denotes a mean over y, and the second term uses the gradient of the mean electron perpendicular pressure and the **negative** electron charge. This predicts a pattern’s phase speed, not the radial motion of particles. A fixed spatial correction was competitive without any pressure input. The evidence supports a compact predictive rule, not a unique physical explanation.

[Phase and intervention plots](drift.png) · [Sampling and fixed-offset controls](sampling.png) · [Methods and code](METHOD.md) · [Original plan](PLAN.md) · [Previous phase study](../phase/README.md)

## Where did ½ come from?

We froze the same FAFT XL checkpoint and the same two principal directions in head B2.H11. The [primary test](PLAN.md) allowed signed electron and ion corrections to measured E×B drift. We fit coefficients on eight training simulations, using the rotation of binormal Fourier modes 1–5. The electron-only coefficient was **0.49830**. We [fixed the rounded ½ rule](HALF.md) after that result, before scoring any pressure rules on validation.

| Pilot fit | E×B multiplier | Electron coefficient | Ion coefficient |
|---|---:|---:|---:|
| Electron only | 1 | **0.4983** | 0 |
| Two species, primary | 1 | **0.5188** | 0.0303 |
| All three coefficients free | 0.9392 | 0.5779 | 0.0673 |
| Ion only, signed | 1 | 0 | −0.6855 |

Leaving out both triangularity signs at one power at a time gave **0.480–0.508** for the electron-only fit. The two-species electron coefficient stayed positive (0.468–0.547); its ion coefficient changed sign (−0.018 to +0.064). Constraining both species coefficients to be nonnegative gave effectively the same full-pilot solution. [Coefficients and folds](coefficients.csv)

## Does it transfer?

Measure the next 2 µs phase of the learned pair on the solver trajectory, across 304 transitions from 16 validation simulations. Phase skill is the reduction in amplitude-weighted circular loss versus keeping the phase fixed. Independently, change only the preceding token’s pair rotation in the network on 64 histories and score the resulting +2 µs forecast against Gkeyll. Table entries are medians over runs.

| Rule | Phase skill ↑ | Density MSE increase vs intact FAFT ↓ | Lost density effect recovered ↑ |
|---|---:|---:|---:|
| Measured mean E×B | 57.4% | +13.80% | 57.1% |
| 1.25 × E×B | 68.3% | +8.06% | 71.7% |
| Fitted global multiplier (1.490) | 68.2% | +8.40% | 72.8% |
| Separate closed/SOL multipliers (1.514 / 1.075) | 68.0% | +9.34% | 71.7% |
| **Two species, primary** | **78.4%** | **+5.92%** | **81.1%** |
| **Half electron drift** | **78.5%** | **+5.87%** | **81.2%** |
| Full electron drift | 56.8% | +14.85% | 47.8% |
| Full ion drift | 0.8% | +25.09% | 10.4% |

The primary rule passed the planned comparison. The half-electron rule cut remaining phase loss by **32.5%** versus the 1.25× control and **25.8%** versus the fitted global speed. It lowered the corresponding edited density MSEs by 3.27% and 2.89%. Both pressure rules beat both controls and the two-region speed fit in all 16 cases on both measures. The direction of these differences is consistent, but 16 cases span only two geometry groups.

**Intact FAFT is still better.** With the half-electron substitution, individual density MSE penalties ranged from +1.13% to +12.19%. Joint nine-field MSE rose 1.12% in the median. Recovery compares distance to intact FAFT against removing rotation entirely, not against the solver. [All phase results](phase.csv) · [Paired comparisons](paired.csv) · [Network interventions](edits.csv)

![Pressure corrections improve phase and density substitution, with different directions relative to the electric drift inside and outside the last closed surface](drift.png)

## Why a single speed multiplier missed the SOL

The electron correction usually **adds** to E×B motion inside the closed region and **opposes** it over much of the scrape-off layer. The median signed cosine of the two displacement profiles was **+0.881 inside** and **−0.414 outside**. Every run had this regional sign pattern. The switch is not exactly at the separatrix: the first open patch was still aligned in 16/16 cases. The next was opposed in 14/16, and all ten farther patches were opposed in 16/16.

| +2 µs phase skill | Closed | SOL |
|---|---:|---:|
| Measured mean E×B | 60.2% | 33.9% |
| 1.25 × E×B | 72.5% | 32.5% |
| Half electron drift | **83.8%** | **36.0%** |

The improvement is much stronger inside. The half rule beat 1.25× in 16/16 closed-region comparisons and 13/16 SOL comparisons. It did not help at every radius or for every mode. [Profiles](radial.csv) · [Signs](alignment.csv) · [Spatial modes](modes.csv)

## Could the apparent advantage be numerical?

We changed the measurements, not the solver. The half-electron rule retained its advantage against the 1.25× control:

- **Double the interval.** At +4 µs, with velocity frozen at the original observation, phase skill fell to 46.6% versus 37.0% for 1.25× and 17.2% for measured E×B. The half rule still beat 1.25× in 16/16.
- **Change the radial derivative.** Fourth-order differences gave 76.1% versus 67.6%. Coarsening the radial grid before differentiation gave 74.8% versus 63.5%. Both comparisons held in all 16 runs.
- **Bypass the network.** On the Gkeyll density signal at the original 24 binormal samples, skill was 81.1% versus 73.9% for 1.25× and 63.8% for measured E×B. The advantage also held at 12 samples. The potential control at 12 samples gave 76.1% versus 58.1% for 1.25×.
- **Known-velocity control.** Translate the actual native density by *only* its measured E×B flow before averaging. Now measured E×B wins over the half-electron rule in **16/16** at both resolutions and both intervals. At 12 samples and +2 µs the scores were 91.5% versus 63.1%. Sampling and averaging alone did not reproduce the observed preference for pressure.

This does not establish solver convergence, exclude sub-2 µs aliasing, or remove possible boundary artifacts such as those identified in [E10-SEP](../../sep/README.md). [Radial differences](stencils.csv) · [Density and controls](resolution.csv)

![Real Gkeyll density prefers the pressure correction, pure E×B translation prefers the known velocity, and a fitted static map remains competitive](sampling.png)

## What the pressure result does not establish

**Which species?** Electron and ion drift profiles are strongly anticorrelated inside (median cosine −0.925). A *negative* ion multiplier can therefore imitate the positive electron correction: the ion-only fit reached 76.3% phase skill and +5.37% density MSE. The latter is slightly better than the electron rule. The data do not uniquely identify the species. Also, 215 native y-mean ion perpendicular pressures were nonpositive in the SOL, versus none for electrons. We kept all samples. All mean-density denominators were positive.

**Does instantaneous pressure matter?** A [post-hoc comparison](OFFSETS.md) retained the current E×B flow but varied the additive correction. On the same 18 later histories per simulation, the current half-electron rule scored 78.2%. Freezing the electron profile at the first observation gave 77.1%; sharing a training-average profile gave 77.1%. Using one constant offset gave 68.9%, 18 fitted radial offsets 77.1%, and 144 fixed radial/parallel offsets **79.4%**. The spatial map beat the half rule for phase in 9/16 cases. The half rule beat it for edited density MSE in 9/16, by only 0.17% in the median. [All offset comparisons](offsets.csv)

**Interpretation:** half the signed electron pressure drift is a compact alternative to a many-parameter spatial correction. Its success on solver density as well as neural coordinates makes it worth checking independently. But the present experiment does not show that FAFT computes this formula, that a specific instability causes the residual, or that ½ is universal. The cleanest next test would vary the pressure gradient independently of E×B flow and geometry, then compare the frozen predictions of the pressure rule and the fixed spatial map.

[Verification](verification.json) · [Support and decision](summary.json) · [TCV scan](https://doi.org/10.5281/zenodo.20146930) · [Hoffmann et al.](https://doi.org/10.1088/1741-4326/ae4eff). One frozen checkpoint. No new FAFT training, solver runs or sealed tests. Scientific review only.
