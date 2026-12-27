# E10-C8-P · Does the learned phase move with E×B drift?

**Yes, in part. The strongest signal is motion with the mean binormal flow.** Transporting the learned pair with the measured electric drift reduced next-step phase loss by **55.0%** versus stationary phase. It improved all 16 validation simulations. Suppressing the pair’s rotation inside FAFT raised electron density forecast MSE by **28.7%**, versus **3.0%** for suppressing the amplitude change. But keeping the mean flow alone predicted phase slightly better than using the full local velocity.

[Phase and intervention plots](phase.png) · [Frozen-flow controls](mean.png) · [Methods and code](METHOD.md) · [Primary plan](PLAN.md) · [E10-C8-V](../values/README.md)

**[Follow-up: E10-C8-D · Diamagnetic drift](../diamagnetic/README.md).** Adding half the signed electron pressure drift to the mean E×B profile improved phase loss and the edited density forecast over 1.25× E×B in 16/16 simulations. A fixed spatial offset was competitive, so the mechanism is not uniquely identified. [Results plot](../diamagnetic/drift.png) · [Numerical controls](../diamagnetic/sampling.png)

## What moves?

The [value study](../values/README.md) found two directions in temporal head B2.H11 whose spatial Fourier components sit about a quarter-cycle apart. Combine them into a complex field, `Z = PC1 + i PC2`, with phase θ and amplitude |Z|. These are learned coordinates, not two directly measured plasma fields. We tested the hypothesis

$$
\partial_t\theta \simeq -\mathbf v_{E\times B}\cdot\nabla\theta.
$$

Given Gkeyll’s electrostatic potential at t, compute the velocity and follow the estimated displacement back to where each patch’s incoming signal would have been 2 µs earlier. Compare this predicted rotation with the rotation measured when the frozen network encodes the **next solver observation**. The first test uses no forecast from FAFT and no fitted speed. A separate intervention asks whether the rotation affects FAFT’s own forecast.

![Phase prediction, regional speed dependence, and intervention on FAFT’s density forecast](phase.png)

## 1. Mean flow explains most of the prediction

Phase skill is the reduction in amplitude-weighted circular loss versus keeping the phase fixed. A negative number means worse than no motion. The table gives medians of 16 run-level comparisons on 304 transitions. The closed region lies inside the last closed magnetic surface; the scrape-off layer (SOL) lies outside it.

| Motion used to predict phase | Whole grid | Closed | SOL |
|---|---:|---:|---:|
| Reversed electric drift | −5.2% | +4.1% | −78.3% |
| Radial component alone | −0.4% | +0.4% | −6.7% |
| Fluctuating velocity alone | +1.6% | +1.9% | −2.3% |
| Shift velocity by half the periodic interval | +51.3% | +56.7% | +12.0% |
| Velocity from 8 µs earlier | +52.4% | +55.7% | +19.8% |
| Repeat the last phase increment | +53.5% | +58.7% | +6.4% |
| **Measured transverse E×B** | **+55.0%** | **+57.9%** | **+29.0%** |
| Binormal component alone | +55.3% | +59.0% | +24.8% |
| **Velocity averaged along y** | **+57.4%** | **+60.2%** | **+33.9%** |

The physical predictor beat reversal in 16/16 cases and repeating the preceding phase increment in 10/16. It beat the binormal mean in only **2/16**. Shifting the velocity along y left most of the whole-grid skill intact, but cost substantially more in the SOL. These comparisons concern short-step phase, not particle or heat transport. A weak contribution to this score need not imply weak radial transport.

**Why not call this an exact advection equation?** The direct local derivative test gave a median signed cosine of **0.567** and a gain of **0.646**, with a negative projection in three simulations. The closed-region RMS binormal displacement was 1.11 patches per step: a first-order temporal or spatial difference is not necessarily accurate at this cadence. The finite-displacement result was more consistent but not exact. [All predictions](prediction.csv) · [Paired controls](controls.csv) · [Derivative check](differential.csv)

## 2. A speed discrepancy changes sign across the separatrix

We selected one multiplier on **eight training pilots only**. Multiplying the displacement by 1.25 narrowly beat 1.50 on the pilot mean (60.63% versus 60.44%). On validation:

| Displacement | Whole grid | Closed | SOL |
|---|---:|---:|---:|
| 1× measured | 55.0% | 57.9% | 29.0% |
| 1.25× measured | 61.6% | 67.0% | 18.8% |
| 1.25× beats 1× | 16/16 | **16/16** | **0/16** |

The same direction of change appears in the direct Fourier check for all five non-Nyquist modes in the closed region. The SOL is mixed by mode. The 1.25 multiplier is an empirical correction to this measurement at this cadence, **not** a measured universal plasma velocity. Phase wraps, spatial averaging, evolving structures, waves and other missing terms could all affect it. [Speed scan](speed.csv) · [Modes](modes.csv)

## 3. A flow profile held fixed in time still works

We [followed up](MEAN.md) by freezing each simulation’s y-averaged binormal velocity at its first sampled origin. The profile varies with radius and parallel position. It is not a single scalar, and the transported field still comes from each current observation. Compare on the remaining 18 transitions per case (288 total):

| Velocity source | Measured units | 1.25× |
|---|---:|---:|
| Full local transverse drift | 54.9% | 61.4% |
| Current binormal mean | **57.2%** | **68.2%** |
| Frozen per-simulation binormal mean | 55.1% | 65.5% |
| One profile averaged over training pilots | 51.1% | 62.7% |

The current mean beat the frozen per-simulation profile in 11/16 runs at the measured speed. Even the shared training profile helped 14/16. Much of the motion is therefore predictable from persistent spatial structure. This result is weaker evidence for tracking individual fluctuating E×B velocities than the initial 55% figure alone would suggest.

![Current and frozen velocity comparisons, per-mode Fourier tests and independent single-frame controls](mean.png)

**Not an artifact of seven shared frames.** Encoding the two endpoint observations independently, one frame at a time, yielded **54.8%** phase skill versus 55.0% with eight frames. Applying the same drift to analytic signals made from Gkeyll’s density and potential gave 62.1% and 43.4%. In particular, the learned pair is not uniquely good at following drift. [Profiles](profiles.csv) · [Overlap check](disjoint.csv)

## 4. FAFT uses the rotation to forecast density

At 64 separate histories, change just the leading pair of the **previous value token** as used by the newest query. Keep every other channel, lag and attention weight intact. An exact symmetric split assigned **94.6%** of the attention-weighted pair difference’s squared norm to rotation (run range 90.8–96.1%), the rest to changing amplitude. This is not a fraction of plasma energy or a fraction of total model error.

| Intervention in B2.H11 | Electron density MSE change vs intact | Joint MSE change | Lost density effect recovered |
|---|---:|---:|---:|
| Remove rotation, keep amplitude change | **+28.69%** | +6.96% | 0% |
| Keep rotation, remove amplitude change | +3.04% | +0.43% | 89.9% |
| Substitute reversed drift | +28.53% | +7.30% | −7.4% |
| Substitute measured E×B rotation | **+13.36%** | +2.66% | **57.6%** |
| Repeat prior rotation | +10.83% | +2.32% | 62.5% |
| Substitute 1.25× E×B | +8.86% | +1.57% | 70.3% |
| Substitute 1.25× current mean flow | **+8.06%** | +1.62% | **71.7%** |
| Substitute 1.25× frozen mean flow | +9.05% | +1.88% | 70.2% |

The MSE columns compare with the next Gkeyll frame. Recovery measures squared distance **to intact FAFT** relative to the no-rotation edit, not the percentage reduction in solver error. Measured drift brought the density forecast closer to intact and lowered its error against Gkeyll versus no rotation in 16/16. Yet the intact network still beat every proposed physical replacement on density in every simulation. [All fields and ranges](edits.csv)

## Interpretation

The results support a limited mechanism: **FAFT uses a rotating representation of spatial structure whose motion is partly predictable from mean E×B flow.** They do not establish that the network evaluates the drift equation, that a given eddy moves with this velocity, or that the remaining phase is a kinetic closure. The most useful unresolved result is the opposite response to the speed multiplier on the two sides of the separatrix. A discriminating next test would compare phase residuals with pressure-gradient drift and a cadence-matched numerical control, using signs and scales fixed before validation.

One frozen startup-reweighted XL checkpoint, two validation geometry groups, one-step interventions. No new FAFT optimization, solver work, cloud allocations or sealed tests. [Verification](verification.json) · [Summary](summary.json) · [Source data](https://doi.org/10.5281/zenodo.20146930) · [Hoffmann et al.](https://doi.org/10.1088/1741-4326/ae4eff). Scientific review only.
