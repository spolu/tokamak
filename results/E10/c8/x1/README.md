# E10-C8-X1 · Pressure predicts motion better than it predicts the response to a change

**28 December 2026 · Eight Gkeyll continuations, +2 µs.** Starting from the same turbulence, we increased or decreased one species’ perpendicular pressure gradient by 5%. The density patterns separated much less than predicted. **Predicting zero separation beat the corresponding pressure rule in all four pairs**, and in all twelve individual mode comparisons. The electron rule got the pooled direction right on both shapes. The ion rule did not.

[Plan](PLAN.md) · [Hardware amendment](HARDWARE.md) · [Methods](METHOD.md) · [Results table](response.csv) · [Decision](summary.json) · [Initialization and clocks](audit.csv) · [Independent check](verification.json)

![Predicted versus observed separation and signed response by shape, species and mode](response.png)

## What the test changes

The [FAFT investigation](../EXPLANATION_NOTES.md) suggested a way to predict the binormal motion of turbulent density patterns: add half the electron pressure drift to the mean electric drift. This improved [whole-grid phase forecasts](../replication/README.md) over mean E×B in 212/212 non-calibration simulations. A negatively weighted ion drift often did better at [predicting changes](../identification/README.md). Those were observations, not interventions.

Here we ask a different question: **if we change the pressure gradient now, does the pattern immediately change speed by the predicted amount?** For each shape, compare the next rotation of a density wave in the +5% run with its rotation in the −5% run. Zero response means the two patterns rotate by the same angle. It does **not** mean either pattern stands still.

We used two frame-505 turbulent states at κ=1.8 and 0.5 MW, one each at δ=−0.60 (NT) and +0.60 (PT). The [X0 kinetic edits](../x0/README.md) acted 15–25 mm inside the last closed surface. The original parallel connection was unchanged. Each species rule predicted a signed separation from the **initial** difference in pressure drift: +0.5 times the electron drift or −0.68549 times the ion drift. Both gave negative phase differences. The other species rule, a fixed spatial correction and E×B alone all predict zero direct separation at fixed initial E. We did not refit anything or run the network.

## Size and direction are different tests

Each row pools 12 target patches × modes 3, 4 and 5 using weights from the two unchanged A repeats. The RMS is unsigned. The signed projection measures how much of the predicted pattern of phase changes appeared along the predicted direction. A perfect match gives 100%; a negative value points the other way.

| Shape · changed gradient | Predicted RMS | Observed RMS | A-repeat RMS | Signed projection | Rule loss / zero loss | Loss reduction vs reversal |
|---|---:|---:|---:|---:|---:|---:|
| NT · electron | 3.166° | **0.374°** | 0.0125° | +3.81% | 67.1× | +14.0% |
| PT · electron | 5.282° | **1.442°** | 0.0165° | +3.52% | 13.5× | +12.3% |
| NT · ion | 3.203° | **0.068°** | 0.0125° | −0.50% | 2,265× | −2.0% |
| PT · ion | 4.863° | **0.218°** | 0.0165° | +2.19% | 474× | +8.4% |

- **Fixed amplitude: neither species passed.** Even the closest comparison, PT electrons, incurred 13.5 times the circular loss of zero response. The very large NT ion ratio reflects a small observed response, not a large absolute separation.
- **Direction: electrons passed, ions failed.** Electron RMS was 30.0× and 87.6× the respective repeat gaps. Both projections were positive and both beat sign reversal. Ion RMS was 5.42× and 13.28× the repeat gaps, but NT favored the reversed sign. Five times the repeat gap is the predeclared threshold, not a significance test.
- **Most of the electron response did not follow the predicted pattern.** Its RMS was 11.8% and 27.3% of predicted RMS, but its projection was only 3.81% and 3.52%. The weighted mean angles were −0.141° and −0.274° versus predicted −3.104° and −5.016°. Only 17/36 and 15/36 individual signs agreed. The direction test is weighted, not a majority vote.

| Signed projection | Mode 3 | Mode 4 | Mode 5 |
|---|---:|---:|---:|
| NT · electron | +9.5% | +2.6% | +1.8% |
| PT · electron | +11.3% | +16.6% | **−4.5%** |
| NT · ion | −0.8% | −0.3% | −0.7% |
| PT · ion | −0.7% | +5.1% | +1.7% |

PT electron mode 5 moved against the prediction on average. Mode 5 also failed in the [parallel-connection experiment](../boundary/README.md), but X1 kept that connection fixed. This is not evidence that the two failures have the same cause. Modes 3 and 4 also failed the fixed-size test here.

## Did the edits survive the first interval?

Yes, in part. The targeted gradient difference retained 59–91% of its initial RMS at the endpoint. That is a ratio of norms, not proof the profile stayed fixed throughout the interval. The electric field and the sources also responded. We did not feed those later changes back into the prediction.

| Pair | Target gradient RMS, start → end (kPa/m) | Retained | Mean binormal E×B difference (m/s) | Density difference / A | Potential difference (V) |
|---|---:|---:|---:|---:|---:|
| NT · electron | 4.87 → 2.87 | 58.9% | 126 | 0.126% | 10.34 |
| PT · electron | 10.23 → 6.43 | 62.9% | 229 | 0.215% | 21.98 |
| NT · ion | 3.74 → 3.09 | 82.7% | 46 | 0.058% | 3.69 |
| PT · ion | 6.68 → 6.06 | 90.7% | 145 | 0.096% | 14.58 |

The last three columns are endpoint RMS differences between arms in the target region. Density is common density, normalized by the A midpoint RMS. Mean binormal velocity is averaged over y before taking RMS. **Not all field differences exceed repeat variability.** The NT/PT A gaps were 42/325 m/s for mean binormal E×B and 3.44/33.36 V for potential. Both PT effects on these diagnostics were smaller than the corresponding gaps. The density midpoint displaced from the A midpoint by 1.29–2.15 × 10¹⁵ m⁻³, versus 1.74–7.26 × 10¹⁶ m⁻³ between arms. The potential midpoint displacement reached 12.55 V for NT electrons, larger than their 10.34 V signed-pair RMS. [Full field comparisons](fields.csv)

The compensating pressure-gradient changes on the other 32 radii had 1.09–1.21 times the target L2 norm initially and 0.95–1.20 times at the endpoint. The original edits also changed binormal fluctuations and perpendicular third moments. These are responses to complete kinetic edits, not changes to one isolated scalar.

**Sources.** The original deck initializes the particle inputs to zero, with a small projection floor. The [restart projection](https://github.com/gkeyllorg/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/gyrokinetic/apps/gk_species_projection.c#L329-L335) precedes [adaptive boundary-loss feedback](https://github.com/gkeyllorg/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/gyrokinetic/apps/gk_species_source.c#L311-L352). The initial source-density coefficient norms were ~5–6 × 10⁻⁷, versus ~3–4.5 × 10²⁵ by the endpoint. The huge [restart-normalized ratios](sources.csv) therefore do not measure a large difference between arms. A **post-hoc** comparison using the mean of the two endpoint norms gives at most 0.31% separation for source density and 1.02% for the Hamiltonian diagnostic. These are DG coefficient norms, not estimates of total heating power. [Endpoint normalization](source-endpoints.csv)

## Initialization, numerical checks and cost

- All eight zero-update preflights passed before any advance. Each branch then passed a second native check before its first update. Across all 16 starts the largest error in the requested gradient **change** was 1.41 × 10⁻¹² or less. Potential differed from either unchanged start by ≤1.18 × 10⁻¹⁴ relatively, mean binormal E×B by ≤2.72 × 10⁻¹¹ m/s RMS. The normalized source discrepancy was ≤5.49 × 10⁻¹⁵. Original-connection face residuals stayed below 1.94 × 10⁻¹² through the endpoints, versus ≥1.51 for the alternative.
- Both shapes reached their exact original frame-506 clocks: +1.998469 µs NT, +1.998975 µs PT. 6,362 accepted updates, 13 timestep caps, 4,778 stage-2 and 389 stage-3 failures, 29,031 RHS calls. The RK failures are retries in the adaptive solver, not failed trajectories.
- No nonpositive y-mean densities. Across the eight evolution starts → endpoints, nonpositive ion density samples numbered 188 → 176 and nonpositive perpendicular ion pressures 684 → 692. All were outside the closed region. None for electrons. No masking, clipping or dropped trajectories. These checks do not certify every distribution polynomial.
- One two-H100 SXM host, four sequential pairs. All plus arms used device 0, all minus arms device 1, same placement at both starts. Thus sign and physical device were not counterbalanced. The [unchanged starts](STARTS.md) agree to roundoff where comparable, but the A repeats used L40S, **not** H100. No same-hardware noise estimate or new unchanged continuations.
- [Independent scalar reconstruction](../../../../e10/c8_x1_verify.py) from the prescribed 10% contrast and unchanged native cells matched 48 circular loss sums to 3.47 × 10⁻¹² relative and 16 projections to 2.23 × 10⁻¹³ absolute. The aggregate tables reproduced byte for byte.
- Private build `e10/c8-x1-build-01/sm90/`: 17 objects, 993,021,451 bytes. Panel `e10/c8-x1-01/panel/`: 53 objects, 319,246,629 bytes. Verified both inventories and digests. Both workers, both watchdogs, four dedicated disks, IPs, security groups and temporary watchdog grants removed and independently checked.
- **€9.01 estimated leases** (€0.35 preparation, €8.67 GPU phase, totals calculated before rounding), before tax, storage and transfer. GPU host lease 76.75 min, 2.56 H100-hours. €24 reservation. No training, longer continuations or sealed-test access.

## Interpretation

The half-electron correction remains useful for predicting motion in existing turbulence. It substantially overstates the immediate density-phase response to these kinetic edits. That rules out using it unchanged as a one-interval response law in these two states. It does not show that pressure is irrelevant, identify an instability or establish a universal smaller coefficient.

A useful next test would swap the devices assigned to the signs, repeat unchanged controls on the same hardware, and track the pressure, potential and phase differences over several intervals at independent starts. That would distinguish a delayed response from a short restart transient more directly. No such extension ran here.

[Moving-wave explanation](../EXPLANATION_NOTES.md) · [X0 inputs](../x0/README.md) · [TCV ensemble](https://doi.org/10.5281/zenodo.20146930) · [Hoffmann et al.](https://doi.org/10.1088/1741-4326/ae4eff)
