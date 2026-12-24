# E4b · Can FAFT develop turbulence from one initial frame?

**[Update · XL and XXL at 1.6M targets](#when-do-the-signs-diverge)** — both now sustain at least half the archived separatrix flux in **8/8 positive-triangularity runs**, up from 1/8 in the final cold window. Both tend to overshoot. [Comparison plot](triangularity.png) · [E5 scorecards](../E5/physics/README.md)

## Original comparison · XL 400k

At 800–998 µs, the startup-trained model produced at least half the archived outward turbulent particle flux at the separatrix in **10 of 16** validation runs. The original model did so in **none**. By the final window, eight of those ten still did. With four observed turbulent frames instead of a cold start, the same new model did so in **all 16**.

The improvement is large, but uneven. **Neither cold-start model passed the whole-grid physical checks in any run.** Startup training also increased the number of nonpositive densities. These are forecasts of archived Gkeyll simulations, not validated replacements for the solver.

[Design](PLAN.md) · [Short forecasts](forecasts.md) · [Startup traces](startup.png) · [All runs](cases.png) · [Profile errors](profile-errors.csv) · [Shaping errors](contrast-errors.csv) · [Physical checks](validity.csv)

![Each row shows the same simulation at a common age and at its final window. Ten startup-trained runs recover substantial outward flux near 1 ms; eight retain it at the end. Warm starts avoid the split.](cases.png)

**Decision:** adopt [training from frame 1](../../PROTOCOL.md#dataset-preparation-for-new-fits) for future fits. Keep the existing short-forecast scorecard and report cold and warm physical checks separately. [Shared preparation code](../../e1/forecast/startup.py) · [Usage](../../e1/README.md#new-forecast-fits--train-from-frame-1).

## What changed

Both networks are nine-field FAFT zero-shift XL, trained from scratch on the same 32 simulations with seed 17, physical batch four and 400,000 sampled targets. We reused the [original checkpoint](../E2/checkpoints.json). The original sampler started at frame 32. The new one starts at frame 1. It saw **1,532** examples with missing history and **13,833** more from frames 4–31. This tests early transients **and** padding together, not padding alone.

Both cold runs start from `[0,0,0,I]`. `I` is the actual initial field; zeros are missing slots **after normalization**. Geometry and controls remain real. The first prediction is at 2 µs. By the fifth prediction every dynamic input comes from the network itself. No added noise, later observations, restarts or clipping. This differs from [E3B](../E3B/README.md), which repeated frame zero or used a short solver bootstrap with a 1M model.

The [short-forecast cost](forecasts.md) was small: **+1.25%** reset MSE and **+3.85%** at +8 µs on the original validation support. Both models selected their actual 400k endpoints. One seed per policy; no test cases.

## At the same simulation age

Frames 400–499, before the frame-500 solver revision transition. Values are medians over all 16 cases. Wins count cases where the startup-trained model has smaller absolute error, not differences between medians. Density RMS is relative to mean density. Flux units: 10²⁰ m⁻² s⁻¹ for turbulent E×B particle flux, kW/m² for electron conductive heat.

| Site and statistic | Gkeyll | Original | Startup-trained | Wins / 16 |
|---|---:|---:|---:|---:|
| Edge density (10¹⁹ m⁻³) | 3.09 | 0.42 | 3.53 | 14 |
| Edge density RMS | 8.29% | 15.68% | 8.40% | 12 |
| Edge electron temperature (eV) | 199 | 244 | 143 | 8 |
| Edge turbulent particle flux | 4.03 | 3.85 | 2.82 | 14 |
| Separatrix density (10¹⁹ m⁻³) | 0.862 | 0.401 | 0.849 | 12 |
| Separatrix density RMS | 27.73% | 5.77% | 27.01% | 14 |
| Separatrix turbulent particle flux | 8.12 | 0.042 | 6.44 | 10 |
| Separatrix electron conductive heat | 16.03 | 0.037 | 9.08 | 12 |
| SOL turbulent particle flux | 4.24 | 2.83 | 4.19 | 8 |
| SOL electron conductive heat | 7.99 | 1.52 | 3.63 | 13 |

**The median hides two groups.** In ten cases the new model recovered 55–119% of each run's Gkeyll separatrix turbulent flux. In the other six it produced −17% to +0.22%, including five inward predictions. The original never exceeded 5.3%. The 50% line describes this gap after the fact; it is not a selection rule. Across all 16, the new median absolute flux error fell from 8.12 to 3.09, but its 90th percentile remained 9.19. Median absolute density RMS error fell from 21.61 to 2.72 percentage points.

**Growth and persistence differ.** Both networks crossed half the Gkeyll reference fluctuation level at the separatrix in all 16 runs. In the last two 20 µs bins through 1 ms, 12 original and seven startup-trained runs were below that level in both bins, versus none for Gkeyll. This diagnostic centers each snapshot over the binormal coordinate before time averaging. The table instead centers over the joint 100-frame window. Neither fluctuation amplitude alone nor the crossing test measures transport.

![Median density, electron temperature, instantaneous relative density fluctuations and turbulent particle flux through one millisecond.](startup.png)

## How long does it last?

The final 100 frames span different ages in different archives. The cold predictions continue without a reset. The warm comparison starts separately with the four observed frames immediately preceding those same 100 targets. It reuses the [original warm forecasts](../E3/free-runs.md). It tests continuing existing turbulence, not generating it from scratch.

| Separatrix turbulent flux | Gkeyll median | Original median | New median | Original ≥ half | New ≥ half | New wins / 16 |
|---|---:|---:|---:|---:|---:|---:|
| Cold, 800–998 µs | 8.12 | 0.042 | 6.44 | 0 | 10 | 10 |
| Cold, final window | 8.65 | 0.061 | 2.57 | 0 | 8 | 10 |
| Warm, final window | 8.65 | 7.06 | 7.81 | 15 | 16 | 14 |

In the final cold window, eight runs retained 71–111% of the archived outward flux; the other eight predicted inward flux. Two additional losses came at κ = 1.2, δ = +0.15, 0.1 and 0.5 MW. Different archive lengths confound geometry and elapsed time. The comparison does not isolate a cause for the decay.

**Warm starts remained strong.** The new model reduced median absolute separatrix flux error from 1.68 to 0.99 and electron conductive heat error from 4.32 to 2.68 kW/m², improving 14/16 and 12/16 cases respectively. Better warm transport statistics can coexist with slightly higher short-forecast MSE.

## Does it predict the effect of shaping?

**Not reliably from frame zero.** At 800–998 µs, substantial separatrix flux returned in 7/8 negative-triangularity and 3/8 positive-triangularity cases. At the end those counts were 7/8 and 1/8. Gkeyll transported particles outward in every case. A model that loses transport on only one side of a pair can badly exaggerate the shaping effect.

Each entry below is a sign match for positive minus negative triangularity, at fixed κ, |δ|, power and radius. Eight pairs × three sites give 24 correlated comparisons. A is the preceding Gkeyll window, B the target. “Resolved” requires matching A/B signs, adequate B sampling and |B| > 2 jackknife SE for the contrast. It is not a confidence guarantee.

| Statistic | Earlier Gkeyll vs B, cold age | Original cold | New cold | New cold, resolved only | New warm, final window |
|---|---:|---:|---:|---:|---:|
| Density | 22/24 | 17/24 | 16/24 | 11/14 | 21/24 |
| Electron temperature | 18/24 | 15/24 | 14/24 | 3/9 | 19/24 |
| Ion temperature | 24/24 | 8/24 | 12/24 | 4/11 | 23/24 |
| Turbulent particle flux | 15/24 | 14/24 | 13/24 | 3/3 | 15/24 |
| Electron conductive heat | 9/24 | 10/24 | 8/24 | 1/2 | 17/24 |

The new model got all three resolved turbulent-flux signs right at the common age, but the median contrast error across all 24 was **2.03** versus **0.79** for predicting no change or holding the initial input, **1.01** for the original model and **1.44** for A. Six target contrasts carried a drift flag. In the final cold window, two SOL pairs lacked valid density support; the model got 13/22 flux signs right. The warm flux contrast error (0.97) still exceeded predicting no change (0.76).

### When do the signs diverge?

**24 December · The positive-triangularity collapse does not recur at 1.6M targets.** Both [E5 endpoints](../E5/physics/README.md) sustain outward transport in all eight positive-δ cases. Both overshoot in seven of those eight final windows. The problem has shifted from losing the flux to predicting its magnitude.

The comparison uses the same eight pairs of validation runs, matched by κ, |δ| and heating power. All three models use the same nine fields and start once from `[0,0,0,I]`. The 400k row is **E4b's startup-trained XL**, not the original E2d control. E5 changed both the training set (32 → 220 runs) and the budget (400k → 1.6M targets). Only the two 1.6M fits share the same training data, draw stream and update count.

[![Startup-trained XL 400k, XL 1.6M and XXL 1.6M: matched edge fluctuation amplitude, mean density and separatrix turbulent flux through 1 ms.](triangularity.png)](triangularity.png)

**The early warning changed.** In E4b, at 202–400 µs, the median separatrix flux ratio was still similar for negative and positive δ (76% and 77%). But the edge density fluctuation RMS ratio was lower on the positive side in all eight pairs, both then and at 402–600 µs. Its positive-δ median fell from 89% to 85% of Gkeyll. At 1.6M, the corresponding ratios were **106% → 121% for XL** and **112% → 132% for XXL**. Even when the positive side is lower than the negative side, it need not be too weak. By the last block through 1 ms, positive-δ mean edge density reached 146% of Gkeyll for E4b versus 100% and 98% for the two E5 models.

#### Separatrix transport by triangularity

Median signed turbulent particle flux as a percentage of the same run's Gkeyll flux. Each entry is **negative δ / positive δ**, eight runs per sign. The last column counts runs reaching at least half the archived outward flux in the final cold window. This threshold is descriptive, not a physical pass.

| Startup-trained fit | Cold · 800–998 µs | Cold · final | Warm · final | Cold final ≥ half |
|---|---:|---:|---:|---:|
| XL 400k | 83.4% / −1.7% | 87.8% / −0.2% | 88.2% / 96.8% | 7/8 · 1/8 |
| XL 1.6M | 133.0% / 162.3% | 108.1% / 143.4% | 111.1% / 129.7% | 7/8 · 8/8 |
| XXL 1.6M | 120.4% / 143.7% | 106.7% / 140.7% | 106.5% / 118.1% | 8/8 · 8/8 |

**Positive δ remains harder.** In the final cold window, XXL's median absolute relative flux error was **8.8% at negative δ vs 40.7% at positive δ**. For XL 1.6M it was 16.5% vs 43.4%. XL's one sub-half result was at negative δ (`00227`, 46%). XXL's largest overshoot was at κ = 1.2, δ = +0.15, 5 MW (`00051`, 253%). See [all 16 cases](../E5/physics/cases.png).

**Outward transport is not the same as a correct shaping response.** Gkeyll had larger final separatrix flux at positive δ in only 2/8 pairs. Both 1.6M cold forecasts predicted that ordering in 6/8. XL got the direction of the paired difference right in 0/8, XXL in 4/8. Only one of the eight reference differences was resolved; the earlier Gkeyll window itself agreed in 2/8. The final windows also differ in age. These are descriptive counts, not a reliable ranking of shaping skill. [Matched differences](../E5/physics/contrasts.csv)

#### What changed in the flux?

Turbulent flux is density fluctuation RMS × radial E×B velocity RMS × their correlation. The positive-δ cases show the switch clearly. These are medians over the eight **final cold** windows. The two RMS columns are ratios to Gkeyll; the correlation is dimensionless. Do not multiply separate medians.

| Fit | Density RMS | Radial velocity RMS | Density–velocity correlation | Inward flux |
|---|---:|---:|---:|---:|
| Gkeyll | 100% | 100% | +0.373 | 0/8 |
| XL 400k | 17.1% | 17.5% | −0.049 | 7/8 |
| XL 1.6M | 112.9% | 132.5% | +0.343 | 0/8 |
| XXL 1.6M | 116.9% | 131.9% | +0.323 | 0/8 |

The correlation now has the right sign, but **both amplitudes are too large** in the median. The pattern already appears at the common age: the 400k positive-δ median correlation was −0.111 versus +0.365 in Gkeyll; XL and XXL 1.6M reached +0.329 and +0.335. With warm starts, XXL's final positive-δ median flux ratio drops from 141% to 118%, still high.

**Revised hypothesis.** The 400k result suggested insufficient drive or excessive damping at positive δ. [Hoffmann et al., §V and Fig. 10](https://arxiv.org/pdf/2605.01117v3#page=10) report stronger linear trapped-electron-mode drive there. The E5 result argues against a general inability of this nine-field model to sustain that transport. The remaining discrepancy concerns fluctuation amplitudes and their nonlinear saturation. The identity above does not establish a mechanism, and these fits cannot separate training diversity from duration. Neither 1.6M model passes the [full-trajectory physical screen](../E5/physics/README.md#physical-checks).

[Summary table](triangularity.csv) · [Code](triangularity.py) · [E4b traces](traces.csv) and [profiles](profiles.csv) · [E5 traces](../E5/physics/traces.csv) and [profiles](../E5/physics/profiles.csv). Reproduce with `python -m results.E4b.triangularity` from the repository root using NumPy and Matplotlib. The plot averages ten snapshot-centered 20 µs bins per run before dividing, from frames 1–100 through 401–500. The tables use joint time–space centering over frames 400–499 or each run's final 100 frames. The code checks matching pairs, reference values and the flux identity in each run.

## Physical validity

The counts below refer to the two 400k fits. See [E5 physical checks](../E5/physics/README.md#physical-checks) for the 1.6M endpoints.

All **48/48** new rollouts finished numerically: 12,640 predictions per cold model and 1,600 new warm predictions. No nonfinite or runaway stops. Numerical completion is not physical validity.

| Cold-start check | Original | Startup-trained |
|---|---:|---:|
| Whole-grid failures, entire trajectory | 16/16 | 16/16 |
| Whole-grid failures, 800–998 µs | 16/16 | 16/16 |
| Whole-grid failures, final window | 16/16 | 16/16 |
| Three-site midplane failures, 800–998 µs | 0/16 | 7/16 |
| Three-site midplane failures, final window | 0/16 | 8/16 |
| Nonpositive electron densities, 800–998 µs | 36,396 | 372,105 |
| Nonpositive parallel electron temperatures at positive density, 800–998 µs | 270,768 | 395,191 |

Each 100-frame window covers 22,118,400 grid samples per channel across the panel. The new model had fewer cases exceeding the parallel electron temperature limit (13 rather than 16) but more violations overall. The [frozen limits](../E3/setup.md) apply per run and channel. No repairs or low-density masks. Invalid densities block derived statistics at affected radii. Midplane statistics can look good while other cells fail; these cold checks do not certify the warm trajectories.

## Figures, tables and verification

The radial panels show all four 1 MW shapes. Bands show block jackknife uncertainty where available. Tables include all powers, both geometry groups and the pooled comparison.

| Initialization and window | Profiles | Turbulence | Signed transport | Triangularity |
|---|---|---|---|---|
| Cold · 800–998 µs | [Profiles](age-profiles.png) | [Fluctuations](age-turbulence.png) | [Fluxes](age-transport.png) | [Contrasts](age-shaping.png) |
| Cold · final | [Profiles](tail-profiles.png) | [Fluctuations](tail-turbulence.png) | [Fluxes](tail-transport.png) | [Contrasts](tail-shaping.png) |
| Warm · final | [Profiles](warm-profiles.png) | [Fluctuations](warm-turbulence.png) | [Fluxes](warm-transport.png) | [Contrasts](warm-shaping.png) |

[24,480 profile rows](profiles.csv) · [12,240 contrasts](contrasts.csv) · [Profile errors](profile-errors.csv) · [Contrast errors](contrast-errors.csv) · [20 µs traces](traces.csv) · [Growth](growth.csv) · [Cold validity](validity.csv) · [Reproduction](PLAN.md#reproduce-the-comparison)

The [fit](../../e1/nullstart/fit.py) completed on one H100. The first replay launcher failed before inference. We fixed the PyTorch TF32 setting, verified both endpoints, switched the stopped instance to an RTX PRO 4500 Blackwell and ran evaluation only. Both cold models used the same GPU in FP32 with TF32 disabled. The original warm control used an L40S; the warm comparison is not a bitwise hardware match.

Verified **357 private objects** (26,897,239,637 bytes) under `e4b/nullstart-01/xl/`, including all 40 checkpoints, 48 new trajectories and 16 diagnostic bundles. Checked both optimizer and sampler states at 200k and 400k, the Gkeyll references against E3B and the final windows against E3. Independently verified removal of the worker and watchdog, disks, IPs, security groups and temporary watchdog access. Estimated leases: H100 €19.45, RTX €0.60, watchdog €0.55, **€20.60 total** before tax and persistent storage. The RTX recovery stayed within the €5 cap.

Data: Hoffmann et al., [TCV Miller Geometry Parameter Scan](https://doi.org/10.5281/zenodo.20146930) · [Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff). Scientific review only.
