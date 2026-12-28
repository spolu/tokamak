# Next steps · From forecasting turbulence to predicting transport

**25 December 2026 · Research strategy after E5.** [Protocol and success criteria](PROTOCOL.md) · [Three-model physics report](results/E5/endpoints/README.md) · [Transport studies](results/E10/README.md)

**Can we predict how changing a tokamak’s geometry changes turbulent transport without running a full gyrokinetic simulation for every design?**

**[Loss decision](results/E5/norms/decision.md): scale FAFT with per-field relative L2.** Close the loss study. Revisit only if scale-up falls short. Keep standardized MSE for evaluation and the MSE-trained XXL 1.6M as the cold transport benchmark.

Relative L2 passes the warm screen, but six cold runs lose outward transport. Neither fit reliably predicts the *difference* between two shapes. Test sustained transport from frame zero, not just continuation from observed turbulence. The [angular integration now covers 116 pairs](results/E10/replication/README.md). Challenge the measured change of scale with numerical controls before causal Gkeyll tests.

The research plan below does not authorize launches. Defer a billion-parameter model and keep the tests sealed. Results come from training and validation.

## Where the project stands

The [MAST TokaMark work](archive/mast-tokamark/README.md) is archived. The current program uses the Gkeyll TCV Miller scan.

| Experiment | Status and main result |
|---|---|
| [E0 · Ground truth](results/E0/train220.md) | 220 available training runs, 181,003 native 3D frames and 36,286 paired kinetic snapshots. Four training archives unavailable. 16 validation simulations; 16 sealed tests. |
| [E1 · First forecast](results/E1/closeout.md) | Four frames of history, physical batch four and one-step training became the reference. [Direct multistep training](results/E1/direct200.md) did not consistently improve short rollouts. |
| [E2 · Fourier vs attention](results/E2/README.md) | Field-aligned Fourier attention (FAFT, zero shift) beat matched Axial-T on reset error by 28.6%. [Larger fits](results/E2d/big/README.md) improved forecasts further. |
| [E3 · Free run](results/E3/README.md) | All 224 warm rollouts reached 200 µs. Only 13 passed physical stability checks. No finalist. Transport statistics can remain useful after individual eddies diverge. |
| [E3B · Shaping trends](results/E3B/README.md) | A 6 µs solver bootstrap restored much of the missing edge turbulence, not reliable shaping responses. |
| [E4-B · Higher moments](results/E4/README.md) | Predicting and feeding back four additional third moments raised common nine-field reset error 20.8% in the matched XL 400k test. Keep nine fields. E4-A retired; E4-C parked. |
| [E4b · Learning from frame zero](results/E4b/README.md) | Restoring early targets and padding missing history after normalization raised final cold half-flux recovery from 0/16 to 8/16. The experiment changed both together. |
| [E5 · Capacity vs duration](results/E5/endpoints/README.md) | All three fits and 96 endpoint trajectories finished. At similar training cost, wider XXL beat longer-trained XL on short forecasts and sustained transport. [Checkpoint sweeps](results/E5/grid/README.md) are retrospective. |
| [E5 · Loss study](results/E5/norms/README.md) | Closed. Relative L2 cut +8 µs MSE by 25.3% and passed all 16 warm stability checks. Cold final half-flux recovery fell from 16/16 to 9/16. |
| [E6 · New shapes and E7 · Power jump](PROTOCOL.md#5-test-generalization) | Not opened. Freeze both protocols before testing. |
| [E8 · The 100× test](PROTOCOL.md#6-measure-the-speedup) | Pending. Report throughput, not equivalent-simulation speedup, until fidelity passes. |
| [E9 · Locality](results/E9/README.md) | Local fluctuation amplitudes improve near-term flux forecasts. Separatrix amplitudes add information about outer turbulence. No causal nonlocal closure established. |
| [E10 · Extract a rule](results/E10/README.md) | Network interventions identify electric-drift responses. |
| [E10-SEP · Triangularity and the separatrix scale crossover](results/E10/sep/README.md) | [Changing the parallel connection](results/E10/sep/phase/README.md) reversed the mean odd-mode coherence preference. The regional crossover survived one short matched test. |
| [E11 · Try to break the rule](PROTOCOL.md#e11--try-to-break-the-rule) | Proposed controlled kinetic restarts. Bring the most discriminating tests forward. |

## What the simulator can do

E5 uses four frames of eight native electron and ion moments plus potential, fixed geometry and prescribed controls, at 2 µs cadence. **Cold** starts from the actual initial frame and three null slots after normalization. **Warm** starts from the four observed frames before the final 100 targets. Neither receives another observation. Compare the same final 200 µs window, and separately compare cold starts at a common age of 800–998 µs.

### Capacity wins the original MSE comparison

| Endpoint | XL 1.6M | XL 3.2M | XXL 1.6M |
|---|---:|---:|---:|
| Parameters | 28.05M | 28.05M | 95.96M |
| Optimizer GPU-hours | 14.39 | 28.80 | 28.06 |
| Full training reset MSE | 0.003063 | 0.002575 | **0.002492** |
| Full validation reset MSE · +2 µs | 0.003386 | 0.002942 | **0.002887** |
| Validation / training | 1.11× | 1.14× | 1.16× |
| Four-step mean MSE | 0.009808 | 0.008453 | **0.008028** |
| Fourth-step MSE · +8 µs | 0.018243 | 0.015870 | **0.014851** |
| Cold final radial particle-flux error | 43.2% | Incomplete · 15/16 | **19.4%** |
| Warm radial particle-flux error | 21.4% | 18.4% | **14.0%** |
| Cold final separatrix flux ≥ half Gkeyll | 15/16 | 9/16 | **16/16** |
| Cold final inward instead of outward | 0/16 | 5/16 | 0/16 |
| Warm fluctuation-power checks | 19/21 | 19/21 | **21/21** |
| Warm whole-grid passes | 0/16 | 0/16 | 0/16 |
| Complete cold whole-grid passes | 0/16 | 0/16 | 0/16 |

The training/validation pair uses the [common train32 scale](results/E5/train-valid.csv). The four-step scores use [official E5 train220 units](results/E5/progress.csv). On that scale XXL’s reset MSE is 0.002887 versus [persistence 0.160778](results/E5/launch.md), a **98.2% reduction**. Full reset scores cover 173,963 training and 12,144 validation origins. Each simulation has equal weight. These are three scratch fits at one seed, not a scaling law.

The radial error is the median across 16 runs of the sum of absolute differences divided by the sum of absolute Gkeyll values over all 34 interior radial cells. Nonpositive density blocks part of long XL’s cold profile in `00253`; no median over the surviving 15. The separatrix measurement remains available for all 16. Reaching half the reference is descriptive, not an accuracy threshold: XXL overshoots in 13/16 cold final windows, by as much as 2.53×.

[Training and validation](results/E5/train-valid.png) · [Forecast curves](results/E5/progress.png) · [Transport by case](results/E5/endpoints/cases.png) · [Endpoint data](results/E5/endpoints/summary.csv)

### Radial structure outlasts the individual eddies

| XXL 1.6M · median across runs | Cold radial correlation | Cold relative error | Warm relative error |
|---|---:|---:|---:|
| Electron density | 0.999 | 7.4% | 3.1% |
| Electron temperature | 0.994 | 24.2% | 10.3% |
| Ion temperature | 0.954 | 15.8% | 3.0% |
| Density skewness | 0.907 | 32.0% | 31.6% |
| Turbulent particle flux | 0.974 | 19.4% | 14.0% |
| Electron conductive heat | 0.907 | 25.4% | 18.1% |

[Cold profiles](results/E5/endpoints/tail-profiles.png) · [Warm profiles](results/E5/endpoints/warm-profiles.png) · [All diagnostics](results/E5/endpoints/radial-summary.csv)

A different question is whether the model puts the same eddy in the same place. On [four matched 1 MW clips](results/E5/eddies.md), the mean midplane electron-density fluctuation correlations were:

| Lead | +2 µs | +8 µs | +16 µs | +20 µs | +40 µs |
|---|---:|---:|---:|---:|---:|
| Earlier XL 1M | 0.994 | 0.927 | 0.700 | 0.555 | 0.002 |
| XXL 1.6M | 0.996 | 0.960 | 0.801 | 0.635 | 0.037 |

This comparison changes data and training as well as size. Across the 16 E5 warm cases, XXL’s median first crossing below 0.5 is 23 µs for electron density and 34 µs for potential. Do not treat this as a chaos limit: at two origins, [unchanged Gkeyll restarts](results/E3/restart-correlations.md) still correlated above 0.999 with each other at +32 µs. The solver sees the full kinetic state; the network does not.

## The failures that should drive the next experiments

### 1. Better one-step forecasts can make a worse simulator

Doubling XL training cut +8 µs error by 13.0% and improved warm transport. Yet five cold trajectories ended with weak inward rather than outward separatrix flux. The same checkpoint recovered **75–117% of Gkeyll’s outward flux in all five** when started warm.

For electron turbulent particle flux at the outboard midplane, decompose the covariance over the same binormal and time window:

$$
\Gamma_{\rm turb}=\langle\delta n_e\,\delta v_r\rangle
=\underbrace{\sigma_{n_e}\sigma_{v_r}}_{\text{amplitude product}}\,
\underbrace{\rho(n_e,v_r)}_{\text{alignment}}.
$$

In the [five reversals](results/E5/endpoints/alignment.png), the cold amplitude product fell to **0.9–3.7%** of Gkeyll’s. Median alignment changed from +0.36 in Gkeyll to −0.62 cold and +0.34 warm. All five initially crossed the fluctuation threshold. The [case data](results/E5/endpoints/separatrix.csv) distinguish weak fluctuations from the wrong sign; they do not establish whether excess damping, incorrect growth or missing state caused either.

### 2. Physical validity and realistic fluctuation power come apart

In the [checkpoint sweep](results/E5/grid/README.md), XXL at 160k targets passed **13/16** warm grid checks and **3/21** power checks. At 1.6M it passed **0/16** and **21/21**. Its warm radial flux error fell from 60.9% to 14.0%. The whole-state squared correction barely changed: 3.98 to 3.88 × 10⁻⁷.

The strict screen measures violation frequency per condition and simulation. The continuous diagnostic averages squared distance to admissible moments over the entire state. Neither replaces the other. In XXL’s warm runs, 98.7% of nonpositive parallel electron temperatures at positive density occur in the six outermost radial cells. A good midplane score can hide this failure. Conversely, smoothing away turbulence can make a field look admissible.

### 3. Predicting a profile is easier than predicting its response to shaping

XXL’s cold particle-flux profiles correlate at 0.974 with Gkeyll, yet it predicts the direction of the paired separatrix triangularity effect in only **4/8** pairs. Only one reference difference was resolved; the earlier Gkeyll window agreed in 2/8. Median absolute relative separatrix flux error is **8.8% at negative versus 40.7% at positive triangularity**. Test paired changes against predicting no change and against solver variability, not just against the two absolute profiles. [Shaping analysis](results/E4b/README.md)

Heat is a separate challenge. XXL’s warm signed ion conductive heat discrepancy is **2.65×** the difference between adjacent Gkeyll windows. XXL generates a resolved [ion-temperature hole](results/E3/hole/README.md) from frame zero in `00252` at 0.1 MW, but none of the three warm models beats repeating the input frames on median rebound error. The 1 MW reference in `00254` drifts. One striking profile is not general skill.

## The strongest physics leads

### E10-SEP · Triangularity and the separatrix scale crossover

**[28 December · E10-SEP-T](results/E10/sep/time/README.md).** The mean of 116 archived pairs shows the crossover at every 32 µs offset. Individual pairs show it only 61.5% of the time. The restart pair was fifth most consistent at 91.9%. By contrast, simultaneous negative coherence preferences for both fields and shapes occur in only 4/22,388 overlapping 16 µs windows under the original connection. Use short runs for the winding response, not for a sustained crossover claim. Compare at least two 200 µs windows after checking drift.

**[28 December · E10-SEP-B](results/E10/sep/phase/README.md).** A 12-cell shift reversed the mean winding preference of modes 3 and 5 for potential and density coherence in both shapes. The ion-transport preference fell in both but reversed only in NT in the fixed late window. The [regional crossover](results/E10/sep/phase/crossover.png) survived by all three measures; the last closed cell changed sign by all three. One 32 µs pair, not an equilibrium test. The next question is whether the regional signs survive after the plasma has adapted to the connection.

**[27 December · projected scales and parallel connection](results/E10/sep/README.md).** A 20 mm two-point measurement reproduces the regional signs in 108/116 pairs; smooth filtering gives 109/116. The [native potential](results/E10/sep/TRACE.md) follows the input deck’s 1.5q shift, half the 3q displacement from matching the endpoints of the coordinate map before periodic reduction. That shift predicts an [even–odd pattern](results/E10/sep/parity.png) in modes 3–5. Measured away from the boundary, the preference for even windings in turbulent ion transport is positive and larger on closed lines in **232/232 simulations**. The NT − PT difference in that preference meets both conditions in 80/116 pairs. One shared grid and q profile: this does not establish that the boundary causes the crossover.

**[27 December · full-poloidal replication](results/E10/replication/README.md).** Beyond the [12-pair pilot](results/E10/surface/README.md), 93/104 pairs show the same regional change: modes 3–5 carry more of the NT − PT turbulent ion transport difference inside the last closed surface, modes 1–2 outside. In the 104-pair mean, the two bands exchange roles between the last closed and first open cells, while the total difference barely moves (+25.19 to +25.15 × 10²⁰ ions/s). The aggregate profile survives the two time halves and an alternate derivative. The regional result holds in 102/116 pairs overall, but only 6/116 match the sign at every radius. [Radial result](results/E10/replication/crossover.png) · [Amplitude, phase and sensitivity](results/E10/replication/checks.png).

**Why modes 1–2?** The [E10 analysis plan](results/E10/alignment/PLAN.md) grouped the 24 binormal samples into Fourier bands 1–2, 3–5, 6–11 and the endpoints 0 and 12. The first band contains the two longest nonconstant variations: one and two cycles across the periodic $y$ interval. This was an analysis choice made before the comparison, not a finding that exactly two modes are necessary or sufficient.

At each snapshot, [the calculation](e10/alignment.py) splits the covariance of ion density and radial E×B velocity into signed contributions from each spatial scale. It transforms the centered fields with square-root quadrature weights so that the contributions sum to the measured covariance. These are **analysis bins**, not FAFT filters or global toroidal modes $n=1,2$. The [simulated sector](results/E1/training-data.md) spans 120° at fixed radius and poloidal angle. In an ordinary unweighted periodic expansion, one and two cycles across that sector repeat three and six times around the full torus.

In [92 additional Gkeyll pairs](results/E10/channels/README.md) matched for elongation, absolute triangularity, heating power and simulation age, negative triangularity had higher turbulent **ion** particle flux at the standard separatrix sample in **83/92** pairs. The low-band contribution was higher in **84/92**. In the [paired means](results/E10/channels/summary.csv), negative minus positive triangularity gave +1.243 overall and +1.128 from modes 1–2, in units of 10²⁰ m⁻² s⁻¹. Their ratio is **91% of the mean signed difference**, not 91% of total flux or variance. Other modes can cancel. [Modes 3–5](results/E10/alignment/README.md) contributed more to fast changes in density–velocity alignment.

This is the strongest candidate for a near-term physics paper. The distinction between a local turbulent covariance and a global loss is decisive: full signed ion particle and thermal flux contrasts reversed across adjacent midplane rings in 12/12 checked pairs. The radial projection of magnetic drift changes with position. Neither ring alone measures confinement.

### Opposing ion heat contributions have a simple description

A [radial displacement estimate](results/E10/xl/README.md) using the ratio of ion temperature-anisotropy and density gradients plus contemporaneous turbulent ion particle flux described the opposing component of ion conductive heat with **9.2% normalized error**. A coefficient extracted from FAFT’s weights gave 13.3%. Neither result predicts the small net heat residual or beats persistence for the following 20 µs block. Test whether a closure can predict the fast particle flux rather than taking it as known.

### Fluctuation amplitudes carry predictive information outward

Adding local fluctuation amplitudes to local means and gradients reduced [20 µs separatrix ion-flux MSE](results/E9/README.md) by **9.5% for a small transformer, 5.1% for ridge**. Across six frozen radius–delay pairs, adding separatrix amplitudes to an outer ring’s own history reduced [outer forecast MSE](results/E9/outward/README.md) by **12.6% and 6.2%** respectively. Adding signed separatrix flux afterward gave just 0.4% and 0.2%.

Distant radii did not consistently improve separatrix forecasts. Predictive dependence is not causality: local propagation, hidden local variables and shared forcing can all produce delayed correlations. E9 and E10 use ion diagnostics; do not silently substitute E5’s electron flux or change the averaging window.

### The network gives us hypotheses we can test

[Axial-T interventions](results/E10/README.md) identified potential-gradient detectors, density motion consistent with E×B drift, and three temporal attention heads carrying 72% of a particular previous-frame correction. That is a causal result about the network, not the plasma. Replicate across seeds and architectures, then ask Gkeyll whether the predicted physical response exists.

## Where to invest

| Priority | Direction | Scientific upside | Confidence in near-term progress |
|---|---|---|---|
| 1 | Physically reliable accelerated simulation | Very high | Medium–high |
| 2 | Predicting transport changes under shaping | Very high | Medium |
| 3 | [E10-SEP · Explaining the low-mode triangularity signal](results/E10/sep/README.md) | Very high | Medium–high |
| 4 | An autonomous reduced transport closure | Exceptional | Low–medium |
| 5 | Scaling model size alone | Moderate | High for short forecasts only |

Proposed allocation of research effort: **40%** physical reliability and autonomous simulation, **30%** triangularity and surface-integrated transport, **20%** controlled Gkeyll interventions and closure discovery, **10%** scaling and engineering. These are priorities, not spending commitments.

## Research plan

### Phase I · Build a physically reliable neural simulator · next 2–3 weeks

**Start with the existing trajectories.** For the five long-XL reversals and matched successes, find the earliest divergence in fluctuation amplitudes, alignment, mode growth, saturation and particle and heat budgets. Compare at common ages and at archive end. Then start the *same* checkpoint from progressively later observed histories. If delay rescues transport, identify when. If warm rollouts also decay at matched duration, investigate sustained dynamics rather than startup alone.

**Scale against the relative L2 XXL 1.6M reference.** Match normalization, sampler, batch and evaluation support. Change one factor at a time and account for extra compute. Replicate the reference and promising variants with independent seeds to separate seed sensitivity from physical variability. Report every run, missing window, drift flag and failed trajectory. Check the full power and grid screens, continuous correction, phase alignment, signed transport, heat, profile errors and response to shaping alongside forecast MSE.

**Deferred unless scale-up falls short:** the following objective changes are hypotheses, not planned fits.

1. **Admissibility.** Compare the existing unconstrained output, a differentiable squared correction penalty and an output parameterization satisfying, for each species,

   $$M_0>0,\qquad M_{2\perp}>0,\qquad M_0M_{2\parallel}>M_1^2.$$

   Keep the loss in native moment space. Quantify the cost of constraining a model whose archived targets themselves include violations. No post-hoc clipping, low-density masking or altered thresholds. Check whether a model satisfies the inequalities by suppressing turbulence.

2. **Autonomous statistics.** Retain one-step prediction as the control. On short differentiable free rollouts, compare fluctuation growth, spectral power and signed flux statistics rather than demanding exact late-time eddy positions. A candidate objective is

   $$\mathcal L=\mathcal L_{\rm forecast}+\lambda_p\mathcal L_{\rm power}+\lambda_f\mathcal L_{\rm flux}+\lambda_a\mathcal L_{\rm admissibility}.$$

   Define supports, units, weights and ablations before scoring. Use training-only windows and scales. Keep future truth out of the model inputs. This tests a different hypothesis from the earlier direct multistep MSE runs.

**Decision:** advance only if the candidate preserves relative L2’s forecast quality and the MSE benchmark’s cold transport quality under preregistered tolerances, passes the frozen warm screen across all 16 validation runs and 21 power checks, and sustains physically valid cold rollouts. If positivity improves while transport collapses, reject the change. Do not select a simulator by reset MSE alone.

### Phase II · Blind generalization and acceleration · following 3–6 weeks, conditional on Phase I

- **E6 · New shapes.** Freeze candidates, seeds, baselines, diagnostics and failure handling. On all 16 unseen-geometry cases, report short forecasts, warm and cold physics, fluctuation intensity, skewness, signed transport, temperature profiles and the ion-temperature hole. Test positive-minus-negative triangularity contrasts at matched elongation, absolute triangularity and power. Report sign, magnitude, uncertainty and performance against no change. Simulations, not frames, are the units of comparison.
- **E7 · Power jump.** Independently preregister the lower-power experiment. Train from scratch on the 154 available assigned runs below 5 MW, select on the unchanged 16 at 1 MW and test on 16 at 5 MW. Separate 12 familiar shapes from four new ones. Do not use all-power results, models, scales or thresholds to choose E7 settings. **Freeze both E6 and E7 protocols before opening either test.**
- **E8 · The 100× test.** Match hardware, physical duration, resolution, fields, output cadence and diagnostics. Count loading, encoding, initialization, spin-up, rollout, decoding and writes. Report warm, solver-assisted and cold costs separately, wall time versus GPU-hours, and the number of new runs needed to amortize preprocessing and training. Only a physically faithful cold start at **≤1% of matched Gkeyll compute** establishes end-to-end 100× acceleration. Otherwise report throughput only.

### Phase III · Identify the mechanism · start alongside Phase I

**E10-SEP · [After the phase control](results/E10/sep/phase/README.md).** Clarify the intended shift with the authors. Repeat the test from independent kinetic states and distinguish the prompt response from the equilibrated result. The [full-turn comparison](results/E10/sep/CONTROL.md) also changes shear; treat it separately. Then vary sector width at fixed spatial resolution and compare matched physical wavelengths, not just bin numbers. Check radial and parallel resolution, timestep and the closed-to-open boundary treatment. A sign change at the same grid location can reflect the model's change of boundary conditions. Check particle and energy inventories, sources, limiter and radial losses independently; native ion thermal diagnostics near the limiter can be dominated by a single nonphysical cell. These controls need separate authorization.

**Decision:** keep measuring the even–odd preference and triangularity crossover separately. The original odd-mode coherence preference is not necessary for the observed short-window regional signs in this pair. It remains possible that the original connection helped establish those signs before the restart. Freeze the predicted sign, size, delay and range of validity before further interventions.

**E11 · Challenge the prediction in Gkeyll.** Fork identical turbulent kinetic states alongside unchanged restart controls. Design physically consistent perturbations with matched amplitude or energy:

- Low versus high binormal modes, separating amplitude from density–velocity alignment.
- Ion anisotropy at fixed density, flow and thermal energy.
- Equal-energy pulses at different radii, recording adaptive source feedback.

Measure the response’s sign, amplitude, delay and spatial extent. Repeat across independent states and compare against numerical restart variability. Reject rules that miss their preregistered predictions. Use fresh Gkeyll runs for hypotheses informed by E6 or E7. Where diagnostics overlap, compare surviving predictions with TCV discharges **#65125 and #65130**.

### Phase IV · Build a reduced transport model that runs without the neural simulator

The long-term goal is to identify the smallest evolving state that predicts transport. Start with mean radial profiles, directional temperatures, a few turbulence amplitudes and density–velocity alignment. Test local dynamics first, then finite memory and finally radial coupling. A candidate form is

$$
\Gamma(r,t)=\Gamma_{\rm local}(Z(r,t))+
\int dr'\int_0^\tau K(r,r',s)\,Z(r',t-s)\,ds.
$$

Here $Z$ is the reduced state and $K$ a candidate response kernel. Do not assume the nonlocal term exists. Compare against richer local state, local memory and local propagation at matched information and compute. Require any remote contribution to improve independent forecasts and predict controlled perturbation responses.

**Decisive test:** evolve the reduced state inside a conservative solver without resets, new turbulence observations or contemporaneous true fluxes. Preserve profiles, balances, signed heat and particle transport, bursts and shaping responses over independent runs. If a local model suffices, that is a useful result. If not, identify which radii and delays matter and where the closure fails.

## Publication opportunities

| Working title | Claim to earn | Evidence still needed |
|---|---|---|
| Neural operators for autonomous gyrokinetic turbulence | An operator sustains realistic edge transport from initialization at much lower cost. | Physical reliability, independent seeds, blind generalization and matched timing. |
| [E10-SEP · Radial scales of triangularity-dependent turbulent transport](results/E10/sep/README.md) | The regional signs survived a phase change that reversed the mean odd-mode coherence preference in one short test. | Independent starts, equilibration, intended connection, sector width, resolution and timestep. |
| Learning a reduced dynamical closure for turbulent transport | A small evolving state predicts transport beyond conventional gradients. | Autonomous conservative evolution and falsifiable intervention predictions. |

Work with Antoine C. D. Hoffmann on interpretation, numerical controls, experimental comparisons and publication. Respect the [dataset’s](https://doi.org/10.5281/zenodo.20146930) scientific, non-commercial terms. Obtain approval and include Hoffmann as co-author as required for publications, presentations and derivative work. Cite [Hoffmann et al., Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff). Keep restricted fields and predictions private.

**The next decision is what to model, not how large to make the network.** Use the neural operator to propose which variables control transport, Gkeyll to test them, and a reduced solver to demonstrate that they suffice.
