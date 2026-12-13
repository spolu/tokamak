# M · Maximal neural models for MAST

**Proposal only. No run scheduled.** The [pause](NEXT_EXPERIMENTS.md) stands. M-1 would ask whether learning to reconstruct the present makes a recurrent model better at predicting the next 50 ms. First match Wide24's parameter budget. Scale the same architecture toward XL48 only if the smaller comparison works.

## What to beat

Mean validation NRMSE ↓, **seeds 17–21 only**, 1,257 report shots and 12,570 windows. These are averages of the archived individual fits, not the ten-seed means in the paper. No M model has been fitted.

| Frozen model | Parameters | Past-only | Replay |
|---|---:|---:|---:|
| Local | 103,058 | 0.45957 | 0.44462 |
| FNO12 | 106,386 | 0.44820 | 0.43446 |
| Wide24 | 808,210 | **0.44352** | **0.42973** |
| XL48 | 25,441,810 | not run | **0.42654** |

[Past-only results](artifacts/followup/03-past-only.md) · [Original campaign](report/mast-forecasting.pdf). XL48's ten-seed replay mean was 0.42617. Beating the five-seed XL48 score with a smaller model would be interesting, but extra history, magnetic sensors and supervision all change the problem. The architecture comparison below uses an **equal-information** control. No comparison of past-only M against replay XL48 will be called a matched win.

## Architecture: recurrent state estimator plus a conservative rollout

At each 5 ms tick, distinguish **what the model predicted before the measurement** from **what it believes after assimilating it**. During the history, assimilate only the observations that survived masking. During the forecast, propagate the state without any observations. Carry a spatial memory and a global memory, not just the previous predicted temperature and density.

1. **Inputs.** Ten released Thomson frames at −45,…,0 ms relative to the archived input profile: 120 channels each of electron temperature and density, position, value masks and time since last observation. Reset at the start of each window. Left-pad missing frames; never discard an origin. Only 8,646 of 12,570 reporting windows have both signals somewhere in all ten frames. Retain the 10,177 observed-origin sensitivity too.
2. **Magnetic observations.** For each historical frame, summarize the trailing 5 ms of flux loops, poloidal field probes, saddle voltages, measured coil and solenoid currents and measured plasma current. Start from the [pinned TokaMark 1-3 signal list](https://github.com/UKAEA-IBM-STFC-Fusion-FMs/tokamark/blob/807b6be7733d3a1653bfb76a3b592f7c8372ab15/src/tokamark/tasks_configs/group_1_reconstruction/task_1-3.yaml), not its split or scores. Use a shared causal temporal encoder with sensor identity, sample time, mask and acquisition age; pool by sensor family. No centered filters or interpolation from later samples. Verify channel identity, units, clock offsets and missingness before training. Missing families receive an empty token. These are additional historical measurements, not future controls.
3. **Memory.** Lift the profiles pointwise. Alternate a per-position gated recurrent unit (GRU) with four residual Fourier blocks on a uniform 120-point latent major-radius grid, 12 complex modes, eight reflected cells at each edge, pointwise path and two-layer feed-forward expansion by two. A second GRU pools the spatial state and magnetic observations and broadcasts a global context. Use the same transition weights for history and forecast. Feed predicted profiles and an explicit no-observation flag back during the ten free steps. No hidden state shared across windows. Use 12 modes throughout the scaling sweep: extra modes at fixed width previously hurt.
4. **Magnetic readout.** From the assimilated global state reconstruct the poloidal flux field ψ(R,Z) on the audited 65×65 grid, magnetic axis and last closed flux surface (LCFS). Start with a low-frequency 16×16 cosine expansion of the field plus a signed axis-to-boundary flux span and axis coordinates. Check the representation error against the actual grids before fixing the resolution. Use the axis as the flux reference; score the span separately so a normalized shape cannot hide scale error. Predict the LCFS as the closed contour around the axis, not as 65×65 independent inside/outside decisions. Compare with held-out EFIT maps, not with an independent measurement of truth. **EFIT is a target only**, including during training. Never use EFIT values, coverage flags, a true chord-to-flux map or its future revisions to route the forecast.
   **Magnetic physics by construction.** In the audited Wb/rad convention, derive the axisymmetric poloidal field from one scalar: `B_R = −(∂ψ/∂Z)/R`, `B_Z = (∂ψ/∂R)/R`. With commuting discrete derivatives, the cylindrical divergence cancels in the interior. Score field gradients and contour placement as well as flux values. Do not equate this to a full vector magnetic reconstruction or impose a Grad–Shafranov residual with electron pressure substituted for total pressure.

5. **Shared shells.** Use the model's reconstructed flux at the origin to map the Thomson chord to 64 cells in square-root normalized flux. Pool inboard and outboard tokens on the same closed surface into one shell state. Retain branch identity and a regularized, opposite-sign observation residual about the common state. The [energy audit](artifacts/next/05-energy-balance.md) found 19.6% median pressure disagreement on overlapping branches. Do not equate noisy measurements or pool across the separatrix. Use the nominal diagnostic heights only where verified. Freeze the predicted geometry during the first 50 ms rollout. This is an approximation, not a moving-surface transport model.
6. **Inventory update.** For verified units and usable predicted geometry, compute positive shell volumes by integrating 2πR dR dZ. Evolve electron count N and electron thermal energy E. Each face has one signed particle rate and one total electron energy rate, shared with the opposite sign by its neighbors. The neural network predicts those rates conditioned on the recurrent state. For X in {N,E}:

   `Xᵢ(next) = Xᵢ + Δt × (Fᵢ₋½ − Fᵢ₊½ + Sᵢ)`, with Δt = 0.005 s.

   Recover `nₑ = N/V`, `Tₑ[eV] = 2E/(3eN)` and `pₑ = 2E/(3V)`. Enforce zero through-axis flow, an explicit outer loss, and conservative outflow limiting, not cellwise clipping. Parameterize unresolved gains and losses with nonnegative amplitudes on three smooth, volume-normalized radial shapes per inventory, not arbitrary per-cell corrections. Log integrated sources, losses, limiter activity and balance error. Internal transport cancels exactly; **electron energy is not a closed system**. Neither beam injection nor I×V is an absorbed electron heat label. These effective rates are not identified physical fluxes.
7. **Native readout.** Project the advanced state back to the original channels. Outside the LCFS, for unverified units, or on an invalid predicted geometry, use the direct native profile-change head. Train that head on all windows. Require a closed, nonfolded predicted map and positive volumes; never use label availability as a switch. Detach the geometry used for routing so forecast gradients cannot move the boundary to avoid difficult channels. Report fallback coverage, including per branch, and errors on all windows. A rarely used shell path is not a successful physics result.

## Two learning objectives

**Forecast** the next ten native profiles without teacher forcing. Average the two training-standardized masked MSEs, weighting leads equally. In the shell arm use 90% final-output loss and 10% direct-head loss to keep the fallback trained. **Reconstruct** both the withheld history observations and the magnetic state at each historical frame. Compute each loss over valid support within its own family before combining: a large 2-D map must not overwhelm the profiles. Proposed starting loss:

`L = L_forecast + 0.25 L_evicted + 0.25 L_equilibrium`

Use equal weights for temperature, density and magnetic sensor families within the eviction objective. For equilibrium use 50% flux-map error, 25% spatial-gradient error and 25% axis/span/LCFS landmark error, standardized using training data. Skip unsupported terms without dropping the forecast example. Use a differentiable contour surrogate during training (e.g. predicted normalized flux at true boundary points should equal one); true boundary coordinates are loss-only. Select checkpoints by clean profile NRMSE, not the weighted training loss. Report both objectives separately.

**Random eviction.** Each training window is clean with probability ½. Otherwise choose uniformly between hiding 25% of observed points, a contiguous 12–24-channel band or a magnetic sensor group, and one complete historical frame (including possible eviction of the newest). Hide paired Thomson values together for point masks. Remove values and availability *before* imputation, time-since-last-observation calculation, pooling, coordinate projection or any skip connection. Never score naturally missing data as known. Predict each evicted sample using only its corrupted prefix, not later history. Redraw deterministically by seed, epoch and window; share masks across ablations. Evaluate clean forecasts and a separate frozen corruption panel. Never corrupt the forecast targets.

## M-1 · Is state estimation worth it at ~0.81M parameters?

**Actuator ablation.** Vary the four established traces together: current target, line-density target, recorded neutral-beam power and gas injection. Split at the original actuator cut, not the nearest Thomson tick. Retrain for each contract, masking both values and availability. Historical magnetic measurements stay fixed. No arm sees future magnetic measurements. Encode the historical profiles and reconstruct the state *before* supplying the actuator context to the rollout. At rollout step k, supply the matching 20-sample actuator block as in the original model, never subsequent blocks. Prior blocks can influence later predictions through the carried state.

| Code | Pre-cut trace (up to 5 ms) | At/after-cut trace (50 ms) | Interpretation |
|---|---|---|---|
| Ø | no | no | No task-3-1 actuator traces; still has historical sensors |
| P | yes | no | Past-only reference, as in 03 |
| F | no | yes | Future-only replay; removes the explicit past segment |
| PF | yes | yes | Full archived replay, as in the original campaign |

The full model's four fits per seed estimate **PF − P** (future records given past), **P − Ø** (past alone), **PF − F** (past given future) and **(PF − P) − (F − Ø)** (interaction). The gas counter and correlated sensors can encode earlier events. This tests access to recorded traces, not physical interventions. Even P is not a live forecast: in 3,897 report windows the first target precedes the actuator cut. Report that subset separately.

| Arm | Controlled change | Contracts |
|---|---|---|
| M-1H | Equal-input, nonrecurrent history encoder: concatenate ten time slots per channel and magnetic family, project once; autoregress profiles with no carried hidden state. Forecast loss only. | P, PF |
| M-1R | Replace static history encoding with the recurrent estimator. Direct profile head, forecast loss only. | P |
| M-1D | R plus identical random eviction, still forecast loss only. Isolates augmentation. | P |
| M-1J | D plus reconstruction of evicted samples and magnetic equilibrium. Direct profile head. | P |
| M-1S | J plus same-surface pooling and the conservative shell update with direct fallback. | Ø, P, F, PF |

**Nine configurations × five matched seeds = 45 proposed fits.** Match total stored parameters within 5% of Wide24 where practical; also count active parameters and disclose any mismatch. Report compute separately. This is a staged attribution test, not a claim that the effects add independently. No need to cross every architecture with every actuator contract.

- **Primary:** S − H under P. Same data at inference, different architecture and supervision. R − H, D − R, J − D and S − J locate the gain or cost. Compare S − H under PF as well. If S loses to J, keep the direct joint predictor as the alternative; do not relabel the primary comparison.
- **Operational benchmark:** S versus archived Wide24 within P and PF, and S versus XL48 under PF. Also report whether the S − H contrast changes from P to PF. These are paired across matching seeds and shots; archive comparisons include the value of extra inputs.
- **Reconstruction:** compare flux against a training-mean map and a regularized linear estimate from the same historical sensors. Report normalized flux error, axis and boundary distances in cm, valid closed-contour rate and shell fallback fraction. Count invalid contours as failures, not exclusions from the denominator. Compare evicted-point errors against last-observed and spatial interpolation baselines. No historical EFIT persistence input.
- **Protocol:** retain 5,641 training, 100 selection and 1,257 report shots; seeds 17–21; identical batch order, effective batch 256, AdamW, 0.001 learning rate, gradient cap 1, 50 epochs maximum and patience 8. Fit every transform on training data only. Keep the 2,004 official test shots sealed. Average seed errors within shot, then bootstrap paired whole shots 10,000 times; report 95% intervals, seed SD, wins and failures. Also score by lead, jointly measured changes, missing histories, and the 72 sustained starts (peak MAE, misses, false alarms, conditional timing). No claim that better forecasts identify transport.
- **Decision:** look for a negative paired interval for S − H under P and improvement on ≥4/5 seeds. Require magnetic reconstruction to beat the linear control on held-out shots before attributing a gain to a useful magnetic estimate. Call the physics comparison inconclusive if fewer than half of all report windows use the shell path on at least half the native channels. No picking a best seed, slice or timing threshold.

## Before any run, then scaling

First audit the minimal sensor and equilibrium fields on training shots only. Verify timing, support, flux conventions and label quality; test how well the finite basis can represent geometry. Reuse the [09 projection checks](artifacts/next/09-flux-coordinates.md), now on **predicted** maps. Reject future-value and mask leakage with perturbation tests. Check closed and open manufactured balances to 10⁻¹⁰ in float64, signs, positivity, gradients and source accounting. If the geometry path cannot pass, stop at J and document the failure rather than substituting true geometry.

| Proposed scale | Starting width | Target parameters | Reference |
|---|---:|---:|---|
| M-XS | 26 | 0.106M | FNO12 |
| M-S | 48 | 0.32M | Low-capacity slope |
| **M-Base (M-1)** | **78** | **0.81M** | **Wide24** |
| M-L | 156 | 3.2M | Intermediate |
| M-XL | 312 | 12.8M | Intermediate |
| M-XXL | 444 | 25.44M | XL48 |

Widths are starting estimates, **not measured counts**. Four spectral blocks and two GRUs contribute roughly 128 × width² weights before stems, readouts and biases. Adjust width by actual parameter count before fitting, not by scores. Hold depth, mode count, input length and objectives fixed. A later **M-2** would scale one preselected design, reuse its M-1 point, and show both validation error versus parameters and versus measured H100 time. Keep P and PF as separate scaling curves if resources allow; PF gives the direct XL48 replay comparison. A same-size past-only XL48 control would need new training. Ø and F are diagnostic arms at M-1 size, not required at every scale.

The 45 M-1 fits are a design, not an admission estimate. After explicit approval, profile every arm with five warmups, 100 synchronized updates, validation, initialized checkpoint I/O and peak memory. Keep the two-hour fit and 12-hour stage caps. If the matrix does not fit, propose a smaller matched design before training; never remove arms after seeing scores. Do not assume the largest recurrent model is affordable because XL48 fit.
