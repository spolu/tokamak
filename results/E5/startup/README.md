# E5 · XL context length × startup sampling

**Launched 26 December 2026 at 16:11 CET.** Does more exposure to startup help an autonomous forecast develop and sustain turbulence? Does a longer history help after the observed initial frame leaves the context? Four independent fits from scratch on the same node. [Training source](https://github.com/spolu/tokamak/commit/5507d3e42705330446df91607d824f517169da50) · [Paired forecast reducer](compare.py)

[![Four XL forecast histories and train versus validation monitors](progress.png)](progress.png)

[Scores](progress.csv) · [Paired changes and wins](matched.csv). Lines show fixed monitors. Dots mark full validation. The lower panels compare training and validation reset MSE on fixed windows, not the relative L2 optimization objective.

## 27 December · C4 complete, C8 training

**Startup sampling recovered cold particle transport for all eight κ=1.2 simulations, but not for κ=1.8.** At κ=1.2 the final turbulent particle flux at the separatrix went from less than 0.23% of Gkeyll in absolute magnitude to 86–113% of Gkeyll. This does not establish physical fidelity. Ion heat flux remained inaccurate, and neither fit passed the grid screen in any full cold or warm trajectory.

[![C4 flux across 16 validation simulations](c4/flux.png)](c4/README.md)

[Cold and warm results](c4/README.md) · [Why κ=1.8 differs](c4/README.md#why-do-the-18-cases-differ) · [XXL and Deep XXL flux graphs](xxl/README.md) · [Per-run flux](c4/separatrix.csv) · [Validity](c4/summary.csv)

### Final C4 forecasts · 3.2M targets

Both C4 fits reached 400,000 updates. Their minimum full reset scores occurred at the terminal checkpoints, which also gave the lowest four-step and +8 µs MSE for each fit. Both replayed all 16 cold and 16 warm trajectories without numerical stops.

| Fit | Training reset | Validation reset | Four-step | +8 µs | Optimizer GPU-hours |
|---|---:|---:|---:|---:|---:|
| C4 default | .002342 | **.002612** | .006911 | .012886 | 25.811 |
| C4 startup | .002343 | .002656 | **.006846** | **.012559** | 25.894 |

Default sampling gave lower validation reset MSE at all eight full evaluations. At the endpoint, reweighting increased reset error by 1.69% but lowered +8 µs error by 2.53%, with wins on only 8/16 runs. The large change in cold transport is not apparent from short forecasts alone.

### 12:59 CET · fixed monitors at 2.96M targets

Both C8 fits reached their best fixed validation scores so far on all three metrics. At matching exposure, C8 lowered +8 µs MSE by 1.86% with default sampling (10/16 runs improved) and 1.52% with startup sampling (6/16), using about 59% more optimizer GPU-hours. Within C8, reweighting raised +8 µs MSE by 3.50% and improved only 2/16 runs. These are 256 fixed validation origins, not final scores or autonomous forecasts.

| Fit | Reset | Four-step | +8 µs | Optimizer GPU-hours |
|---|---:|---:|---:|---:|
| C4 default | .002777 | .006803 | .012581 | 23.874 |
| C4 startup | .002843 | .006981 | .012976 | 23.950 |
| C8 default | **.002748** | **.006666** | **.012347** | 37.938 |
| C8 startup | .002790 | .006853 | .012779 | 37.972 |

### Latest four-way full validation · 2.8M targets

**C8 default leads all three metrics at equal exposure.** With default sampling, eight frames instead of four lowered reset MSE by 1.59% (16/16 runs improved) and +8 µs MSE by 5.80% (10/16). With startup sampling, the reduction at +8 µs was 3.60% (14/16). Both C8 fits used about 59% more optimizer GPU-hours than their C4 counterparts.

| Fit | Reset | Four-step | +8 µs | Optimizer GPU-hours |
|---|---:|---:|---:|---:|
| C4 default | .002699 | .007041 | .012931 | 22.582 |
| C4 startup | .002751 | .007196 | .013173 | 22.656 |
| C8 default | **.002656** | **.006763** | **.012181** | 35.890 |
| C8 startup | .002723 | .007017 | .012699 | 35.925 |

Both C8 fits improved at +8 µs on all 16 runs from 2.4M to 2.8M. Default improved more (23.98% vs 16.00%). Reweighting now raises C8 reset MSE by 2.51% and +8 µs MSE by 4.25%. It wins at +8 µs on just two runs.

The apparent C8 startup advantage at 5 MW reversed. At 2.4M, reweighting lowered mean +8 µs error there by 13.95%. At 2.8M, it raised error by 6.79%, with all four simulations worse. These are short forecasts on four validation cases per power, not a measure of autonomous heating or an independent power scan.

| Power | C8 default +8 µs | C8 startup +8 µs | Change in mean | Startup wins |
|---|---:|---:|---:|---:|
| 0.1 MW | .007351 | .007513 | +2.21% | 0/4 |
| 0.5 MW | .009173 | .009185 | +0.13% | 2/4 |
| 1 MW | .011034 | .011493 | +4.16% | 0/4 |
| 5 MW | .021168 | .022605 | +6.79% | 0/4 |

### How the comparisons change over training

Full-validation +8 µs MSE change at equal target counts. Negative favors the change named in the column. Parentheses count improvements among 16 paired simulations. Successive checkpoints are not independent replications.

| Targets | C4 → C8, default | C4 → C8, startup | Default → startup, C4 | Default → startup, C8 |
|---|---:|---:|---:|---:|
| 400k | −6.14% (10) | −16.42% (14) | +6.16% (6) | −5.47% (8) |
| 800k | −14.26% (13) | −7.62% (11) | −14.12% (11) | −7.48% (12) |
| 1.2M | −7.35% (15) | +10.36% (4) | +7.06% (4) | +27.53% (0) |
| 1.6M | −18.78% (16) | −3.75% (6) | +30.20% (0) | +54.29% (0) |
| 2.0M | +1.17% (11) | +7.59% (3) | −3.08% (12) | +3.06% (3) |
| 2.4M | +5.76% (7) | −2.04% (8) | +1.86% (3) | −5.66% (5) |
| 2.8M | −5.80% (10) | −3.60% (14) | +1.87% (4) | +4.25% (2) |
| 3.2M | — | — | −2.53% (8) | — |

### Comparable compute · full validation

C4 at 3.2M used less than 1% more optimizer GPU-hours than C8 at 2M. C4 had **28.93% lower +8 µs MSE with default sampling** and **32.79% lower with startup sampling**. All 16 validation runs favored C4 on reset, four-step and +8 µs under each sampler. This is a comparison at similar compute, not at equal exposure or at the same point in the learning-rate schedule.

[![Validation MSE by exposure and optimizer GPU-hours](compute.png)](compute.png)

<details>
<summary>Earlier validations and fixed-monitor comparisons</summary>

## 27 December · 02:41 CET · C4 at 75% of budget

**Default sampling has lower reset MSE at all six full C4 evaluations so far.** Its +8 µs advantage is less consistent: it leads at four of six checkpoints. At 2.4M targets, reweighting increases reset MSE by 1.77% and +8 µs MSE by 1.86%. Default wins 13/16 runs at +8 µs. Both models improved from 2M, reducing +8 µs error by 15.46% (default) and 11.15% (startup).

| Full validation at 2.4M | Reset | Four-step | +8 µs | Optimizer GPU-hours |
|---|---:|---:|---:|---:|
| C4 default | **.002877** | **.008020** | **.015150** | 19.355 |
| C4 startup | .002928 | .008179 | .015432 | 19.418 |

### Exposure vs compute · fixed monitors only

**C4 leads at nearly equal compute.** At 19.35–19.51 optimizer GPU-hours per fit, C4 processed 2.4M targets versus 1.52M for C8. On the same 256 fixed validation origins, C4 had lower +8 µs MSE in all 16 runs under both samplers: 28.19% lower with default sampling and 30.82% lower with startup sampling.

| Fixed monitors | Targets | GPU-hours | Reset | +8 µs |
|---|---:|---:|---:|---:|
| C4 default | 2.40M | 19.355 | .003030 | .015453 |
| C8 default | 1.52M | 19.488 | .003734 | .021520 |
| C4 startup | 2.40M | 19.418 | .003090 | .015923 |
| C8 startup | 1.52M | 19.514 | .003899 | .023016 |

At **equal exposure** (1.52M targets), C8 reduced +8 µs monitor error by 6.38% with default sampling but increased it by 6.38% with startup sampling. These are measured checkpoints, not interpolated estimates. GPU-hours exclude staging and evaluation; the four fits share one node.

## C4 full validation at 2M targets

**The 1.6M startup penalty did not persist.** At 2M targets, C4 startup has 3.08% lower +8 µs MSE than C4 default (12/16 wins) but 0.77% higher reset MSE (7/16 wins). Both fits improve on their own 1.6M checkpoints in all 16 simulations at +8 µs: 23.45% lower aggregate error for default and 43.02% lower for startup.

| Full validation at 2M | Reset | Four-step | +8 µs | Optimizer GPU-hours |
|---|---:|---:|---:|---:|
| C4 default | **.003210** | .009454 | .017921 | 16.126 |
| C4 startup | .003235 | **.009256** | **.017369** | 16.180 |

- **Similar compute, different exposure:** C4 at 2M used about 5% more optimizer GPU-hours than C8 at 1.2M. C4 had 22.93% lower +8 µs MSE with default sampling and 41.43% lower with startup sampling. All 16 simulations favored C4 in each comparison. These are full evaluations.
- **Fixed monitors:** at 1.36M, C8 led C4 by only 0.81% at +8 µs with default sampling and 1.77% with startup sampling. The newer 2.08M C4 monitor again favors default over startup. Neither establishes the final ranking or cold-start performance.

## Full validation at 1.2M targets

**C8 default leads all three forecast metrics at equal exposure.** With default sampling, eight frames instead of four lower reset MSE by 2.34% (16/16 runs improve) and +8 µs MSE by 7.35% (15/16). This costs 59% more optimizer time. With startup sampling, the longer history lowers reset MSE by 1.04% but raises +8 µs MSE by 10.36%.

| Full validation at 1.2M | Reset | Four-step | +8 µs | Optimizer GPU-hours |
|---|---:|---:|---:|---:|
| C4 default | .004013 | .013041 | .025097 | 9.668 |
| C4 startup | .004155 | .013747 | .026870 | 9.705 |
| C8 default | **.003919** | **.012231** | **.023252** | 15.383 |
| C8 startup | .004111 | .014651 | .029654 | 15.405 |

**The C8 sampling result reversed.** Reweighting lowered +8 µs MSE by 7.48% at 800k, then raised it by 27.53% at 1.2M. C8 default now wins all 16 runs at every lead. From 800k to 1.2M, C8 default reduced +8 µs MSE by 25.97%, while C8 startup increased it by 2.05%. Neither evaluation measures autonomous startup or sustained transport.

### Similar compute · fixed monitors only

With **less than 1% difference in optimizer GPU-hours**, C4 processed 60% more targets. On the same 256 fixed validation origins its +8 µs MSE is lower by 20.11% with default sampling (15/16 wins) and 38.29% with startup sampling (16/16). This compares different update counts, not full validation or wall-clock time.

| Fit | Targets | GPU-hours | Reset | +8 µs |
|---|---:|---:|---:|---:|
| C4 default | 1.92M | 15.480 | .003380 | .018586 |
| C8 default | 1.20M | 15.383 | .004125 | .023266 |
| C4 startup | 1.92M | 15.533 | .003447 | .018180 |
| C8 startup | 1.20M | 15.405 | .004292 | .029460 |

## C4 halfway point

**C4 default beats startup sampling on all 16 validation simulations at 1.6M targets.** The gap grows with forecast length. On the same 12,096 four-step origins, startup MSE exceeds default by 3.77% at +2 µs, 7.35% at +4, 17.91% at +6 and 30.20% at +8. All 16 runs favor default at each lead. The reset column below uses the larger set of 12,144 origins.

| Full validation at 1.6M | Reset | Four-step | +8 µs | Optimizer GPU-hours |
|---|---:|---:|---:|---:|
| C4 default | **.003518** | **.011692** | **.023411** | 12.898 |
| C4 startup | .003651 | .014200 | .030482 | 12.942 |

- The +8 µs penalty is 18.92% for the eight κ=1.2 cases and 43.99% for the eight κ=1.8 cases. All nine field averages worsen. The first electron parallel velocity moment accounts for 77.56% of the net increase; the other eight fields together have 33.50% higher MSE.
- Compared with its own 1.2M checkpoint, C4 startup improves reset MSE by 12.11% but worsens +8 µs MSE by 13.44%. The latter is an aggregate: nine individual simulations still improve. The training objective and early-stop criterion do not target the fourth step.
- The 1.6M gap did not persist on the 256 fixed origins. At +8 µs, reweighting raised monitor MSE by 25.92% at 1.6M, lowered it by 14.18% and 19.64% at 1.68M and 1.76M, then raised it by 12.00% at 1.84M. At 1.92M the reweighted monitor is 2.18% lower. These are not new full evaluations.

## Four-way validation at 800k and C4 at 1.2M

**C8 startup has the lowest errors at 800k targets, but C4 default does better at comparable compute.** C4 default reached 1.2M targets in 9.67 optimizer GPU-hours, less than the 10.27 GPU-hours C8 startup needed for 800k. At those checkpoints C4 default has 13.63% lower +8 µs MSE and wins on 15/16 simulations. The runs have different update counts; no interpolation.

| Fit | Targets | Reset | Four-step | +8 µs | Optimizer GPU-hours |
|---|---:|---:|---:|---:|---:|
| C4 default | 800k | .004722 | .017909 | .036630 | 6.440 |
| C4 startup | 800k | .004764 | .016143 | .031457 | 6.468 |
| C8 default | 800k | .004710 | .016102 | .031408 | 10.253 |
| C8 startup | 800k | **.004647** | **.015030** | **.029058** | 10.268 |
| C4 default | 1.2M | **.004013** | **.013041** | **.025097** | 9.668 |
| C4 startup | 1.2M | .004155 | .013747 | .026870 | 9.705 |

- **Equal exposure:** at 800k, C8 startup reduces +8 µs MSE by 20.67% vs C4 default (12/16 wins). Holding sampling fixed, C8 reduces +8 µs MSE by 14.26% with default sampling (13/16) and 7.62% with startup sampling (11/16). C8 costs about 59% more per target.
- **Startup sampling:** at 800k it lowers +8 µs MSE by 14.12% for C4 and 7.48% for C8. The C8 gain differs by geometry: −16.82% at κ=1.2 and |δ|=0.15 (8/8 improve) but +9.02% at κ=1.8 and |δ|=0.60 (4/8 improve). The geometry parameters vary together.
- **Checkpoint sensitivity:** C4 startup changes +8 µs MSE by +6.16%, −14.12% and +7.06% at 400k, 800k and 1.2M, respectively. At 1.2M only 4/16 improve, and reset MSE rises in all 16. The first electron parallel velocity moment accounts for 87.46% of the net +8 µs improvement at 800k and 71.14% of the deterioration at 1.2M, using differences of field MSEs averaged equally across simulations.
- **Comparable compute within sampler:** C4 at 1.2M vs C8 at 800k uses 5–6% fewer optimizer GPU-hours. C4 reduces +8 µs MSE by 20.09% with default sampling (14/16 wins) and 7.53% with startup sampling (8/16). The comparison uses different exposures and the same validation origins.

## First full four-way comparison

**At 400k targets, C8 default has the lowest reset MSE. C8 startup has the lowest four-step and +8 µs MSE.** Each fit completed 50,000 updates (12.5% of budget). Full validation covers 12,144 reset and 12,096 four-step origins across the same 16 simulations.

| Full validation at 400k | Reset | Four-step | +8 µs | Optimizer GPU-hours |
|---|---:|---:|---:|---:|
| C4 default | .006225 | .023005 | .044999 | 3.215 |
| C4 startup | .006653 | .024385 | .047770 | 3.230 |
| C8 default | **.006086** | .021497 | .042236 | 5.125 |
| C8 startup | .006239 | **.020935** | **.039926** | 5.131 |

- **History:** C8 reduces +8 µs MSE by 6.14% with default sampling (10/16 runs improve) and 16.42% with startup sampling (14/16). This costs 1.59× the optimizer time at equal exposure.
- **Sampling:** reweighting raises reset MSE by 6.87% for C4 and 2.52% for C8. At +8 µs it hurts C4 (+6.16%) but helps C8 (−5.47%), with only 8/16 C8 runs improving. Combined, C8 startup beats C4 default by 11.27% at +8 µs.
- **The sampling result changes with the checkpoint.** On the same 256 fixed origins, C8 startup beats C8 default by 4.48% at +8 µs at 400k, then trails by 15.23% at 480k (.040789 vs .035398). These monitors are not full validation.
- **At similar compute**, the 640k C4 monitors (5.15–5.17 GPU-hours) have lower +8 µs MSE than the 400k C8 monitors (5.12–5.13 GPU-hours) under both samplers: .034514 vs .041517 default and .033401 vs .039657 startup. Different exposures; no interpolation.

Neither evaluation scores the padded startup period. Cold-start stability and transport remain untested.

</details>

All four 10k recovery files passed independent readback, optimizer clock checks and exact offline sampler replay to 20k.

## Design fixed before launch

| Fit | History | Sampling | Draws with padding | Draws containing frame zero |
|---|---:|---|---:|---:|
| `xl-c4-base` | 4 | Default | 12,002 | 16,089 |
| `xl-c4-boost` | 4 | Startup mixture | 43,532 | 58,149 |
| `xl-c8-base` | 8 | Default | 28,087 | 32,040 |
| `xl-c8-boost` | 8 | Startup mixture | 101,843 | 116,378 |

These counts come from a full **offline replay of the planned sampler**, not completed training. All four schedules visit all 180,783 eligible targets in 220 simulations. C8 extends the time span of real inputs from 6 to 14 µs at full context. It increases the number of examples containing G₀, not the number of different initial simulations. With C8, frames 1–7 require at least one null slot and targets 1–8 can see G₀. From target 9 onward the cold forecast sees only its own dynamic outputs. Preserve the prescribed geometry and controls at every step.

## Paired draws

Choose the simulation uniformly. The baseline uses the original [XL B8](../batch/README.md) sequence, uniform over targets 1 through the last native frame. In the mixture, each target independently keeps that original draw with probability 85%, draws uniformly from 1–100 with probability 10%, or draws uniformly from 1–20 with probability 5%. These windows overlap. No duplication of stored frames, rescaling of losses, or change to normalization.

| Target age | Default | Startup mixture |
|---|---:|---:|
| 2–40 µs | 80,395 (2.51%) | 291,564 (9.11%) |
| 42–200 µs | 320,216 (10.01%) | 529,321 (16.54%) |
| Later | 2,799,389 (87.48%) | 2,379,115 (74.35%) |

The second RNG draws tickets 0–1999 with seed sequence [17, 1]. Tickets below 1700 keep the draw. The next 200 give each of the first 100 targets two tickets; the last 100 give each of the first 20 five more. Both streams are checkpointed and checked at every recovery boundary against independent serial replay. The simulation IDs and their order match across all four fits. C4 and C8 see identical ordered targets within each sampler. Reweighting trades later exposure for more repetitions of early frames. It does not expose the optimizer to its own predictions.

## Concurrent preflight

All four pairs passed the same initialization, draw, parity, memory and exact next-update recovery checks on 8 × H100 SXM 80 GB. The worker verified 440,000,094,157 input bytes once for all four pairs. An independent controller checked the preflight records before authorizing production. No probe updates enter training.

| Fit | Targets/s | Eval frames/s | Timed peak GiB/rank | BF16 loss discrepancy | Gradient cosine | Max weight drift |
|---|---:|---:|---:|---:|---:|---:|
| C4 default | 68.95 | 163.37 | 6.92 | 0.00407% | 0.999985 | 0 |
| C4 startup | 69.14 | 164.41 | 6.92 | 0.00407% | 0.999985 | 0 |
| C8 default | 43.35 | 109.49 | 12.92 | 0.00125% | 0.999984 | 0 |
| C8 startup | 43.45 | 109.46 | 12.92 | 0.00125% | 0.999984 | 0 |

Throughput is per two-GPU group over 100 updates after eight warmups. The peak covers the timed probe after the separate FP32 parity check. These are engineering measurements, not forecast or stability results. At admission the slowest group projected 25.14 hours including safety allowance, with 34.52 hours remaining on the compute clock.

## Fixed controls and checks

- Six FAFT zero-shift blocks, width 544, 17 temporal heads, 28,049,704 parameters, identical seed-17 initialization. Nine standardized fields, training-only train220 scales, literal zeros **after** normalization for missing history. One-step spatial relative L2 per example per field. No rollout loss, clipping, masking or test access.
- Physical B8 per fit, four examples per GPU, two H100 SXMs per fit. One eight-GPU node, four concurrent pairs. No gradient accumulation. FP32 weights and objective, BF16 autocast, AdamW decay 0.01, 400,000 updates / 3.2M targets per fit, 8,000 warmup updates, peak 0.0003 × √2, cosine to 10% of peak. The earlier XL B8 used four GPUs per fit, so use the new C4 baseline for comparisons.
- Check every initial history through G₄ or G₈, real controls, global draws, FP32 vs BF16 parity, recovery readback, exact next-update replay, memory and timing on all four pairs before production. Discard probe updates. A failed gate does not authorize a smaller batch or a different context.
- Same 32-frame eligibility, reset and four-step evaluation, monitors and [early stopping](../PLAN.md). Recovery and fixed monitors every 10k updates, full validation every 50k, full training reset at termination. Report minimum full reset and actual terminal checkpoint, replay only the latter. Compare at common updates, separately report GPU-hours.
- Score the same 16 validation simulations. Start cold from G₀ only. Score the first 200 µs, common age 800–998 µs, final 200 µs and complete-trajectory validity. Warm: the preceding four or eight real frames, then 100 predictions without resets. Compare the same final timestamps. Use the corresponding observed history for held-input statistics. Keep the [ion-temperature hole](../../E3/hole/README.md), physical limits, 21 power checks, signed transport, scrape-off layer profiles, triangularity contrasts and missing support explicit.
- Track sustained outward separatrix flux, reversals, temperature drift, radial particle and heat errors and the matched 1 vs 0.1 MW ion-temperature difference at common ages. Compare boost minus baseline at each history and C8 minus C4 within each sampler. A lower short-term error alone does not establish improved physical stability. One seed, no independent replication.

## Terminal analysis · C4 available, four-way audit pending

The [endpoint reducer](endpoint.py) compares default and startup sampling within each history length. Across C4 and C8 it checks the observed G₀, reference clocks, geometry markers and scoring windows, but keeps separate four- and eight-frame warm baselines. It checks the held density and temperatures against the observed traces at all three diagnostic sites. Warm and cold forecasts use the actual terminal checkpoint, not an earlier minimum.

The heating table reports signed 1 minus 0.1 MW ion-temperature differences in eV for each geometry and site. It uses G₁, G₁–G₂₀, G₁–G₁₀₀ and four 100-frame windows from G₁₀₀ through G₄₉₉. These overlapping summaries exclude G₀ and leave a contrast blank if either case lacks a valid value. The [C4 readout](c4/README.md) uses the completed fits’ upload receipts. The four-way analysis will use the complete campaign ledger.

[Configuration](../../../e1/xl_start.py) · [Sampler](../../../e1/forecast/startup.py) · [Replay](../../../e1/freerun/e5_replay.py) · [Training tests](../../../e1/tests/test_xl_start.py) · [Endpoint tests](../../../e1/tests/test_xl_start_endpoint.py)
