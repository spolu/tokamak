# E5 · XL context length × startup sampling

**Launched 26 December 2026 at 16:11 CET.** Does more exposure to startup help an autonomous forecast develop and sustain turbulence? Does a longer history help after the observed initial frame leaves the context? Four independent fits from scratch on the same node. [Training source](https://github.com/spolu/tokamak/commit/5507d3e42705330446df91607d824f517169da50) · [Paired forecast reducer](compare.py)

[![Four XL forecast histories and train versus validation monitors](progress.png)](progress.png)

[Scores](progress.csv) · [Paired changes and wins](matched.csv). Lines show fixed monitors. Dots mark full validation. The lower panels compare training and validation reset MSE on fixed windows, not the relative L2 optimization objective.

## 26 December · 21:24 CET · fixed monitors

**No consistent winner yet.** On the same 256 validation origins, C8 had higher +8 µs MSE than C4 at 640k targets but lower MSE at 720k: 2.71% lower with default sampling (7/16 runs improve) and 13.88% lower with startup sampling (11/16). C8 used 1.59× the optimizer time.

| Fixed monitor at 720k | Reset | Four-step | +8 µs | Optimizer GPU-hours |
|---|---:|---:|---:|---:|
| C4 default | .005328 | .018908 | .037851 | 5.796 |
| C4 startup | .005368 | .020158 | .041662 | 5.820 |
| C8 default | **.005075** | .018085 | .036826 | 9.227 |
| C8 startup | .005220 | **.017809** | **.035878** | 9.239 |

At 1.2M targets, C4 default leads C4 startup on the fixed monitor: .004229 vs .004361 reset, .025055 vs .026669 at +8 µs. The +8 µs sampling effect changed sign at each of the last three checkpoints. Full C4 validation at 1.2M and C8 validation at 800k are pending in this snapshot.

## Second C4 validation

**At 800k targets, startup sampling lowers C4 +8 µs MSE by 14.12%** (11/16 simulations improve), reversing a 6.16% penalty at 400k. Four-step MSE falls 9.86%, while reset MSE rises 0.90%. C8 has not reached this evaluation.

| Full validation at 800k | Reset | Four-step | +8 µs | Optimizer GPU-hours |
|---|---:|---:|---:|---:|
| C4 default | **.004722** | .017909 | .036630 | 6.440 |
| C4 startup | .004764 | **.016143** | **.031457** | 6.468 |

- At +8 µs, the decrease is larger for κ=1.2, |δ|=0.15 (18.74%, 7/8 improve) than for κ=1.8, |δ|=0.60 (6.86%, 4/8). The two geometry parameters vary together.
- The first electron parallel velocity moment (`elc_M1`) accounts for 87.46% of the net +8 µs decrease: its standardized MSE falls from .264092 to .223371. The other eight fields together improve 8.91%, though both density errors rise slightly. Shares use differences of field MSEs averaged equally across simulations.
- The C4 startup advantage at +8 µs persists on the 880k and 960k fixed monitors (11.11% and 13.33%). At the 640k monitor, C8 trails C4 by 25.25% under default sampling and 27.22% under startup sampling. Wait for matched full validation before judging the context change.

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

[Configuration](../../../e1/xl_start.py) · [Sampler](../../../e1/forecast/startup.py) · [Replay](../../../e1/freerun/e5_replay.py) · [Tests](../../../e1/tests/test_xl_start.py)
