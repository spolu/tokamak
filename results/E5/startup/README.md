# E5 · XL context length × startup sampling

**Launched 26 December 2026 at 16:11 CET.** Does more exposure to startup help an autonomous forecast develop and sustain turbulence? Does a longer history help after the observed initial frame leaves the context? Four independent fits from scratch on the same node. [Training source](https://github.com/spolu/tokamak/commit/5507d3e42705330446df91607d824f517169da50) · [Paired forecast reducer](compare.py)

[![Four XL forecast histories and train versus validation monitors](progress.png)](progress.png)

[Scores](progress.csv) · [Paired changes and wins](matched.csv). Lines show fixed monitors. Dots mark full validation once available. The lower panels compare training and validation reset MSE on fixed windows, not the relative L2 optimization objective.

## 26 December · 17:15 CET · first matched monitors

At **20,000 updates / 160,000 targets** (5% of the schedule), C8 reduces +8 µs MSE by **6.65%** with default sampling (11/16 runs) and **4.68%** with startup sampling (13/16). This costs about 1.59× the optimizer time at equal exposure. Reweighting increases reset error at both context lengths, with mixed effects at +8 µs.

| Fixed monitor at 160k | Training reset | Validation reset | Four-step | +8 µs |
|---|---:|---:|---:|---:|
| C4 default | .009738 | .010076 | .034865 | .067393 |
| C4 startup | .011238 | .011087 | .035830 | .066811 |
| C8 default | .009561 | **.009814** | **.032665** | **.062911** |
| C8 startup | .010513 | .010596 | .034414 | .063687 |

C4 has also reached the 240k monitor: default / startup +8 µs MSE .056745 / .058783. No C8 comparison yet at that exposure. These 256 validation origins exclude the padded startup period. They cannot establish cold-start improvement or physical stability. First full validation at 400k targets. All four 10k recovery files passed independent readback, optimizer clock checks and exact offline sampler replay to 20k.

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
