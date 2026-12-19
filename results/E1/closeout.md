# E1 closed · Axial-T reference for the next comparisons

**19 December 2026 · Four observed frames, physical batch four, one predicted frame per training example.** The selected checkpoint scores **0.015903** on the next saved frame (+2 µs), **90.11% below matched persistence**. It beats persistence on all nine fields and all 16 validation runs. This closes the Axial-T baseline. Beating Local-T, sustaining turbulent transport and accelerating Gkeyll remain untested.

[Reference settings and full-precision scores](reference.json) · [All seven histories](context-scan.md) · [Batch scan](batch-scan.md) · [Training data](training-data.md) · [Next comparison](#next-comparison--eight-new-fits)

## Why H=1 only?

**Drop the horizon curriculum and direct H>1 training.** At 200,000 predicted training frames, H=1 had the lowest reset and four-step mean loss. The curriculum improved the fourth lead alone by 9.1% versus H=1 but worsened reset by 45.1% and four-step mean by 5.6%. Neither direct multi-step fit was competitive on these metrics. We will measure longer rollouts without optimizing through them.

| Training path | Reset +2 µs | Four-step mean | +8 µs alone |
|---|---:|---:|---:|
| Direct H=1 | **0.016016** | **0.039876** | 0.064849 |
| H=1 → H=4 | 0.023238 | 0.042127 | **0.058961** |
| Direct H=4 | 0.058972 | 0.070047 | 0.078016 |
| Direct H=8 | 0.072137 | 0.077600 | 0.081151 |

[These historical fits](h1-200k.md) used eight-frame histories and different numbers of optimizer updates. They matched total predicted frames, not wall time. This is a training decision, not evidence against every possible multi-step schedule.

## Why four frames?

| Context | Reset +2 µs | Four-step mean | Fourth step +8 µs | H100 training min |
|---:|---:|---:|---:|---:|
| 2 | 0.015852 | 0.039397 | 0.063741 | 34.92 |
| **4** | **0.015903** | **0.039492** | **0.064284** | **52.30** |
| 8 | 0.015823 | 0.038959 | 0.062779 | 87.20 |

Four frames are a **design choice**, not the validation winner. Two were faster and slightly more accurate than four on all three endpoints. Eight had the lowest errors but used 67% more training time than four. Four retain an observed frame in the input through the fourth forecast, while two rely entirely on generated dynamic fields by the third. Whether this helps over longer rollouts is open. The batch comparison used eight-frame histories; it was not a full context-by-batch sweep.

## Frozen run

- **Model:** six Axial-T blocks, width 192, six heads, 2 × 2 × 2 patches, 3,618,696 parameters. [Training revision](https://github.com/spolu/tokamak/tree/ed215e6b7fca2080994fb9d1dc8091d50dba3910/e1). No retraining or warm start.
- **Private checkpoint:** `e1/scan-01/context-4/recover/50000.pt` · 43,603,651 bytes · SHA-256 `7fc4fe4d28e992d7761815bdfd8e25fc9369e5c2d392384d785f3eb4aabb285d`. Selected update 50,000 of 50,000 by lowest full reset validation MSE at 40k, 100k and 200k examples, ties to the earlier checkpoint.
- **Inputs:** the latest four true `moment9` observations at nominal −6, −4, −2 and 0 µs, plus geometry and prescribed controls. Use the same [train32 scales](../E0/train32-scales.json) for all 32 training and 16 validation runs. No test cases were accessed.
- **Eligibility is not context.** Require 32 consecutive saved frames through the origin plus the requested targets, then expose only the last four. This reproduces the scan without leaking the earlier frames. Training/validation origins: 26,102 / 12,144 for reset and 26,006 / 12,096 for four-step evaluation. The original E0 score (0.159043 on 12,528 windows) belongs to a different panel.
- **Sampling:** seed 17, uniform run then uniform eligible origin, with replacement. Batch 4 × 50,000 updates = 200,000 sampled targets; [26,081 distinct](short-context.md#how-many-distinct-frames-did-the-models-actually-use). AdamW, weight decay 0.01, linear warmup for 1,000 updates to 0.0003, cosine to 0.00003. BF16 autocast, FP32 parameters and loss, no recomputation. Score four free predictions without adding them to the H=1 objective.
- **Hardware:** one H100 PCIe, 21.20 GiB peak allocation, 63.74 examples/s, 52.30 training minutes, 96.34 minutes including scoring and checkpoint transfers. The worker also ran batch 8; its €12.39 lease covers both jobs, not just this fit.

## Full validation · reset at +2 µs

MSE averages cells and origins within each run, then weights runs and fields equally. Correlation removes each frame's binormal mean. RMS retained divides mean predicted fluctuation RMS by mean target fluctuation RMS. The ratio column is Axial-T MSE divided by persistence MSE, not RMSE.

| Field | Persistence | Axial-T | Ratio | Fluctuation correlation | RMS retained |
|---|---:|---:|---:|---:|---:|
| Electron M0 | 0.02525315 | 0.00172741 | 0.0684 | 0.942 | 94.5% |
| Ion M0 | 0.03772177 | 0.00328699 | 0.0871 | 0.920 | 92.3% |
| Electron M1 | 1.13377342 | 0.10752998 | 0.0948 | 0.894 | 89.0% |
| Ion M1 | 0.10531081 | 0.01274214 | 0.1210 | 0.907 | 91.2% |
| Electron M2par | 0.01484478 | 0.00114027 | 0.0768 | 0.924 | 93.9% |
| Ion M2par | 0.03748662 | 0.00330217 | 0.0881 | 0.916 | 92.7% |
| Electron M2perp | 0.02085475 | 0.00140083 | 0.0672 | 0.932 | 94.0% |
| Ion M2perp | 0.03449480 | 0.00304367 | 0.0882 | 0.918 | 92.0% |
| Potential | 0.03706953 | 0.00895385 | 0.2415 | 0.965 | 95.6% |
| **Nine-field mean** | **0.16075663** | **0.01590303** | **0.0989** | — | — |

The training reset MSE was 0.015250. On validation, copying only the last binormal mean scored 0.080598; Axial-T reduced that error by 80.27%. Of the remaining MSE, 0.001896 came from the mean and 0.014007 from fluctuations. **Electron M1 accounted for 75.13% of the total.** Every channel underestimated fluctuation amplitude. The 304 eligible targets through 100 µs contributed 9.07% of loss and 16 revision transitions contributed 0.115%. The ten largest cell errors accounted for at most 0.138% of squared error within any run/field. No masking, clipping or run exclusions.

| Validation subset | Origins | Persistence | Axial-T | Ratio |
|---|---:|---:|---:|---:|
| κ = 1.2, abs δ = 0.15 | 7,716 | 0.158437 | 0.018006 | 0.1136 |
| κ = 1.8, abs δ = 0.60 | 4,428 | 0.163077 | 0.013800 | 0.0846 |
| Negative δ | 6,232 | 0.156375 | 0.015933 | 0.1019 |
| Positive δ | 5,912 | 0.165138 | 0.015873 | 0.0961 |
| 0.1 MW | 3,060 | 0.081341 | 0.009983 | 0.1227 |
| 0.5 MW | 3,027 | 0.139889 | 0.012417 | 0.0888 |
| 1 MW | 3,012 | 0.171840 | 0.015210 | 0.0885 |
| 5 MW | 3,045 | 0.249957 | 0.026002 | 0.1040 |

Only two held-out geometry groups and one seed. The rows are different partitions of the same panel, not independent samples. Four-step validation uses a separate common set of origins. Its lead errors were **0.015901 / 0.030841 / 0.046943 / 0.064284** at +2 / +4 / +6 / +8 µs.

## Next comparison · eight new fits

**[Schedule and exact implementations](../E2/PLAN.md).** Reuse the frozen C4/B4 run as the common reference. Reinitialize every other model from scratch; no weight transfer. One fit per GPU if capacity permits, otherwise run in waves. Eight refers to new jobs, not a requirement for an eight-GPU machine.

| Group | Model | Width | Heads | Parameters | New fits |
|---|---|---:|---:|---:|---:|
| Scale | Axial-T small | 96 | 3 | 924,648 | 1 |
| Shared reference | Axial-T | 192 | 6 | 3,618,696 | 0 |
| Scale | Axial-T large | 320 | 10 | 9,963,272 | 1 |
| Scale | Axial-T extra large | 544 | 17 | 28,635,688 | 1 |
| E2a | Local-T | 192 | 6 | Match reference | 1 |
| E2b | FNO-T | 192 | 6 | Match reference | 1 |
| E2c | AFNO-T | 192 | 6 | Match reference | 1 |
| E2d | FAFT and FAFT with zero shift | 192 | 6 | Match reference | 2 |

1. **Preflight:** verify the same input markers, scales, ordered draws and scoring windows. Check parameter counts, memory and throughput **before** committing to full runs. Keep depth six, head width 32 and MLP expansion four for scaling. The mixer comparison fixes the outer width and temporal heads, not each mixer's internal width. Check [FAFT's seam and open boundaries](../E2d/FAFT.md). Run all five alternatives in the H=1 comparison, including the formerly conditional AFNO-T.
2. **H=1:** identical reference schedule, 200k targets per fit. Keep B=4 physical; report infeasibility rather than substitute another batch. Monitor every 4k examples, full evaluation at 40k, 100k and 200k, same selection rule. Compare endpoints, plus curves by measured training GPU-minutes on common time budgets. Do not equate equal examples with equal compute.
3. **Before provisioning:** keep the combined campaign under €500 including earlier work, and require power-off independent of the local coordinator. A guest shutdown alone left billable standby during the [short-context scan](context-scan.md#lease-overrun-and-verification--19-december-2026). All previous workers and temporary resources are now verified absent. The matched fits and scans cost an estimated €171.77 before tax and persistent storage, not including earlier pilot work.

This is the initial train32 comparison, not a replacement for E5's data ladder. The proposed H=4/16/64 training stages are retired. The 200 µs transport evaluation and multiple seeds remain separate stages. Keep the final E3 checkpoint's reset score distinct from this frozen H=1 benchmark.
