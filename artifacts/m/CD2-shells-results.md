# Balancing particles and energy did not improve forecasts

**D’s error rose 1.90% on average and worsened on all three seeds. C showed no clear change.** Neither recovered the loss from the thermodynamic decoder. D2.2 remains best at 0.41003.

| Profile error ↓ | M-1 | Thermodynamics (.1) | Shells (.4) | Change vs .1 | Wins vs .1 |
|---|---:|---:|---:|---:|---:|
| C · Fourier | 0.41355 | 0.44625 | 0.44776 | +0.34% | 1/3 |
| D · Attention | 0.41721 | 0.44167 | 0.45004 | +1.90% | 0/3 |

The 95% intervals for the change in NRMSE were −0.00122 to +0.00352 for C and +0.00494 to +0.01350 for D. They measure variation across 1,257 validation shots, not retraining.

The shell equations balanced numerically, but the models could use them in only **about 34% of windows**. All other windows still counted.

**Next:** final results around 07:00 CET. Does adding thermal conduction help?

## Verification and secondary results

The [64-shell decoder](CD2-protocol.md) moves particles and thermal energy across shared faces, with signed sources and an open outer edge. It uses predicted geometry and verified units. Unsupported sites retain the preceding [thermodynamic or direct forecast](CD2-thermo-results.md). A small balance error checks the arithmetic, not the physical accuracy of the predicted flows.

| NRMSE difference | Mean | 95% paired shot interval | SD across seeds | Negative seeds |
|---|---:|---:|---:|---:|
| C2.4 − C2.1 | +0.00151 | [−0.00122, +0.00352] | 0.00358 | 1/3 |
| D2.4 − D2.1 | +0.00837 | [+0.00494, +0.01350] | 0.00712 | 0/3 |
| D2.4 − C2.4 | +0.00228 | [−0.00048, +0.00537] | 0.00586 | 1/3 |
| Change in D − C | +0.00687 | [+0.00213, +0.01431] | 0.00354 | 0/3 |

C2.4’s mean error was 0.51% below D2.4’s, but their interval includes zero. Relative to matched M-1 seeds, C2.4 worsened by 8.27% and D2.4 by 7.87%. M-1 had a 30-epoch cap versus 26 here. Averaged seeds 17–19 within each shot before 10,000 paired whole-shot resamples. Independently reproduced all 200 intervals through this stage. Exploratory validation only.

### Shell coverage and balance

| Model | Windows with shells | Native sites using shells | Limited donors | Max relative drift | NRMSE with shells | NRMSE fallback only |
|---|---:|---:|---:|---:|---:|---:|
| C2.4 | 13,059 (34.63%) | 1,295,234 (28.62%) | 18.78% | 9.22e-07 | 0.29630 | 0.51629 |
| D2.4 | 12,936 (34.30%) | 1,282,899 (28.35%) | 12.23% | 1.16e-06 | 0.30779 | 0.51464 |

[Counts](../../scripts/cd_coverage.py) include each seed separately: 37,710 windows and 4,525,200 native positions per model. The limiter caps outgoing transfers and sinks at 80% of initial stock. Its rate averages over shell inventories and both quantities in windows using shells. All fits passed the 1e-4 drift threshold.

The last two columns report mean seed scores on whole windows with at least one shell site or none. The former covered 765 shots per seed; fallback covered 1,256–1,257 for C and 1,252–1,257 for D. Geometry determines which windows qualify. Comparing these columns cannot establish a shell benefit.

| Model | NRMSE seed SD | Observed origin | Heating peak MAE (eV) | Flux error | Gradient error | Axis error (cm) | Failed contours |
|---|---:|---:|---:|---:|---:|---:|---:|
| C2.1 | 0.00392 | 0.30545 | 166.0 | 3.04% | 4.87% | 0.98 | 8,788 |
| C2.4 | 0.00046 | 0.30660 | 174.7 | 2.93% | 4.75% | 1.01 | 7,193 |
| D2.1 | 0.00262 | 0.29944 | 172.3 | 3.14% | 4.93% | 1.00 | 4,294 |
| D2.4 | 0.00564 | 0.31148 | 165.4 | 3.26% | 5.03% | 1.01 | 7,394 |

- Across 72 sustained starts, D’s peak MAE fell 6.9 eV vs .1, with two seed wins. D2.4 − C2.4 arrival MAE was −1.71 ms [−2.78, −0.77] on 39 common detections. This does not resolve sub-frame propagation or measure heat flow.
- Across 9,438 labeled origins in 1,248 shots, C’s contour closure rose from 69.0% to 74.6%; D’s fell from 84.8% to 73.9%. On 4,191 origins with successful contours for both .4 models across all seeds, median boundary error was 1.89 cm for C and 1.84 cm for D.
- All six fits verified. D2.4 stopped at epoch 23 for seed 18; the other five reached 26. Training alone took 2.54 H100-hours for C2.4 and 3.11 for D2.4.
