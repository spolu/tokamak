# E2 · Axial-T scaling and spatial mixers

**Interim · 19 December 2026, 20:08 CET.** At 100k examples, both FAFT variants beat the 3.62M Axial-T at the same budget on all 16 validation runs, for all three metrics. **The shift itself shows no consistent benefit.** Single seed, not a checkpoint selection or a transport comparison. The wider Axial-T models have not reached 100k yet.

[By examples](examples.png) · [By GPU time](minutes.png) · [310 measured records](losses.csv) · [Per field](fields.csv) · [Paired comparisons](pairs.csv) · [Plot code](curves.py) · [Frozen design](PLAN.md) · [E1 reference](../E1/closeout.md)

[![Training and validation error by sampled training examples for four Axial-T widths and six spatial mixers](examples.png)](examples.png)

## Spatial comparison · 100k examples · full validation

Same 25,000 updates with context 4, physical batch 4 and H=1 training. Reset scores use 12,144 origins. Four-step scores use 12,096 origins with no future measurements. Average within each run, then weight the 16 validation runs equally. Electron M1 correlation and retained fluctuation RMS are for the +2 µs reset.

| Spatial mixer | Reset train | Reset validation | Four-step mean | +8 µs alone | M1 corr. | RMS retained | GPU-min |
|---|---:|---:|---:|---:|---:|---:|---:|
| Axial-T | 0.020343 | 0.020136 | 0.048565 | 0.077588 | 0.862 | 86.5% | 26.15 |
| Local-T | 0.024296 | 0.024301 | 0.052108 | 0.078143 | 0.830 | 83.4% | 23.25 |
| FNO-T | 0.032347 | 0.032245 | 0.058661 | 0.082834 | 0.770 | 76.6% | 12.82 |
| AFNO-T | 0.021891 | 0.021823 | 0.050303 | 0.078446 | 0.855 | 85.4% | 19.09 |
| FAFT · zero shift | 0.014445 | 0.014733 | **0.038322** | **0.063219** | 0.907 | 89.7% | 19.96 |
| FAFT | 0.014465 | **0.014723** | 0.038560 | 0.063991 | 0.907 | 89.6% | 19.99 |

- **FAFT vs Axial-T:** 26.88% lower reset MSE, 20.60% lower four-step mean and 17.52% lower fourth-step error. Reset improved in all nine fields. Electron M1 accounted for 83.53% of the gain. Splitting errors a different way, fluctuations about the binormal mean accounted for 96.15% of the gain.
- **Shift vs zero shift:** the shift cut reset error by only 0.064% (9/16 wins) but increased the four-step mean by 0.62% and fourth-step error by 1.22% (5/16 wins each). The fourth-step comparison reversed since 40k. The hybrid helps; this comparison does not establish that the prescribed field-line shift helps.
- **Against the finished E1 model:** at half the training examples, FAFT already beat Axial-T at 200k on reset by 7.42% (15/16 runs). The +8 µs gap was just 0.45% (7/16 wins). This comparison uses unequal budgets.

## Spatial comparison · 40k examples · full validation

| Spatial mixer | Reset train | Reset validation | Four-step mean | +8 µs alone | M1 corr. | RMS retained | GPU-min |
|---|---:|---:|---:|---:|---:|---:|---:|
| Axial-T | 0.032080 | 0.030913 | 0.069214 | 0.108249 | 0.792 | 78.4% | 10.45 |
| Local-T | 0.036183 | 0.034940 | 0.069022 | 0.100775 | 0.756 | 73.1% | 9.29 |
| FNO-T | 0.044424 | 0.043147 | 0.068605 | 0.090931 | 0.685 | 66.4% | 5.10 |
| AFNO-T | 0.035696 | 0.034623 | 0.065722 | 0.094035 | 0.765 | 72.7% | 7.65 |
| FAFT · zero shift | 0.024271 | 0.024057 | 0.059015 | 0.094153 | 0.844 | 81.2% | 7.99 |
| **FAFT** | 0.024103 | **0.023884** | **0.057292** | **0.090423** | 0.844 | 80.7% | 7.99 |

- **FAFT vs Axial-T:** 22.74% lower reset error (16/16 runs), 17.22% lower four-step mean (16/16) and 16.47% lower fourth-step error (14/16). Both validation geometries improved at reset: 0.034047 → 0.026748 and 0.027780 → 0.021019. Electron M1 explains 72.41% of the reset improvement.
- **Isolating the shift:** vs the otherwise identical zero-shift model, FAFT reduced reset error by 0.72% (15/16), four-step mean by 2.92% (14/16) and fourth-step error by 3.96% (14/16). At 84k, the two models were nearly tied on the smaller fixed validation windows (+8 µs: 0.071757 vs 0.071984). Do not attribute the entire hybrid gain to the shift.
- **Lead time matters:** FNO-T nearly tied FAFT at +8 µs, but had the highest reset error and retained the least electron M1 fluctuation amplitude. Local-T lost to Axial-T on reset in all 16 runs, yet had lower +8 µs error in 11. None of these scores measures long-run transport.

## Width comparison · 40k examples · fixed validation windows

The XL full evaluation was still pending at the cutoff. **All four rows below use the same 256 fixed validation windows per task**, including the reused baseline. Reset MSE decreases with width at this example count, but the wider models took longer. Do not compare these numbers directly to the full panel above.

| Axial-T parameters | Reset validation | Four-step mean | +8 µs alone | GPU-min |
|---:|---:|---:|---:|---:|
| 0.92M | 0.039484 | 0.072694 | 0.103576 | 5.23 |
| 3.62M | 0.031299 | 0.069385 | 0.108211 | 10.45 |
| 9.96M | 0.027696 | 0.062898 | 0.098517 | 12.61 |
| 28.64M | 0.025423 | 0.059273 | 0.093638 | 20.47 |

## Same training budget · 10 GPU-minutes

At fixed time, **the smallest Axial-T beats the largest on all three metrics**. It trained on 76k examples versus 16k. FAFT has the lowest reset and mean errors; the small Axial-T and FNO-T have the lowest fourth-step errors. These rankings describe early training, not convergence.

Last fixed-window score at or below ten minutes, not the best score. Every model has a subsequent observation above the cutoff. No interpolation. The 4k scoring interval leaves more unused time for slower models.

| Model | Examples | GPU-min | Reset validation | Four-step mean | +8 µs alone |
|---|---:|---:|---:|---:|---:|
| Axial-T 0.92M | 76k | 9.98 | 0.029982 | 0.060634 | **0.090061** |
| Axial-T 3.62M | 36k | 9.41 | 0.031706 | 0.064286 | 0.095907 |
| Axial-T 9.96M | 28k | 8.83 | 0.035550 | 0.083151 | 0.130973 |
| Axial-T 28.64M | 16k | 8.18 | 0.038598 | 0.073207 | 0.104217 |
| Local-T | 40k | 9.29 | 0.035408 | 0.069230 | 0.099868 |
| FNO-T | 76k | 9.76 | 0.036426 | 0.064595 | 0.090156 |
| AFNO-T | 52k | 9.94 | 0.032226 | 0.067331 | 0.099471 |
| FAFT · zero shift | 48k | 9.58 | 0.023074 | 0.060461 | 0.100519 |
| FAFT | 48k | 9.58 | **0.022937** | **0.060360** | 0.100691 |

## Same training budget · 20 GPU-minutes

By 20 minutes, both FAFT variants lead on all three fixed-window metrics. The small Axial-T still has the lowest fourth-step error among the four widths, but no longer the lowest reset error.

| Model | Examples | GPU-min | Reset validation | Four-step mean | +8 µs alone |
|---|---:|---:|---:|---:|---:|
| Axial-T 0.92M | 152k | 19.89 | 0.023923 | 0.051054 | 0.077490 |
| Axial-T 3.62M | 76k | 19.87 | 0.023405 | 0.055008 | 0.088270 |
| Axial-T 9.96M | 60k | 18.93 | 0.023320 | 0.057361 | 0.092537 |
| Axial-T 28.64M | 36k | 18.43 | 0.025886 | 0.059507 | 0.093679 |
| Local-T | 84k | 19.54 | 0.026283 | 0.055104 | 0.082578 |
| FNO-T | 152k | 19.55 | 0.029634 | 0.053144 | 0.074745 |
| AFNO-T | 104k | 19.86 | 0.022455 | 0.049951 | 0.077202 |
| FAFT · zero shift | 100k | 19.96 | 0.015064 | 0.038010 | **0.062108** |
| FAFT | 100k | 19.99 | **0.015053** | **0.037959** | 0.062128 |

[![The same checkpoints by H100 training minutes, excluding scoring, setup and transfers](minutes.png)](minutes.png)

The reference used an H100 PCIe. The new fits use H100 SXM, so elapsed-time differences versus the reference do not isolate model design. The CSV includes initialization, omitted on log axes. Dotted lines indicate the last checkpoint common to every model in a row. The original C4 model is shared across rows. The most recent points for different models need not have the same training budget.

[Training revision](https://github.com/spolu/tokamak/tree/99fd7a71faf399b70070cc15c0978628fda01347/e1). Verified stored score digests, model identities, training schedules, input markers, scales, panel sizes and per-run reductions. Checked all eight 40k and six available 100k checkpoints against the reference sampler state and learning rate.

`fields.csv` and `pairs.csv` cover full evaluations through 100k only. `profile_mse` + `fluctuation_mse` = reset MSE. `rms_retained` divides the across-run mean forecast fluctuation RMS by the corresponding target RMS. In `pairs.csv`, `wins` counts runs with strictly lower MSE for the candidate (out of 16). `fraction_lower` = 1 − candidate MSE / baseline MSE, using aggregate MSEs. No test cases were accessed. Regenerate both plots with `uv run --no-project --with matplotlib==3.11.2 results/E2/curves.py`.
