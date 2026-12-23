# E4-B · Do third moments improve the forecast?

**Training started 22 December 2026.** One new FAFT zero-shift XL fit, 400,000 sampled targets. Four M3 channels join the original nine fields in each input frame, training target and prediction. Each free step feeds back all 13 predictions. The control is the existing [nine-field XL 400k endpoint](../E2d/double/README.md), not a new fit. E4-C is parked.

[Design](PLAN.md) · [Model](../../e1/forecast/moment13.py) · [Matched comparison](compare.py) · [Plots](plot.py) · [E3 control physics](../E3/README.md)

## Full validation through 300k · monitors through 340k

**At 300k the nine-field control wins again on every metric.** The 13-field model has higher reset and four-step mean error in all 16 runs and higher +8 µs error in 15. All nine shared fields have higher mean error on all three metrics. The control also has lower training reset MSE (0.004520 vs 0.005952). Training time differs by only 12 seconds over roughly three GPU-hours.

The four-step gap is larger in the low-elongation group (+34.1%) than in the high-elongation group (+17.8%). Electron M1 accounts for 70.1% of the net increase in four-step MSE. On the common four-step support, the 13-field model's disadvantage widens with lead: +21.5%, +24.9%, +27.6%, +28.6%. This reverses the pattern at 200k.

### Full validation

| Targets | Common-nine validation MSE | 9-field control | 13-field feedback | Change | Runs improved |
|---|---|---:|---:|---:|---:|
| 100k | Reset +2 µs | 0.011218 | 0.014159 | +26.2% | 0/16 |
| | Four-step mean | 0.034165 | 0.042951 | +25.7% | 2/16 |
| | Fourth step +8 µs | 0.060518 | 0.075939 | +25.5% | 2/16 |
| 200k | Reset +2 µs | 0.008340 | 0.009942 | +19.2% | 0/16 |
| | Four-step mean | 0.036297 | 0.032487 | −10.5% | 13/16 |
| | Fourth step +8 µs | 0.074792 | 0.060515 | −19.1% | 14/16 |
| 300k | Reset +2 µs | 0.006253 | 0.007595 | +21.5% | 0/16 |
| | Four-step mean | 0.018764 | 0.023847 | +27.1% | 0/16 |
| | Fourth step +8 µs | 0.034301 | 0.044104 | +28.6% | 1/16 |

![Matched validation errors with fixed-window monitors through 340k and full evaluations through 300k](live/comparison.png)

[Learning curves](live/curves.csv) · [Full comparisons by field and geometry](live/paired.csv). Negative change in the table means lower error; the CSV's `reduction_pct` uses the opposite sign. All three full checkpoints passed independent readback, including the optimizer and matching sampler states.

### Where does the 200k improvement come from?

| Free lead | 9-field control | 13-field feedback | Change | Runs improved |
|---|---:|---:|---:|---:|
| +2 µs | 0.008339 | 0.009942 | +19.2% | 0/16 |
| +4 µs | 0.019904 | 0.021347 | +7.3% | 1/16 |
| +6 µs | 0.042153 | 0.038144 | −9.5% | 13/16 |
| +8 µs | 0.074792 | 0.060515 | −19.1% | 14/16 |

All four leads use the same 12,096 origins; reset above has 12,144. The +8 µs gain appears in both geometry groups: 16.7% at κ = 1.2 (8/8 runs) and 22.0% at κ = 1.8 (6/8). **Electron M1 alone explains the four-step win:** its mean MSE fell from 0.2532 to 0.2110, more than offsetting increases in each of the other eight fields. At 100k, all nine fields had higher mean error on all three metrics.

The model also learned to predict M3. Its four-channel reset MSE fell from 0.04125 at 100k to 0.02790 at 200k and 0.02045 at 300k, versus persistence at 0.58937. These four errors are **not included** in the two tables.

### Was the 200k improvement sustained?

No. Between 190k and 200k the control's +8 µs monitor error rose from 0.05080 to 0.07413; the 13-field fit rose from 0.05676 to 0.06168. Both got worse, but the control worsened more. **Every fixed-window check from 210k to 340k favored the control on all three metrics.** Across those 14 checks, median increases with 13 fields were 21.4% on reset, 20.0% on four-step mean and 19.2% at +8 µs. These are repeated measurements on the same small panel.

Training is ongoing. The next comparison is the matched 400k endpoint, including physical validity and transport over 200 µs. No inference about closure follows from the short forecasts alone.

## Matched evaluation

- The worker verified all 48 original exports (90,384,356,533 bytes of selected inputs), using 32 training and 16 validation simulations. No test cases or 5D distributions. Fit the four M3 transforms only on training data. The nine common transforms remain unchanged.
- The 13-field optimizer loss is not comparable to the old nine-field loss. The matched readout uses **only the original nine fields** for both runs. M3 errors are separate. Reset and four-step evaluation keep their respective original, unequal supports of 12,144 and 12,096 origins. Run weights are equal.
- Compare monitors every 10k examples on the same 16 fixed windows per validation run. **Do not equate monitors with full validation.** At 100k, 200k, 300k and 400k, pair full scores by field and run. Positive reduction means lower MSE with 13 fields. The control's 400k full reset, four-step mean and +8 µs MSE are 0.005610, 0.016454 and 0.029816.
- Training revision [f77c3ec](https://github.com/spolu/tokamak/commit/f77c3ec4844c42a188674b18f1dfb8421eef8c9c). Private artifact prefix `e4/moment13-01/xl/`. The one H100 PCIe lease has an 11 h cap including staging and shutdown, with an independent provider guard. No repeated control, context sweep or kinetic input.

## Input checks

The new fit exactly reproduced the control's nine-field persistence MSE on train32 (0.1651292162) and validation (0.1607566255). The original run order, markers, nine transforms, geometry, controls and schedule match. The capacity probe used 33.22 GiB on one H100 PCIe. Its two disposable updates do not enter the fit.

| New field | Train32 mean | Train32 std | Train persistence MSE | Validation persistence MSE |
|---|---:|---:|---:|---:|
| Electron M3par | 3.14150e6 | 7.43462e8 | 1.01339 | 0.99484 |
| Electron M3perp | −1.91182e6 | 5.72986e8 | 1.14527 | 1.11822 |
| Ion M3par | −2.60282e3 | 9.87599e3 | 0.14630 | 0.13425 |
| Ion M3perp | 2.01844e2 | 6.47110e3 | 0.11490 | 0.11016 |

Means and standard deviations use the E0 storage unit (10³⁰ s⁻³). Persistence repeats the last observed frame; errors are standardized and dimensionless. Electron third moments change much more from frame to frame than ion third moments in these units. That does not establish how predictable they are. These are input baselines, not model scores.

## Reproduction

Use `forecast.moment13.launch` with the original 48 authenticated E0 exports, a fresh private destination, pinned training revision, verified immutable publication callback and lease guard. The comparison script reads the two verified job folders. Each holds a completion marker, sampler audits and an `evidence` directory with the original identity, monitor and full-score JSON files. It checks the input markers, shared scales, settings, steps, sampler states and full-score reductions. It never trains a model.

```sh
cd e1
PYTHONPATH=.. uv run --locked python -B -m results.E4.compare CONTROL JOB
PYTHONPATH=.. uv run --locked --with matplotlib==3.11.2 python -B -m results.E4.plot
```

For partial, nonterminal records, use `--live --dest PRIVATE_SNAPSHOT` on the first command and pass the same directory to the second. Live snapshots are provisional until checkpoint hashes and sampler states have been audited.

After verified 400k completion, [the free-run comparison](free.py) reads the 16 stored endpoint trajectories and original E3 control scores. Run `PYTHONPATH=.. uv run --locked python -B -m results.E4.free RECEIPTS FULL E3_EVIDENCE E3_SCORES CONTROL JOB OUT` using the [E3 input layout](../E3/fidelity/README.md#reproduction). It checks numerical stops on all 13 channels before applying the frozen physical diagnostics to the nine shared fields. No inference or refitting.

Data: Hoffmann et al., [TCV Miller Geometry Parameter Scan](https://doi.org/10.5281/zenodo.20146930) · [Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff). Scientific review only.
