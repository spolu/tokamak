# E4-B · Do third moments improve the forecast?

**Training started 22 December 2026.** One new FAFT zero-shift XL fit, 400,000 sampled targets. Four M3 channels join the original nine fields in each input frame, training target and prediction. Each free step feeds back all 13 predictions. The control is the existing [nine-field XL 400k endpoint](../E2d/double/README.md), not a new fit. E4-C is parked.

[Design](PLAN.md) · [Model](../../e1/forecast/moment13.py) · [Matched comparison](compare.py) · [Plots](plot.py) · [E3 control physics](../E3/README.md)

## 100k targets · provisional monitor

**The 13-field fit currently has higher error on the nine shared fields.** At 25,000 updates (one quarter of the training budget), both runs have used about 60.5 training GPU-minutes. These scores use 16 fixed windows per validation run, not the full panel or the 200 µs comparison.

| Common-nine validation MSE | 9-field control | 13-field feedback | Change |
|---|---:|---:|---:|
| Reset +2 µs | 0.011489 | 0.014690 | +27.9% |
| Four-step mean | 0.033405 | 0.041925 | +25.5% |
| Fourth step +8 µs | 0.058494 | 0.073501 | +25.7% |

![Matched fixed-window validation errors over the first 100k training examples](live/comparison.png)

[Matched monitor data](live/curves.csv). All ten nonzero monitor points so far favor the control on reset, nine on four-step mean and eight on +8 µs. At 100k, the 13-field model improves the four-step mean in only 2/16 runs. Electron M1 accounts for 56.0% of the net increase in four-step MSE. The extra M3 fields account for 59.0% of the 13-field model's four-step squared error across **all** channels; this is not a measurement of gradient contributions. Step-zero common-field scores matched exactly. No conclusion yet about the endpoint or transport.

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

Data: Hoffmann et al., [TCV Miller Geometry Parameter Scan](https://doi.org/10.5281/zenodo.20146930) · [Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff). Scientific review only.
