# E4-B · Do third moments improve the forecast?

**No, not in this matched 400k experiment. Keep the nine-field model as the reference.** Adding four third moments raised short-forecast error in every validation run. At 200 µs, fewer trajectories passed the physical checks, and edge particle transport was less accurate. Neither endpoint meets the [E3 criteria](../E3/README.md) for a physically reliable simulator.

[Design](PLAN.md) · [Short forecasts](#short-forecasts) · [200 µs results](physics/README.md) · [Model](../../e1/forecast/moment13.py) · [Reproduction](#reproduction)

| Matched XL 400k endpoints | 9 fields | 13 fields | Change with 13 |
|---|---:|---:|---:|
| Reset MSE · +2 µs | 0.005610 | 0.006774 | +20.8% |
| Four-step mean MSE | 0.016454 | 0.020291 | +23.3% |
| Fourth-step MSE · +8 µs | 0.029816 | 0.036857 | +23.6% |
| Median electron density correlation horizon | 22 µs | 16 µs | −6 µs |
| Reached +200 µs numerically | 16/16 | 16/16 | No change |
| Passed physical stability checks | 11/16 | 3/16 | −8 runs |
| Passed fluctuation power checks | 12/21 | 4/21 | −8 checks |

Both models minimized full validation reset MSE at **400k**. These are the actual endpoints, also the selected checkpoints. All head-to-head forecast errors use **the original nine fields only**, with equal weights over validation runs. Higher MSE is worse.

- [E4-B2 · Third moments](xl/PLAN.md) separates electron and ion M3 and includes a supervision-only control. No velocity distributions.
- [E4-C · Kinetic information](kinetic/README.md). One velocity snapshot cut reset MSE 2.59% versus history alone and 1.40% beyond M3. Neither met the 5% criterion. [Transport and stability](kinetic/PHYSICS.md).

## What changed

We trained one FAFT zero-shift XL model from scratch. Each of four input frames carries the original eight species moments and potential, plus electron and ion `M3par` and `M3perp`. The model predicts all 13 fields, trains on their equally weighted standardized squared errors and feeds back all 13 predictions. At +10 µs all four input frames are model outputs. No solver corrections, distribution inputs or future observations.

The control is the [independent nine-field XL 400k fit](../E2d/double/README.md), **not** a checkpoint on the 1M schedule. We matched seed 17, initial common predictions, input order, transforms, four-frame history, physical batch four, one-step training, learning-rate schedule and ordered draws. Only the patch projections grew: 28,049,704 → 28,084,552 parameters (+0.12%). Both fits used an H100 PCIe, BF16 autocast and FP32 parameters. They trained on the same 32 simulations and validated on the same 16. The test set remained sealed.

## Short forecasts

![Matched validation errors. The control wins at the endpoint on all three metrics.](live/comparison.png)

[Curves](live/curves.csv) · [Full comparisons by field and geometry](live/paired.csv) · [Individual validation runs and M3 scores](live/runs.csv). The CSV's `reduction_pct` is positive for lower error; percentage **changes** here use the opposite sign.

| Full validation | Reset change | Four-step change | +8 µs change | Runs improved, respectively |
|---|---:|---:|---:|---:|
| 100k | +26.2% | +25.7% | +25.5% | 0 / 2 / 2 of 16 |
| 200k | +19.2% | −10.5% | −19.1% | 0 / 13 / 14 of 16 |
| 300k | +21.5% | +27.1% | +28.6% | 0 / 0 / 1 of 16 |
| 400k | +20.8% | +23.3% | +23.6% | 0 / 0 / 0 of 16 |

**The 200k advantage was temporary.** Only electron M1 improved in the four-step average at 200k. Between 190k and 200k the control's +8 µs monitor MSE jumped from 0.05080 to 0.07413; the new fit also worsened, from 0.05676 to 0.06168. See the [control spike analysis](../E2d/bump.md). All 20 fixed-window checks from 210k to 400k favored the control on all three metrics. These checks reuse 16 windows per run; they are not independent trials or full evaluations.

**At 400k the gap was broad.** Each of the nine fields had higher mean error on all three metrics. Electron M1 accounted for 68.8% of the four-step MSE increase. Across individual runs the four-step increase ranged from 15.9% to 39.4%. Group means rose 23.1% at κ = 1.2 and 23.6% at κ = 1.8. The control won in every run at each of the four free leads. Reset uses 12,144 origins; all free leads share 12,096 origins.

**This was not just a validation gap.** Common-nine training reset MSE also rose, from 0.003681 to 0.004921 (+33.7%). Training took 241.76 vs 241.97 GPU-minutes. Peak allocated memory rose from 25.03 to 33.23 GiB. These timings exclude evaluation and staging.

### The additional moments were predictable

| Auxiliary field | Persistence +2 µs | Reset +2 µs | Four-step mean | +8 µs |
|---|---:|---:|---:|---:|
| Electron M3par | 0.99484 | 0.02879 | 0.10863 | 0.21373 |
| Electron M3perp | 1.11822 | 0.02978 | 0.11646 | 0.23136 |
| Ion M3par | 0.13425 | 0.00634 | 0.01824 | 0.03185 |
| Ion M3perp | 0.11016 | 0.00630 | 0.01733 | 0.02984 |
| **Mean** | **0.58937** | **0.01780** | **0.06516** | **0.12670** |

M3 reset MSE was **97.0% below persistence**. Yet four of the 13 channels contributed 53.9% of the standardized squared error at validation reset and 58.8% over four free steps. Error share is not gradient share. The equal-weight objective gives these moments substantial weight, but this experiment cannot tell whether that explains the common-field loss.

## What happened over 200 µs?

![Fluctuation correlation, outer-grid temperature violations, turbulence power and signed transport](physics/comparison.png)

- **The model lost the spatial pattern sooner.** Median correlation horizons shortened for all nine fields. At +200 µs electron density fluctuations still had 80% of Gkeyll's RMS, but essentially no spatial correlation.
- **Electron moments failed more often in the outer scrape-off layer.** Nonpositive parallel electron temperatures at positive density rose from 9,106 to 62,803 out of 22,118,400 samples. In 97.8% of the new model's violations, `M2par` itself was already nonpositive. Ion perpendicular-temperature violations, by contrast, fell sharply.
- **Transport deteriorated most at the edge.** Electron particle flux had the right sign in 9/16 cases instead of 16/16. Scaled absolute errors rose in 10 of 12 flux–radius comparisons. These are descriptions of the matched windows, not a ranking of eligible simulators.

[Physical diagnostics, exceptions, support and uncertainties](physics/README.md)

## What this says about closure

Third moments enter second-moment evolution, but predicting third moments introduces dependence on still higher moments. In this experiment, learning and feeding back four explicit third moments did not improve the lower moments or compensate for the missing kinetic state. The loss is already present on the **first** step from true history, before any predicted M3 can feed back.

That rules out accumulated feedback error as the sole explanation. It does **not** show that M3 is uninformative or that nine fields close the dynamics. One seed and a joint change to inputs, supervision and recurrence cannot separate those effects. E4-A is retired; kinetic inputs and compression remain parked.

## Verification and cost

**Closed 23 December 2026.** The worker verified all 48 exports (90,384,356,533 input bytes). Common-nine persistence exactly matched training and validation baselines (0.1651292162 / 0.1607566255), as did the six initial common monitor scores. M3 transforms used only train32, with 374,989,824 cells per field. E0 units are 10³⁰ s⁻³.

| New field | Training mean | Training std | Training persistence MSE |
|---|---:|---:|---:|
| Electron M3par | 3.14150e6 | 7.43462e8 | 1.01339 |
| Electron M3perp | −1.91182e6 | 5.72986e8 | 1.14527 |
| Ion M3par | −2.60282e3 | 9.87599e3 | 0.14630 |
| Ion M3perp | 2.01844e2 | 6.47110e3 | 0.11490 |

[Training revision](https://github.com/spolu/tokamak/commit/f77c3ec4844c42a188674b18f1dfb8421eef8c9c) · Private logical prefix `e4/moment13-01/xl/` · Endpoint `recover/100000.pt`. Verified 100,000 updates, 40 recovery checkpoints, 41 monitors, four full evaluations and 16 FP32 replays. All four full checkpoints passed independent readback with matching sampler states. Private storage holds 306 payloads (14,669,762,003 bytes), a worker log and completion marker. No native arrays or checkpoints in Git.

Estimated incremental leases **€19.71**: H100 PCIe €19.41 and independent watchdog €0.30. This is not an invoice and excludes storage and tax. Both leases ended within their caps. Verified the absence of both hosts, dedicated disks, IPs, security groups and temporary watchdog IAM resources.

## Reproduction

Use the [frozen design](PLAN.md) and original authenticated exports. The commands below read existing evidence only. `CONTROL` and `JOB` each contain a completion marker, sampler audits and an `evidence` directory. The [E3 layout](../E3/fidelity/README.md#reproduction) defines `RECEIPTS`, `FULL`, `E3_EVIDENCE` and `E3_SCORES`; `JOB` also holds the verified 13-field replays. With the verified Figure 11 tail cache instead of full validation exports, pass `--cached` to `free`.

```sh
cd e1
export PYTHONPATH=..
uv run --locked python -B -m results.E4.compare CONTROL JOB
uv run --locked python -B -m results.E4.free RECEIPTS FULL E3_EVIDENCE E3_SCORES CONTROL JOB ../results/E4/physics
uv run --locked --with matplotlib==3.11.2 python -B -m results.E4.plot
uv run --locked --with matplotlib==3.11.2 python -B -m results.E4.physical_plot
```

[Paired scores](compare.py) · [Replays](free.py) · [Learning curves](plot.py) · [Physics plot](physical_plot.py) · Hoffmann et al., [TCV Miller Geometry Parameter Scan](https://doi.org/10.5281/zenodo.20146930) · [Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff). Scientific review only.
