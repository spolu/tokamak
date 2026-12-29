# E4-B2 · Do higher moments help an eight-frame XL forecast?

**The key comparison is both species vs supervision only.** Both networks predict the same 13 fields. Only the first gets to observe and feed back the four third moments. At reset, any difference precedes the first predicted feedback. Later leads also test the cost of carrying that state forward.

[Design and decision rule](PLAN.md) · [Original E4-B](../E4/README.md) · [Nine-field control](../E5/startup/c8/README.md) · [Training implementation](../../e1/e4_b2.py) · [Deployment](https://github.com/spolu/tokamak/commit/31dd9c648d01145638061c0ec3bfc07cd5d14d95)

## 29 December · fixed monitor at 1.12M targets

**The nine-field control now leads on all three metrics.** Ion M3 was the closest challenger at 140,000 updates. Its small +8 µs advantage at 800k did not persist: it trailed the control on the last three fixed monitors (960k, 1.04M and 1.12M). The 256 monitor origins are not a full scan.

| Common-nine MSE | Reset | Four-step mean | +8 µs | +8 µs vs control | +8 µs wins |
|---|---:|---:|---:|---:|---:|
| Nine fields | **.004168** | **.012794** | **.024802** | — | — |
| Electron M3 | .004463 | .014599 | .028937 | +16.67% | 3/16 |
| Ion M3 | .004399 | .013485 | .025912 | +4.48% | 6/16 |
| Both M3 | .004533 | .014268 | .027519 | +10.95% | 6/16 |
| Supervision only | .004564 | .014310 | .028024 | +12.99% | 3/16 |

With the same 13 targets, observing M3 reduced reset error by 0.67% (12/16 wins). At +8 µs, both M3 beat supervision only by 1.80% on average but split wins 8/8. Neither beat the control. Autonomous transport remains untested.

[![E4-B2 common-nine forecasts and paired M3 history effect](progress.png)](progress.png)

## 28 December · full validation at 800,000 targets

**Ion M3 narrowly led the four-step mean and +8 µs forecast.** The nine-field control still led at reset. This second full scan covers 12,144 reset and 12,096 four-step origins across 16 simulations at 100,000 updates (25% of budget).

| Common-nine MSE | Reset | Four-step mean | +8 µs | +8 µs vs control | +8 µs wins |
|---|---:|---:|---:|---:|---:|
| Nine fields | **.004710** | .016102 | .031408 | — | — |
| Electron M3 | .005012 | .017587 | .034627 | +10.25% | 2/16 |
| Ion M3 | .004823 | **.016001** | **.030840** | −1.81% | 12/16 |
| Both M3 | .005057 | .017114 | .032931 | +4.85% | 3/16 |
| Supervision only | .005100 | .017784 | .034593 | +10.14% | 1/16 |

Since 400k, ion M3 reduced +8 µs error in all 16 simulations, down 30.44% overall versus 25.64% for the control. At 800k, ion M3 reduced ion M1 error by 34.79% at this lead, while electron M1 error rose 2.35% relative to the control. Electron M3 went from 7.46% ahead at 400k to 10.25% behind, despite improving its own score.

**Both vs supervision only:** observing M3 reduced reset error by 0.84% (13/16 improved). With feedback, the four-step mean fell 3.77% and +8 µs error fell 4.80% (9/16 improved on each). M3 inputs helped on this matched comparison, but adding the four M3 targets and inputs together still raised reset error 7.38% versus the nine-field control.

[Scores](progress.csv) · [Paired changes and wins](matched.csv) · [Species interaction](interaction.csv) · [M3 errors](m3.csv)

## 28 December · first full validation at 400,000 targets

**Electron M3 leads the four-step mean and +8 µs forecast. The nine-field control still leads at reset.** Each fit completed 50,000 updates (12.5% of budget). This scan covers 12,144 reset and 12,096 four-step origins across the same 16 validation simulations.

| Common-nine MSE | Reset | Four-step mean | +8 µs | +8 µs vs control | +8 µs wins |
|---|---:|---:|---:|---:|---:|
| Nine fields | **.006086** | .021497 | .042236 | — | — |
| Electron M3 | .006371 | **.020792** | **.039084** | −7.46% | 9/16 |
| Ion M3 | .006383 | .022590 | .044338 | +4.98% | 6/16 |
| Both M3 | .006420 | .020997 | .039347 | −6.84% | 9/16 |
| Supervision only | .006569 | .022428 | .042893 | +1.56% | 7/16 |

**Both vs supervision only:** with the same 13 targets, observing M3 reduced reset MSE by 2.27% in aggregate and improved all 16 simulations. With feedback, the four-step mean fell 6.38% and +8 µs error fell 8.27% (10/16 improved on each). That reverses the earlier 160k fixed monitor. Even with M3 history, reset error remained 5.49% above the nine-field control.

Electron M3 alone reduced +8 µs error by 15.55% at κ=1.8 but only 0.51% at κ=1.2. Electron M1 accounted for 87.41% of the overall gain; the other eight fields together improved 4.23%. Adding ion M3 to electron M3 raised mean +8 µs error by 0.67%, splitting wins 8/8. One checkpoint cannot establish whether these differences persist or improve autonomous transport.

[Forecast plot](progress.png) · [Scores](progress.csv) · [Paired changes and wins](matched.csv) · [Species interaction](interaction.csv) · [M3 errors](m3.csv)

## 28 December · first fixed monitor at 80,000 targets

**The nine-field control leads at reset and on the four-step mean.** Ion M3 edges it by 0.30% at +8 µs, with only 8 of 16 simulations improving. This checkpoint covers 256 fixed validation origins at 2.5% of the training budget.

| Common-nine MSE | Reset | Four-step mean | +8 µs | +8 µs vs control |
|---|---:|---:|---:|---:|
| Nine fields | **.016697** | **.045868** | .079211 | — |
| Electron M3 | .017394 | .047444 | .080803 | +2.01% |
| Ion M3 | .017737 | .046629 | **.078972** | −0.30% |
| Both M3 | .018150 | .049423 | .084137 | +6.22% |
| Supervision only | .018088 | .050097 | .086215 | +8.84% |

**Both vs supervision only:** observing M3 raised reset error by 0.34% (6/16 improved). Observing and feeding back M3 lowered the four-step mean by 1.35% and +8 µs error by 2.41% (12/16 improved on each). Neither fit beat the nine-field control on any of the three aggregate scores.

[Forecast plot](progress.png) · [Scores](progress.csv) · [Paired changes and wins](matched.csv) · [Species interaction](interaction.csv) · [M3 errors](m3.csv)

## 28 December · concurrent preflight

All four fits passed the same hardware, gradient and recovery checks. Training launched at 18:17 CET. Each pair drew the same first 108 global batches, discarded all preflight updates and started fresh from seed 17.

| Fit | Targets/s | Eval predictions/s | Peak GiB/rank | Checkpoint round trip, s | BF16 loss discrepancy | Gradient cosine |
|---|---:|---:|---:|---:|---:|---:|
| Electron | 42.80 | 108.48 | 12.907 | 3.15 | 0.00045% | .99998355 |
| Ion | 42.75 | 108.43 | 12.907 | 3.36 | 0.01433% | .99998248 |
| Both | 42.72 | 107.87 | 12.913 | 3.52 | 0.01320% | .99998254 |
| Supervision only | 43.16 | 109.29 | 12.902 | 3.06 | 0.01320% | .99998242 |

Rates cover each two-H100 group, not each GPU. Timed training used 100 updates after eight warmups. Evaluation timed training-only windows. The checkpoint round trip includes save, upload and verified readback. Every restart reproduced the next draw, learning rate, loss, gradient norm and weights exactly. The conservative admission estimate was 26.53 h with 34.48 h remaining. These measurements do not rank forecast quality.

**Initialization check.** All four fits exactly reproduced the archived control’s common-field errors for every monitored run, field and lead before the first update. Initial validation MSE was 1.334979 at reset, 1.349598 over four steps and 1.335223 at +8 µs. Initial M3 errors also agreed exactly by field across the arms predicting that field.

## Matched design

| Fit | Extra fields beyond the common nine | Inputs per frame | Outputs | Feedback |
|---|---|---:|---:|---:|
| `xl-c8-base` · archived | None | 9 | 9 | 9 |
| `e4-b2-e` | Electron M3∥ and M3⊥ | 11 | 11 | 11 |
| `e4-b2-i` | Ion M3∥ and M3⊥ | 11 | 11 | 11 |
| `e4-b2-ei` | All four M3 | 13 | 13 | 13 |
| `e4-b2-aux` | All four M3 as targets only | 9 | 13 | 9 |

Every fit uses the six-block FAFT zero-shift XL, eight history slots, global physical batch eight, seed 17 and a budget of 400,000 AdamW updates (3.2M examples). Uniform sampling from frame 1. No startup reweighting, kinetic snapshots, future observations or sealed tests. The four new fits share one node, two H100s per fit. Only the extra patch projections differ from the 28,049,704-parameter control.

**Scores use the original nine fields only.** Training minimizes mean spatial relative L2 over all supervised outputs. Compare standardized MSE on identical forecast origins, weighting simulations equally. A negative change favors the alternative. Count wins separately. The auxiliary table reports each M3 field separately; only full reset and full reset persistence use the same origin set.

The 256 fixed validation origins track progress every 80k examples. Full scans use 12,144 reset and 12,096 four-step origins every 400k examples. Monitors never select a model. Score terminal cold and warm physics separately: short forecasts cannot establish sustained transport or physical validity. One seed per fit.

## Data checks · 28 December

The worker verified 440,000,094,157 bytes across the 220 training and 16 validation simulations. The original nine transforms, calibration and persistence matched the C8 control exactly. All 40 training intervals matched its ordered draw and sampler records before launch. The worker fitted each added field’s population transform on **2,502,185,472 training cells**. No padded or validation values contributed.

| Field | Training mean | Training SD | Train persistence | Validation persistence |
|---|---:|---:|---:|---:|
| `elc_M3par` | 3.72677e6 | 7.45821e8 | .995340 | .988560 |
| `elc_M3perp` | −1.50377e6 | 5.74472e8 | 1.121585 | 1.112447 |
| `ion_M3par` | −2.56912e3 | 9.85014e3 | .144025 | .134954 |
| `ion_M3perp` | 1.92774e2 | 6.49099e3 | .112325 | .109484 |

Mean and SD use E0 units of 10³⁰ s⁻³. Persistence copies the preceding field and measures standardized +2 µs MSE over the full reset support. Electron M3 changes more between frames relative to its own scale. This does not measure how well a network predicts it.

## Reproduction

Use authenticated private evidence, not the original archives. `B2` and `CONTROL` are the evidence roots for this campaign and the archived `xl-c8-base` campaign, including their `panel` directories. Run the [forecast reducer](compare.py) against both and the [terminal reducer](endpoint.py) only after complete terminal verification. `WARM` contains the verified warm replay files, `RECEIPTS` the E0 validation receipts and geometry, and `LEDGER` the verified B2 terminal result. Use fresh private destinations; publish only reviewed aggregates.

```sh
cd e1
PYTHONPATH=.. uv run --locked --with matplotlib==3.11.2 python -B -m results.E4-B2.compare \
  --source "$B2" "$CONTROL" --dest "$FORECAST"
PYTHONPATH=.. uv run --locked --with matplotlib==3.11.2 python -B -m results.E4-B2.endpoint \
  --source "$B2" "$WARM" "$RECEIPTS" "$LEDGER" "$CONTROL" --dest "$PHYSICS"
```

Data: Hoffmann et al., [TCV Miller Geometry Parameter Scan](https://doi.org/10.5281/zenodo.20146930) · [Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff). Scientific review only.
