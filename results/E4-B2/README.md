# E4-B2 · Do higher moments help an eight-frame XL forecast?

**Complete · 29 December 2026.** The nine-field control won the short forecasts. Ion third moments (M3) sustained cold particle transport best, but failed every warm full-grid check. **No model qualified physically or met the criteria for replication.**

[Design and decision rule](PLAN.md) · [Original E4-B](../E4/README.md) · [Nine-field control](../E5/startup/c8/README.md) · [Training implementation](../../e1/e4_b2.py) · [Deployment](https://github.com/spolu/tokamak/commit/31dd9c648d01145638061c0ec3bfc07cd5d14d95)

## What changed in autonomous rollouts?

**Ion M3 lowered median absolute error in final cold separatrix flux by 72%** versus the control, improving 12/16 simulations. It also raised +8 µs forecast error by 7.48%. Only four final flux estimates fell within 20% of Gkeyll. The ion-temperature rise from 0.1 to 1 MW at common age was just +4.7 eV, versus +59.3 eV in Gkeyll.

| Model | +8 µs MSE vs control | Cold tail ≥½ flux | Cold tail absolute error | Warm grid | Warm power |
|---|---:|---:|---:|---:|---:|
| Nine fields | — | 9/16 | 9.41 | 1/16 | 20/21 |
| Electron M3 | +19.68% | 9/16 | 3.91 | **10/16** | 19/21 |
| Ion M3 | +7.48% | **14/16** | **2.62** | 0/16 | **21/21** |
| Both M3 | +18.85% | 11/16 | 3.45 | 3/16 | **21/21** |
| Supervision only | +16.05% | 3/14 | — | 0/16 | 19/21 |

Flux = signed turbulent particle flux at the outboard separatrix. Errors are 16-case medians in 10²⁰ m⁻² s⁻¹. Nonpositive density blocks two supervision-only estimates. No partial median. The half-flux count includes overshoots. Every model passed 0/16 whole cold grid checks.

[![Signed particle transport by model and simulation](flux.png)](flux.png)

[Full physics report](PHYSICS.md) · [Electron vs ion](species/flux.png) · [Both vs supervision only](history/flux.png) · [Summary](summary.csv) · [Heating](heating.csv)

**Decision.** M3 history met the predeclared information criterion, not the deployment criterion. Both species and supervision only predict the same 13 fields. Only the first observes and feeds back M3. Its reset advantage precedes any predicted feedback. At common age it sustained ≥half flux in 15/16 cases vs 5/16. Later differences combine starting history and feedback. The control needs neither the extra fields nor their supervision. One seed, 16 validation simulations, no sealed tests. These results do not establish kinetic closure or a fidelity-qualified speedup.

## Final forecasts · 3.2M targets

**M3 history helps a model trained to predict M3. The nine-field model still forecasts the plasma state more accurately.** The control beat each variant on all 16 simulations at reset and on the four-step mean. At +8 µs it won 63 of 64 paired comparisons. Those comparisons share the same 16 simulations, not 64 independent trials.

All models reached 400,000 updates. For each, the minimum full validation reset error occurred at the actual terminal checkpoint. The four new fits used 165.92 optimizer GPU-hours combined. No extra fit or checkpoint selection based on transport.

| Common-nine standardized MSE | Train reset | Valid reset | +2 µs | +4 µs | +6 µs | +8 µs | Four-step mean | GPU-hours |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Nine fields | .002296 | **.002566** | .002566 | .004366 | .007220 | **.011772** | **.006481** | 41.01 |
| Electron M3 | .002506 | .002804 | .002805 | .004959 | .008438 | .014089 | .007573 | 41.52 |
| Ion M3 | .002476 | .002728 | .002728 | .004697 | .007805 | .012653 | .006971 | 41.66 |
| Both M3 | .002568 | .002850 | .002850 | .005051 | .008529 | .013992 | .007605 | 41.56 |
| Supervision only | .002599 | .002879 | .002880 | .005108 | .008520 | .013662 | .007543 | 41.19 |

Train reset covers 173,963 origins, validation reset 12,144. The four leads share 12,096 validation origins; +2 µs omits the last three reset origins per simulation. Compute counts both GPUs per fit, not evaluation or staging. The control is archived.

- **Primary comparison, both vs supervision only.** Observing M3 reduced reset MSE 1.03% (15/16 simulations, 134/144 field–simulation pairs). Only `00255` lost. All eight full scans favored M3 history at reset, each with ≥12 wins. This meets the [predeclared information criterion](PLAN.md#readout-and-decision). The effect changed from −1.04% at +2 µs to −1.12%, +0.10% and +2.42% at the next three leads. At +8 µs, electron M1 rose 3.55% while the other eight fields together fell 0.97%. This does not isolate a causal feedback effect.
- **Auxiliary supervision alone** raised reset MSE 12.22% and +8 µs MSE 16.05% versus the control. Observing both species recovered little of the reset deficit: still +11.07% at reset and +18.85% at +8 µs. No variant meets the forecast requirements for replication.
- **Ion M3 came closest** at +6.32% reset and +7.48% at +8 µs. It improved ion M1 reset error 11.35%, but electron M1 worsened 9.89%. Electron M3 raised common-nine reset error 9.28% and +8 µs error 19.68%. The species effects were not additive: `both − electron − ion + control` averaged −.000116 at reset and −.000978 at +8 µs. The combined penalty was smaller than the sum, not a net improvement.

[![E4-B2 common-nine forecasts and paired M3 history effect](progress.png)](progress.png)

[Scores](progress.csv) · [Paired changes and wins](matched.csv) · [Interaction per simulation](interaction.csv) · [Terminal fields](fields.csv) · [Terminal cases](cases.csv) · [Per-case changes](changes.csv)

### Where M3 history helped

Both vs supervision only, percent change in mean common-nine MSE. Each row averages four simulations. Geometry and power rows reuse cases. Negative favors observing M3. `changes.csv` gives each simulation’s fractional change; these group estimates use ratios of group means instead.

| Group | Reset | +8 µs |
|---|---:|---:|
| κ 1.2, δ −.15 | −1.82% | +1.40% |
| κ 1.2, δ +.15 | −1.09% | +1.07% |
| κ 1.8, δ −.60 | −0.97% | −0.92% |
| κ 1.8, δ +.60 | −0.43% | +10.30% |
| 0.1 MW | −1.34% | −1.46% |
| 0.5 MW | −1.25% | +4.03% |
| 1 MW | −1.38% | +1.08% |
| 5 MW | −0.48% | +3.76% |

Predicting **M3 itself** gives a different result. Observing the extra fields cut ion M3 reset MSE by 28.12% and 32.61% relative to supervision only, but changed both electron M3 errors by less than 0.4%. This does not establish a transport closure. M3 fields never enter the common-nine score.

| M3 reset MSE | Persistence | Single species | Both M3 | Supervision only |
|---|---:|---:|---:|---:|
| Electron parallel | .988560 | .009929 | .010466 | .010466 |
| Electron perpendicular | 1.112447 | .009658 | .010155 | .010193 |
| Ion parallel | .134954 | .001418 | .001870 | .002601 |
| Ion perpendicular | .109484 | .001419 | .001848 | .002742 |

[All M3 scores](m3.csv) · [Forecast reducer](compare.py) · [Per-case reducer](endpoint.py)

## Checkpoint history · not terminal decisions

**2.8M full validation.** The nine-field control won reset and every individual lead against all four variants in all 16 simulations. At +8 µs it scored .012181 vs .014038 (electron), .014593 (ion), .014359 (both) and .014457 (supervision only). Both beat supervision only by 0.93% at reset (16/16) and 0.68% at +8 µs (7/16).

## 29 December · full validation at 2.4M targets

**The nine-field control won reset in all 16 simulations and had the lowest four-step mean.** Electron M3 edged it by 1.17% at +8 µs, but improved only 5/16 simulations. This sixth full scan covers 12,144 reset and 12,096 four-step origins at 300,000 updates (75% of budget).

| Common-nine MSE | Reset | Four-step mean | +8 µs | +8 µs vs control | +8 µs wins |
|---|---:|---:|---:|---:|---:|
| Nine fields | **.002835** | **.008268** | .016024 | — | — |
| Electron M3 | .003074 | .008543 | **.015836** | −1.17% | 5/16 |
| Ion M3 | .003001 | .008596 | .016438 | +2.59% | 3/16 |
| Both M3 | .003125 | .008881 | .016636 | +3.82% | 3/16 |
| Supervision only | .003149 | .008886 | .016496 | +2.95% | 2/16 |

**One field explains the +8 µs lead.** Electron M3 reduced electron M1 error by 5.63% versus the control. Every other field had higher mean error. Together those eight fields were 15.30% worse, with higher error in all 16 simulations. The official score includes all nine fields.

**Both vs supervision only:** observing M3 reduced common-nine reset error by 0.75% (15/16 improved). The reset advantage has held across all six full scans, but the +8 µs effect has changed sign: −18.09% at 2M, +0.85% at 2.4M. These are repeated checkpoints of one seed. Even with M3 history, reset error remained 10.23% above the nine-field control at 2.4M.

**Later fixed monitor · 2.72M.** The control led all three metrics on the 256 fixed origins. At +8 µs, electron M3 trailed by 10.28%, ion by 13.85%, both by 11.13% and supervision only by 8.18%. These short forecasts do not measure autonomous transport.

## 29 December · full validation at 2M targets

**The control led all three metrics.** The two single-species fits narrowed their +8 µs deficits from 56.88% and 28.08% at 1.6M to 1.86% and 2.50% at 2M, respectively.

| Common-nine MSE | Reset | Four-step mean | +8 µs | +8 µs vs control | +8 µs wins |
|---|---:|---:|---:|---:|---:|
| Nine fields | **.003198** | **.009514** | **.018132** | — | — |
| Electron M3 | .003409 | .009902 | .018469 | +1.86% | 2/16 |
| Ion M3 | .003345 | .009830 | .018586 | +2.50% | 3/16 |
| Both M3 | .003481 | .010542 | .020006 | +10.33% | 1/16 |
| Supervision only | .003508 | .012088 | .024424 | +34.70% | 0/16 |

With the same 13 targets, observing M3 reduced reset error by 0.77% (14/16 improved). With feedback, the four-step mean fell 12.79% and +8 µs error fell 18.09% (16/16 improved on both). Supervision only then reduced its own +8 µs error by 32.46% between 2M and 2.4M.

## 29 December · full validation at 1.6M targets

**The nine-field control beat every M3 variant in all 16 simulations at reset and every forecast lead.** This fourth full scan covers 12,144 reset and 12,096 four-step origins. All fits reached 200,000 updates, half the training budget. Positive changes mean higher error than the control.

| Common-nine MSE | Reset | Four-step mean | +8 µs | +8 µs vs control | +8 µs wins |
|---|---:|---:|---:|---:|---:|
| Nine fields | **.003461** | **.010126** | **.019015** | — | — |
| Electron M3 | .003749 | .014185 | .029831 | +56.88% | 0/16 |
| Ion M3 | .003643 | .012069 | .024354 | +28.08% | 0/16 |
| Both M3 | .003781 | .013079 | .026490 | +39.31% | 0/16 |
| Supervision only | .003824 | .012551 | .024692 | +29.85% | 0/16 |

**Holding supervision fixed changes the interpretation.** Both M3 beat supervision only at reset in all four full scans so far. At 1.6M the reduction was 1.13% (15/16 improved). But at +8 µs the comparison reversed: error rose 7.28% (only 2/16 improved). Electron M1 accounted for 99.01% of that gap. The +8 µs comparison includes predicted feedback as well as the different starting histories.

Since 1.2M, the control reduced +8 µs MSE by 18.22% across all 16 simulations. Electron M3 and ion M3 both improved reset error by more than 11%, but their mean +8 µs errors rose 5.42% and 1.78%, respectively.

**Later fixed monitor · 1.68M.** The control still led all three aggregate metrics on the 256 fixed origins. The +8 µs gaps narrowed to 15.81% (electron), 16.76% (ion), 18.77% (both) and 17.65% (supervision only). Electron M3’s +8 µs error fell 26.68% from its own 1.6M fixed monitor. The size of the halfway deficit is not stable. Autonomous transport remains untested.

## 29 December · full validation at 1.2M targets

**The control regained the lead on all three metrics.** Ion M3 was closest at +8 µs, but beat the control in only 4/16 simulations. None of the other variants won a simulation at this lead.

| Common-nine MSE | Reset | Four-step mean | +8 µs | +8 µs vs control | +8 µs wins |
|---|---:|---:|---:|---:|---:|
| Nine fields | **.003919** | **.012231** | **.023252** | — | — |
| Electron M3 | .004233 | .014410 | .028297 | +21.70% | 0/16 |
| Ion M3 | .004130 | .012657 | .023928 | +2.91% | 4/16 |
| Both M3 | .004320 | .014686 | .028682 | +23.35% | 0/16 |
| Supervision only | .004351 | .015627 | .031070 | +33.62% | 0/16 |

Both M3 beat supervision only by 0.70% at reset (12/16 improved), 6.02% on the four-step mean and 7.68% at +8 µs (13/16 improved on each). The reset gain was smaller than at 400k or 800k.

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

Every fit uses the six-block FAFT zero-shift XL, eight history slots, global physical batch eight, seed 17 and a budget of 400,000 AdamW updates (3.2M examples). Uniform sampling from frame 1. No startup reweighting, kinetic snapshots, future observations or sealed tests. The four new fits shared one node, two H100s per fit. Only the extra patch projections differ from the 28,049,704-parameter control.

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

## Completion and archive

Four independent fits, 64 cold and 64 warm rollouts, 56,960 autonomous predictions. No numerical stops. The private archive `e4/b2-xl-01/` contains 3,844 objects (93,356,735,521 bytes). The audit reconciled the complete ledger and object versions, 3,549 smaller artifacts, 160 recovery links, 64 cold reports and all 64 warm prediction files. Two independent builds reproduced the same tables and plots. The reducer remeasured warm validity and correction from saved predictions. No cold prediction bodies were needed for the local reduction.

The worker and independent shutdown guardian were removed, including their disks, IPs, security groups and temporary watchdog IAM. Independent verification finished after 23.44 hours, within the 36-hour scope. Estimated leases €597.40 + €1.26 = **€598.66** against a €1,200 campaign cap. This is not an invoice and excludes retained storage and tax.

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
