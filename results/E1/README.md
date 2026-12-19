# E1 · Axial-T

**Closed · [C=4, B=4 reference](closeout.md)** · [H=1 training only; longer leads for evaluation](closeout.md#why-h1-only) · H=1 validation MSE 0.015903 vs 0.160757 matched persistence, 90.11% lower. [Frozen configuration](reference.json) · [Context results](context-scan.md) · [Scale and E2 schedule](closeout.md#next-comparison--eight-new-fits)

[**What the model sees**](training-data.md) · Tokamak cutaway, 3D grid, nine fields and autoregressive feedback. [Open PNG](training-data.png)

[**Spatial mixers**](spatial-mixers.md) · Axial-T, FNO, AFNO and SFNO. How to handle field-line winding and open boundaries at the same spatial weight budget.

- **[H=1 forecast](h1.md)** · 0.021676 full validation MSE at +2 µs, 86.37% below persistence.
- **[Paired H=4 fits](h4.md)** · 0.058961 vs 0.082511 at +8 µs for H=1 → H=4 vs direct H=4. The first path used twice as many predicted training frames. [Complete +8 µs replay](lead4.md) · [Log-scale comparison](lead4-overlay.png)
- **[Matched training work](direct200.md)** · compare the curriculum with fresh direct H=4 and H=8 models at 200,000 predicted frames each. [Train and validation curves](direct200-loss.png) · [Data](direct200-loss.csv) · [Plot code](direct200_loss.py)
- **[Direct H=1 at 200k](h1-200k.md)** · 50,000 updates at batch 4, with both reset and free four-step scoring throughout training.
- **[H=1 context and batch scans](scans.md)** · compare settings 4, 8, 16 and 32 with matched origins within each scan. Both size-32 fits stopped early. [**All seven context curves**](context-curves.png) · [One-, two- and three-frame extension](short-context.md) · [Batch results](batch-scan.md) · [Plot code](scan_loss.py)

## First shared checkpoint · 4,000 predicted frames

Fixed windows, not full validation. H=1 loss measures the reset forecast. H=4 loss averages four forecasts without further observations. The +8 µs column uses the fourth forecast only.

| Training path | Updates | H=1 train | H=1 valid | H=4 train | H=4 valid | Valid +8 µs |
|---|---:|---:|---:|---:|---:|---:|
| Direct H=1 | 1,000 | 0.084270 | 0.083650 | 0.097675 | 0.096675 | 0.109277 |
| Direct H=4 | 125 | 0.215523 | 0.221603 | 0.214455 | 0.218918 | 0.220903 |
| Direct H=8 | 125 | 0.248117 | 0.254861 | 0.242890 | 0.248006 | 0.248011 |
| H=1 → H=4, still in H=1 | 1,000 | 0.080950 | 0.079561 | 0.096383 | 0.094419 | 0.109270 |

At this point direct H=1 has completed warmup. Direct H=4 and H=8 are only halfway through warmup, with one eighth as many optimizer updates. The original H=1 stage used a shorter schedule. These early differences do not establish which path wins at 200k frames.

## Direct H=4 vs H=8 · matched checkpoints

![H=1 reset, four-step mean and fourth-step train and validation MSE against training compute](direct200-loss.png)

Color identifies the training horizon. Each panel evaluates **both** models on the same task. The first panel resets history for each +2 µs forecast. The second averages four predictions made without further observations. The third uses only the last of those predictions. Solid and dashed curves use fixed validation and training windows respectively. The horizontal axis counts predicted training frames, not updates or GPU time.

## Historical pilot checks · before training

18 December 2026 · [Plan](PLAN.md) · [RTX 4500 benchmark](rtx4500.md) · [Code and reproduction](../../e1/README.md) · [Protocol](../../PROTOCOL.md#e1--first-forecast-with-axial-t)

**A forecast with zero binormal fluctuations cuts next-frame MSE by 50.94% on train8.** It beats full persistence in all eight pilot runs. This is a diagnostic on one training shape group, not a validation result and not a trained model. It shows why beating persistence alone cannot establish that a model predicts turbulence.

## What the two forecasts copy

At each eligible origin, persistence repeats the last true frame. The second forecast repeats only that frame’s mean over the binormal coordinate `y`, separately for every field, radial cell and parallel cell. It broadcasts that mean back over `y`. No future value is used. Both forecasts are scored against the **complete** next frame, without clipping or masking.

| Nine-field MSE at +2 µs | MSE | Relative to persistence |
|---|---:|---:|
| Persistence | 0.17249349 | 1.0000× |
| Last binormal mean only | 0.08462202 | 0.4906× |
| Axial-T | Not trained | — |

The mean and fluctuation parts of the error are orthogonal. Persistence incurs 0.005014 from changing binormal means and 0.167480 from changing fluctuations. The latter accounts for **97.09%** of total MSE. Erasing fluctuations replaces the fluctuation error with the target fluctuation power. Directly constructing the mean-only forecast and scoring it agreed with this decomposition to 1.12 × 10⁻¹⁶ absolute MSE per field.

| Field | Persistence | Mean only | Share of persistence MSE | Fluctuation correlation | Last RMS | Next RMS |
|---|---:|---:|---:|---:|---:|---:|
| `elc_M0` | 0.022127 | 0.012049 | 1.43% | 0.0731 | 0.1086 | 0.1087 |
| `ion_M0` | 0.032442 | 0.017044 | 2.09% | 0.0395 | 0.1291 | 0.1292 |
| `elc_M1` | 1.232017 | 0.545075 | 79.36% | −0.1448 | 0.7085 | 0.7090 |
| `ion_M1` | 0.122151 | 0.075628 | 7.87% | 0.1997 | 0.2702 | 0.2704 |
| `elc_M2par` | 0.013641 | 0.006120 | 0.88% | −0.1033 | 0.0758 | 0.0759 |
| `ion_M2par` | 0.033676 | 0.016071 | 2.17% | −0.0395 | 0.1230 | 0.1231 |
| `elc_M2perp` | 0.019170 | 0.008602 | 1.23% | −0.1022 | 0.0907 | 0.0907 |
| `ion_M2perp` | 0.029216 | 0.014273 | 1.88% | −0.0196 | 0.1168 | 0.1169 |
| `phi` | 0.048001 | 0.066738 | 3.09% | 0.6745 | 0.2142 | 0.2144 |

The last three columns compare the true last and next frames after removing each frame’s own binormal mean. Correlation is the normalized inner product over cells and eligible origins within a run. RMS is in training standard deviations. Average each statistic equally across runs. Correlation for a zero-fluctuation forecast is undefined, not zero.

Electron M1 fluctuations alone contribute **77.86% of persistence error**. Removing electron M1 fluctuations accounts for 86.86% of the net reduction. Potential behaves differently: its fluctuations have correlation 0.6745 and erasing them increases its error. Low correlation at a fixed cell need not mean unpredictable motion. Advection can move a coherent structure between saved frames.

**Implication for E1:** keep the prescribed objective and persistence comparison. Also show the mean-only diagnostic, fluctuation correlations and predicted versus true RMS for each field. A model that reduces loss by suppressing fluctuations should be distinguishable from one that tracks them. Recompute the diagnostic with train32 scales on validation; 0.4906× is not a selection threshold. The Local-T comparison remains open.

## Independent verification

- Read only verified pilot exports, never raw archives. Check the split, per-object SHA-256, controls, two native clocks, solver revisions and field/component/unit labels. Assemble eight moments and potential on the 36 × 24 × 16 grid.
- Fit population statistics on all 4,734 training frames, each cell once, in float64. Score 4,670 eligible next frames after eight consecutive inputs. Include all eight revision-switch transitions; they contribute 0.134% of total persistence MSE.
- Compare the independent results with stored reference sums **after scoring**. All 72 run/field losses matched within 8.89 × 10⁻¹⁶ absolute MSE. Maximum top-ten transition share: 0.05653% of a run/field SSE.
- Eligible origins at H = 1, 4, 16, 64: 4,670 / 4,646 / 4,550 / 4,166. These counts describe overlapping windows, not independent samples.
- The six-block model has **3,618,696 trainable parameters**. One real CPU forward/backward pass, without optimizer updates, produced finite gradients on all 143 parameter tensors. Synthetic checks cover axis order, attention support, causal masking, rollout gradients, activation recomputation, optimizer resume and split isolation. See the [GPU precision, throughput and memory checks](rtx4500.md). The later [validation scorecard](closeout.md) supersedes this pilot.

## E1.2 · First GPU attempt, 18 December

**No GPU measurement.** The [probe](../../e1/forecast/probe.py) at revision `def9499` targeted one dedicated RTX PRO 6000 Blackwell (96 GB) in Paris. The provider reported a running instance but the guest never published its SSH host fingerprint. TCP 22 refused the connection and the serial console showed no guest output. One reboot under the same deadline did not restore access. These observations do not identify a root cause.

No deployment, input transfer, GPU update or checkpoint occurred. Do not count the lease as training time. Independent inventory checks confirmed removal of the exact server, 80 GB root disk, temporary IPv4 and security group. Creation through cleanup took 939 s, conservatively **€0.76** before tax at €2.8954/hour including storage and IP. A separately approved [RTX 4500 probe](rtx4500.md) subsequently passed at all four horizons.

Pilot-only normalization and smoke-test state must not enter the full fit. Private inputs, digests and checkpoints remain outside Git. See [source attribution and use conditions](../E0/README.md). Scientific working notes, not a publication or derivative data release. Author clearance remains unconfirmed.
