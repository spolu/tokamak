# E5 · Deep XL: MSE vs relative L2

**Completed 29 December 2026. Relative L2 won short forecasts and improved warm transport. MSE sustained cold particle flux in more simulations. Neither fit passed the physical screen.**

[Figure 11 radial curves](fig11/README.md) · [All 12 panels (PDF)](fig11/fig11.pdf) · [Autonomous physics](physics/README.md) · [Signed flux by run](physics/flux.png) · [5 MW histories](physics/five-mw.png) · [Final forecast comparison](final.png) · [Training curves](progress.png) · [Compute comparison](compute.png)

**Design fixed before preflight.** Two freshly initialized FAFT zero-shift models trained on the same ordered examples. Only the loss differed. No transfer from prior fits.

| Fit | Training loss | History | Physical batch | GPUs | Targets |
|---|---|---:|---:|---:|---:|
| `dxl-mse` | Standardized MSE | 8 | 8 | 0–3 | 3.2M |
| `dxl-relative` | Per-field relative L2 | 8 | 8 | 4–7 | 3.2M |

## What changed when the models ran without resets?

Both fits completed 16 cold and 16 warm trajectories, **64 total**, using the terminal checkpoints. At 800–998 µs both retained at least half the archived turbulent particle flux at the separatrix in every simulation. In the final 200 µs, MSE still met that threshold in 16/16 and relative L2 in 14/16. Both were within 20% in just 8/16. Half-flux retention is not a test of accuracy.

[![Cold and warm separatrix flux compared with Gkeyll](physics/flux.png)](physics/README.md)

**The two 5 MW cases at κ=1.2 explain the difference.** Relative L2’s cold flux went from 148% and 159% of Gkeyll to about −2% in both. Mean electron density rose above seven times the reference. At the same final timestamps, warm forecasts retained 108% and 76%. [See when the flux collapsed](physics/five-mw.png).

| Terminal physics | MSE | Relative L2 |
|---|---:|---:|
| Complete final cold radial profiles | 10/16 | 7/16 |
| Whole cold trajectories passing grid limits | 0/16 | 0/16 |
| Warm median radial particle-flux error | 17.9% | 13.0% |
| Warm median radial ion heat-flux error | 50.6% | 36.7% |
| Warm fluctuation power checks | 18/21 | 21/21 |
| Warm physical passes | 0/16 | 1/16 |
| Mean cold Tᵢ response to 0.1 → 1 MW (Gkeyll +59.35 eV) | +9.44 eV | +21.95 eV |

Both fits underestimated the mean heating response. Neither resolved the observed ion-temperature hole in `00252`. Nonpositive density blocks too many final cold radial profiles to rank the fits on radial error. [Physical checks, shaping, heating and missing support](physics/README.md) · [Summary table](physics/terminal.csv)

## 29 December · final full validation at 3.2M targets

**Relative L2 beat MSE in all 16 simulations at every forecast lead.** It reduced +8 µs error by 24.97% and won all 144 field-by-simulation comparisons at that lead. Both fits completed 400,000 updates on the same ordered draws. This eighth full scan covers 12,144 reset and 12,096 four-step origins. These are paired validation results from one seed, not blind tests or evidence of sustained transport.

| Standardized MSE | MSE fit | Relative L2 fit | Change | Relative L2 wins |
|---|---:|---:|---:|---:|
| Reset, +2 µs | .002912 | .002602 | −10.65% | 16/16 |
| Four-step mean | .007053 | .005496 | −22.07% | 16/16 |
| Fourth step, +8 µs | .012646 | .009488 | −24.97% | 16/16 |

[![Final Deep XL validation error and paired wins at each lead](final.png)](final.png)

[Per-run leads](final.csv) · [Figure source](first.py) (`--final`) · [Training curves](progress.png) · [Compute comparison](compute.png) · [Paired changes](matched.csv)

**Best reset and best fourth step came at different checkpoints.** Both fits reached their minimum full reset error at 2.4M targets (.002669 for MSE, .002576 for relative L2). By 3.2M, reset error had risen 9.10% and 1.02%, respectively, while +8 µs error fell 16.62% and 18.73%. Both reached their lowest full +8 µs errors at 3.2M. Both fits stopped at the update budget and replayed those terminal checkpoints.

The reset change since 2.4M came from the binormal mean. Its error rose 30.55% for MSE and 14.51% for relative L2, while fluctuation error fell 8.71% and 14.24%. Reset error improved at κ=1.2 in both fits but worsened at κ=1.8. Elongation and absolute triangularity vary together.

| Geometry (κ, δ) | +8 µs MSE fit | +8 µs relative L2 fit | Change | Relative L2 wins |
|---|---:|---:|---:|---:|
| 1.2, −0.15 | .013350 | .009586 | −28.20% | 4/4 |
| 1.2, +0.15 | .015079 | .011709 | −22.35% | 4/4 |
| 1.8, −0.60 | .012808 | .009499 | −25.84% | 4/4 |
| 1.8, +0.60 | .009349 | .007159 | −23.42% | 4/4 |

**Compute.** The MSE and relative L2 fits used 138.252 and 138.076 optimizer GPU-hours at 25.72 and 25.75 targets/s. Against the [six-block XL C8 startup fit](../startup/README.md#final-forecasts--32m-targets) with the same draws and objective, Deep XL relative L2 cut reset error by 1.09% and +8 µs error by 23.26% at 3.36× the optimizer GPU-hours. That historical comparison also changes width, topology and numerical policy; it does not isolate depth.

**Full training scans.** Across 173,963 training reset origins, MSE scored .001493 and relative L2 scored .001160. Full validation / training ratios were 1.95× and 2.24× respectively. The electron first parallel velocity moment and electrostatic potential together accounted for 98.9% and 98.8% of the respective gaps. These full scans differ from the fixed training monitors in the plot. [All scores](progress.csv)

**Closeout.** The private archive `e5/deep-xl-01` retains 1,926 objects (108,818,127,984 bytes). The audit checked the complete inventory, 80 recovery links, 1,777 smaller artifacts and 32 warm prediction files. It verified the stored versions and sizes of checkpoint and cold prediction files against the ledger without downloading all those bodies again. Two builds produced byte-identical tables and plots. A separate check reconciled the tables with the archived diagnostics. The worker and guardian, their dedicated disks, IPs, security groups and temporary watchdog access were independently verified absent. Estimated combined leases: €964.82, excluding shared storage and tax.

## 29 December · full validation at 2.8M targets

**Relative L2 beat MSE in all 16 simulations at +4, +6 and +8 µs.** Both fits reached their best full-validation four-step and +8 µs scores, but their reset errors rose slightly. This seventh scan covers 12,144 reset and 12,096 four-step origins at 350,000 updates per fit (87.5% of budget).

| Standardized MSE | MSE fit | Relative L2 fit | Change | Relative L2 wins |
|---|---:|---:|---:|---:|
| Reset, +2 µs | .002709 | .002603 | −3.90% | 11/16 |
| Four-step mean | .007044 | .005758 | −18.26% | 16/16 |
| Fourth step, +8 µs | .012887 | .010087 | −21.73% | 16/16 |

Since the 2.4M full scan, +8 µs error fell 15.03% for MSE and 13.60% for relative L2. At 2.8M, relative L2 won all 128 moment-field comparisons at +8 µs and 12 of 16 for electrostatic potential. Its mean potential error was 5.77% lower at +8 µs but 12.53% higher at reset.

| Geometry (κ, δ) | +8 µs MSE fit | +8 µs relative L2 fit | Change | Relative L2 wins |
|---|---:|---:|---:|---:|
| 1.2, −0.15 | .013848 | .010359 | −25.19% | 4/4 |
| 1.2, +0.15 | .015699 | .012204 | −22.27% | 4/4 |
| 1.8, −0.60 | .012088 | .009989 | −17.36% | 4/4 |
| 1.8, +0.60 | .009912 | .007795 | −21.37% | 4/4 |

**Reset error rose 1.47% for MSE and 1.05% for relative L2 since 2.4M.** Both improved by about 7% at κ=1.2 but worsened at κ=1.8 (MSE +7.39%, relative L2 +5.62%). For MSE, potential was the only field whose mean reset error increased. For relative L2, only the electron first parallel velocity moment (`elc_M1`) increased. One rise does not trigger early stopping. The terminal evaluation will use the actual stopping checkpoint, not the best reset checkpoint.

Fixed training reset MSE was .001885 for MSE and .001486 for relative L2. Optimizer time was 120.969 and 120.812 GPU-hours respectively. Autonomous transport remains untested. [Training curves](progress.png) · [Compute comparison](compute.png) · [Paired changes](matched.csv)

## 28 December · full validation at 2.4M targets

**Relative L2 regained the four-step lead in full validation, winning all 16 simulations.** At +8 µs it went from 20.66% higher error than MSE at 2M to 23.02% lower at 2.4M. Both fits reached their best full-validation scores so far at 300,000 updates (75% of budget). This sixth scan covers 12,144 reset and 12,096 four-step origins.

| Standardized MSE | MSE fit | Relative L2 fit | Change | Relative L2 wins |
|---|---:|---:|---:|---:|
| Reset, +2 µs | .002669 | .002576 | −3.50% | 9/16 |
| Four-step mean | .007863 | .006349 | −19.26% | 16/16 |
| Fourth step, +8 µs | .015167 | .011675 | −23.02% | 15/16 |

Since the 2M full scan, +8 µs error fell 43.90% for relative L2 and 12.06% for MSE. Both improved on all 16 simulations. At κ=1.8, δ=+0.60, relative L2’s error fell 64.40%, reversing its 98.45% deficit to a 6.27% advantage. Only `00255` still favored MSE at +8 µs, by 1.64% relative to the MSE fit.

| Geometry (κ, δ) | +8 µs MSE fit | +8 µs relative L2 fit | Change | Relative L2 wins |
|---|---:|---:|---:|---:|
| 1.2, −0.15 | .016703 | .011935 | −28.55% | 4/4 |
| 1.2, +0.15 | .019305 | .014243 | −26.22% | 4/4 |
| 1.8, −0.60 | .014051 | .010579 | −24.71% | 4/4 |
| 1.8, +0.60 | .010607 | .009942 | −6.27% | 3/4 |

MSE won at reset in seven of the eight κ=1.8 simulations. By +4 µs, relative L2 won all 16 simulations. At +8 µs, relative L2 reduced mean error on all eight moment fields, but its potential error was 11.34% higher. The electron first parallel velocity moment (`elc_M1`) accounted for 83.85% of the net +8 µs gap. Autonomous transport remains untested.

On the separate fixed training monitor, reset MSE was .002224 for MSE and .001883 for relative L2. Optimizer time was 103.681 and 103.548 GPU-hours respectively. [Training curves](progress.png) · [Compute comparison](compute.png) · [Paired changes](matched.csv)

## 28 December · full validation at 2M targets

**MSE leads the four-step mean and +8 µs error for the first time in five full scans.** Relative L2 still leads at reset. Both fits completed 250,000 updates (62.5% of budget). This scan covers 12,144 reset and 12,096 four-step origins across 16 simulations. Change is relative L2 versus MSE; positive means higher error.

| Standardized MSE | MSE fit | Relative L2 fit | Change | Relative L2 wins |
|---|---:|---:|---:|---:|
| Reset, +2 µs | .002987 | .002723 | −8.83% | 12/16 |
| Four-step mean | .009017 | .009729 | +7.90% | 11/16 |
| Fourth step, +8 µs | .017247 | .020811 | +20.66% | 6/16 |

Since the 1.6M full scan, MSE reduced +8 µs error by 27.46%, improving all 16 simulations. Relative L2 improved reset error by 4.53% but its +8 µs error rose 19.02%, worsening in 13 simulations. On the four-step panel, relative L2’s mean error was 8.89% and 10.67% lower at +2 and +4 µs, then 1.55% and 20.66% higher at +6 and +8 µs.

**Four simulations account for 97.21% of the net +8 µs gap.** At κ=1.8, δ=+0.60 (`00252`–`00255`), relative L2 went from 27.41% lower mean error at 1.6M to 98.45% higher at 2M. It lost at all four powers. The other 12 simulations together had 0.72% higher error with relative L2.

| Geometry (κ, δ) | +8 µs MSE fit | +8 µs relative L2 fit | Change | Relative L2 wins |
|---|---:|---:|---:|---:|
| 1.2, −0.15 | .018499 | .017505 | −5.37% | 4/4 |
| 1.2, +0.15 | .020542 | .021903 | +6.63% | 1/4 |
| 1.8, −0.60 | .015876 | .015906 | +0.19% | 1/4 |
| 1.8, +0.60 | .014074 | .027929 | +98.45% | 0/4 |

Across all 16 simulations at +8 µs, relative L2 had 28.46% higher error on the electron first parallel velocity moment (`elc_M1`) but 3.33% lower error on the remaining eight fields combined. These short forecasts do not establish whether the reversal will persist or which fit sustains autonomous transport.

On the separate fixed monitor, +8 µs error rose 5.23% for MSE and 57.76% for relative L2 since 1.92M. Fixed training reset MSE was .002588 and .002227 respectively. Optimizer time was 86.392 and 86.284 GPU-hours. [Training curves](progress.png) · [Compute comparison](compute.png) · [Paired changes](matched.csv)

## 28 December · full validation at 1.6M targets

**Halfway through training, relative L2 reduced +8 µs error by 26.46% and won 15 of 16 simulations.** Both fits reached their best full-validation scores so far on all three metrics. This fourth scan covers 12,144 reset and 12,096 four-step origins at 200,000 updates per fit. Autonomous transport remains untested.

| Standardized MSE | MSE fit | Relative L2 fit | Change | Relative L2 wins |
|---|---:|---:|---:|---:|
| Reset, +2 µs | .003470 | .002852 | −17.79% | 16/16 |
| Four-step mean | .011924 | .008822 | −26.01% | 15/16 |
| Fourth step, +8 µs | .023778 | .017485 | −26.46% | 15/16 |

Since the 1.2M full scan, +8 µs error fell 25.78% for MSE and 29.47% for relative L2. Each fit improved on 15 simulations. Relative L2’s advantage widened from 22.62% to 26.46% at +8 µs even as its reset advantage narrowed from 22.33% to 17.79%.

At +8 µs, relative L2 reduced mean error by 26.15% at κ=1.2 and 26.87% at κ=1.8. Only `00253` (κ=1.8, δ=+0.60, 0.5 MW) favored MSE: relative L2 had 8.88% higher error there. The electron first parallel velocity moment (`elc_M1`) accounted for 71.01% of the aggregate gap. The other eight fields together had 32.37% lower error with relative L2.

On the separate 256-origin fixed monitor, the +8 µs advantage narrowed from 46.61% at 1.52M to 24.92% at 1.6M. MSE error fell 27.19% while relative L2 error rose 2.39%. Fixed training reset MSE was .003149 for MSE and .002533 for relative L2. Optimizer time was 69.103 and 69.020 GPU-hours respectively. [Training curves](progress.png) · [Compute comparison](compute.png) · [Paired changes](matched.csv)

## 28 December · full validation at 1.2M targets

**Relative L2 still led on all three metrics, but its +8 µs advantage narrowed from 42.21% to 22.62%.** Both fits completed 150,000 updates (37.5% of budget). The third full evaluation covers 12,144 reset and 12,096 four-step origins across the same 16 simulations.

| Standardized MSE | MSE fit | Relative L2 fit | Change | Relative L2 wins |
|---|---:|---:|---:|---:|
| Reset, +2 µs | .004221 | .003278 | −22.33% | 16/16 |
| Four-step mean | .016011 | .011938 | −25.44% | 16/16 |
| Fourth step, +8 µs | .032036 | .024790 | −22.62% | 15/16 |

Since the 800k full validation, the MSE fit reduced +8 µs error by 22.82%, improving 15/16 simulations. Relative L2 reduced reset error by 14.00% but its +8 µs error rose 3.36%, improving only 7/16. That increase came from the κ=1.2 group (+7.89%); error fell 2.50% at κ=1.8.

Relative L2 beat MSE at +8 µs in all four cases at each of 0.1, 0.5 and 1 MW. At 5 MW it won three of four, with 0.50% higher error in `00255`. The electron first parallel velocity moment accounted for 70.19% of the aggregate gap; relative L2 also lowered error across the other eight fields combined by 29.25%. These are short forecasts, not autonomous transport measurements.

Optimizer time was 51.823 GPU-hours for MSE and 51.757 for relative L2. On the separate fixed training monitor, reset MSE was .003962 and .003024 respectively. [Training curves](progress.png) · [Compute comparison](compute.png) · [Paired changes](matched.csv)

## 28 December · full validation at 800,000 targets

**Relative L2 won every forecast lead in all 16 simulations for the second full evaluation in a row.** At +8 µs, it reduced error for all nine fields in each simulation. Both fits completed 100,000 updates (25% of budget). This comparison covers 12,144 reset and 12,096 four-step origins. The 144 field-by-simulation comparisons are not independent trials.

| Standardized MSE | MSE fit | Relative L2 fit | Change | Relative L2 wins |
|---|---:|---:|---:|---:|
| Reset, +2 µs | .005173 | .003812 | −26.31% | 16/16 |
| Four-step mean | .020255 | .012363 | −38.96% | 16/16 |
| Fourth step, +8 µs | .041506 | .023986 | −42.21% | 16/16 |

Both fits improved on every simulation at every lead since the 400k full evaluation. At +8 µs the MSE fit improved faster (44.92% vs 34.15%), narrowing relative L2’s advantage from 51.67% to 42.21%. The electron first parallel velocity moment (`elc_M1`) accounted for 70.62% of the remaining gap. The other eight fields together had 50.60% lower MSE with relative L2.

The +8 µs improvement ranged from 15.52% to 54.88% across simulations. Mean reductions were 39.44% at κ=1.2 and 45.43% at κ=1.8. These short forecasts do not establish which loss better sustains autonomous transport.

Optimizer time was 34.544 GPU-hours for MSE and 34.499 for relative L2. On the separate fixed training monitor, reset MSE was .005024 and .003641 respectively. [Training curves](progress.png) · [Compute comparison](compute.png) · [Paired changes](matched.csv)

## 27 December · first full validation at 400,000 targets

**Relative L2 more than halved +8 µs MSE and won all 16 simulations at every lead.** Both fits completed 50,000 updates (12.5% of budget). This first full evaluation covers 12,144 reset and 12,096 four-step origins. The two fits used 17.269 and 17.245 optimizer GPU-hours respectively. Autonomous transport remains untested.

| Standardized MSE | MSE fit | Relative L2 fit | Change | Relative L2 wins |
|---|---:|---:|---:|---:|
| Reset, +2 µs | .007013 | .005273 | −24.81% | 16/16 |
| Four-step mean | .035525 | .018613 | −47.61% | 16/16 |
| Fourth step, +8 µs | .075356 | .036422 | −51.67% | 16/16 |

On the four-step panel, relative L2 lowered MSE by 24.83%, 37.53%, 48.49% and 51.67% at +2, +4, +6 and +8 µs. At +8 µs, the reduction ranged from 32.91% to 64.85% across simulations. Mean error fell 46.84% at κ=1.2 and 56.57% at κ=1.8. Both 5 MW cases at κ=1.2 now favor relative L2, reversing the earlier fixed-monitor result.

**The first parallel velocity moment of the electrons (`elc_M1`) accounts for 85.17% of the +8 µs gap.** Relative L2 reduced its full-validation MSE from .558135 to .259688. The other eight fields together also improved by 43.27% (.015008 to .008514). Relative L2 won 143 of the 144 field-by-simulation comparisons at this lead. Those comparisons share the same 16 simulations.

[![Deep XL fixed validation and training monitors](progress.png)](progress.png)

**Why did the gap widen?** On the same 256 fixed validation origins from 320k to 400k targets, the MSE fit improved reset error by 10.60% but worsened +8 µs error by 36.91% (.054574 → .074715). Its `elc_M1` error rose from .367438 to .553336 while the other eight fields improved 3.74% in aggregate. The relative fit improved +8 µs error by 25.12% (.048412 → .036250). The first full evaluation confirms the gap at 400k, not whether it will persist.

Lines show fixed monitors; dots show full validation. Fixed training reset MSE at 400k was .006983 for MSE and .005152 for relative L2. The full training scan runs only at termination. [Compute comparison](compute.png) · [Scores](progress.csv) · [Paired changes](matched.csv)

## 27 December · first fixed monitor at 80,000 targets

**Relative L2 reduced reset MSE by 7.17% but had almost no advantage at +8 µs.** Both fits had completed 10,000 updates (2.5% of budget). This is one checkpoint on 256 fixed validation origins, not full validation or autonomous transport.

| Standardized MSE | MSE fit | Relative L2 fit | Change | Relative L2 wins |
|---|---:|---:|---:|---:|
| Reset, +2 µs | .019313 | .017928 | −7.17% | 13/16 |
| Four-step mean | .059715 | .058459 | −2.10% | 10/16 |
| Fourth step, +8 µs | .104814 | .104730 | −0.08% | 9/16 |

[![Error at each lead on the four-step validation panel](first.png)](first.png)

The four-step panel uses the same origins at every lead. Its first lead differs from the separate reset panel. At +8 µs, relative L2 reduced mean error by 3.30% in the eight κ=1.2 cases but raised it by 3.24% in the eight κ=1.8 cases. Elongation and absolute triangularity vary together.

Training reset MSE on the fixed training panel was .019469 for MSE and .017632 for relative L2. Optimizer time was 3.448 and 3.444 GPU-hours respectively. Independent readback verified both recovery checkpoints, all 371 optimizer clocks per model and exact sampler continuation through the next 10,000 updates.

[Monitor scores](progress.csv) · [Paired changes](matched.csv) · [Per-run leads](first.csv) · [Figure source](first.py)

## 27 December 2026 · production launched at 15:55 CET

Both groups passed the concurrent train220 preflight. The controller admitted two fresh training processes on the original 4+4 layout. [Deployment revision](https://github.com/spolu/tokamak/commit/ebbaa3f0242a689e303987511f07820060db0086) · [Paired forecast reducer](compare.py) · [Terminal physics reducer](endpoint.py)

| Per four-H100 group | MSE | Relative L2 |
|---|---:|---:|
| Training targets/s | 25.71 | 25.81 |
| Scoring predictions/s | 79.89 | 80.16 |
| Peak allocated GiB/rank after warmup | 18.72 | 18.72 |
| Save, upload and readback, s | 9.50 | 9.98 |
| BF16 vs FP32 loss difference | 0.01713% | 0.00329% |
| Gradient cosine | 0.99998462 | 0.99997985 |
| Largest weight change vs uninterrupted update after restore | 0 | 0 |

Both groups matched the same initial parameter fingerprint, the first 108 global draws, and every replay stage. The input check covered 220 training and 16 validation simulations. Scales, calibration and persistence matched the earlier E5 controls. An independent serial replay of the entire planned sampler matched all 40 intervals of the [XL C8 startup run](../startup/README.md).

The slower group projected **41.97 hours** from admission including a 5% training allowance, 20% scoring allowance, measured checkpoint time and two hours for replay and overhead. There were 46.49 hours to the job cutoff. This is an admission estimate, not actual elapsed time. The groups run concurrently. These measurements do not establish single-GPU scaling or model quality.

## Matched design

- 12 blocks, width 736, 23 temporal heads, 384 spatial channels, 2,656 hidden MLP units. **96,005,032 parameters**, 0.049% above six-block XXL (95,958,088). Simply doubling the depth of width-544 XL would give 55,948,648. This is not the 191.6M-parameter Deep XXL.
- Both fits use identical seed-17 initialization and [XL C8 startup draws](../startup/README.md#paired-draws): sample runs uniformly, then keep the ordinary target 85% of the time, choose frames 1–100 with 10% or 1–20 with 5%. Two RNG streams. Missing inputs are literal zeros after normalization. Geometry, controls and observed G₀ are real.
- Available train220 only, fixed training scales, nine fields. Two physical examples per rank; one synchronized AdamW update per eight examples. 400,000 updates, 8,000 warmup, peak LR 0.0004242640687119285, cosine to 10%, decay 0.01. BF16 autocast, FP32 parameters and losses. No gradient accumulation, recomputation, clipping, masking or rollout loss.
- MSE averages squared error across the standardized output. Relative L2 averages each sample and field’s spatial error norm divided by its standardized target norm plus 10⁻⁶. Compare both by standardized MSE, **not** by their differing optimization losses.
- One seed per fit. No sealed tests. The matched pair tests loss, not depth or the independent effect of context length. Earlier XXL MSE and relative models used different batch sizes, training exposures, sampling or architectures.

## Gates and measurements

One eight-H100 SXM node, two concurrent four-rank groups. Preflight both objectives independently on the real train220 path. Check all padded positions. For FP32 parity, evaluate four strided pairs without DDP and explicitly average their losses and gradients. Compare with BF16 DDP using contiguous pairs of the same eight examples. Require ≤2% loss discrepancy and ≥0.98 gradient cosine. Verify seed fingerprints against an independent CPU initialization and the historical six-block XXL control.

Discard eight warmup updates and time 100 synchronized updates per group. Measure evaluation, checkpoint publication and readback. Require peak allocation below 90%, exact next draw, LR and update on restore, and matching replay fingerprints before and after the optimizer step. Use strict deterministic algorithms in both phases. Start fresh production processes only if both groups pass and the slower group fits the remaining time and spending limits. Never retain probe updates.

Check training draws and save recovery state every 10k updates. Report fixed monitors separately from full validation every 50k updates (12,144 reset and 12,096 four-step origins). Preserve the [E5 stopping rule](../PLAN.md). Report minimum and actual terminal scores. Scan all 173,963 training reset origins at termination. Compare matched targets, optimizer GPU-hours and paired validation wins.

Replay each actual terminal checkpoint, not a retrospectively chosen one. For each of 16 validation simulations start cold from G₀ only and warm from eight observations preceding the last 100 targets. Keep the same grid, midplane, power and numerical screens. Report early dynamics, common 800–998 µs and final 200 µs windows, signed separatrix transport, complete radial errors or support bounds, fixed-shape heating response, triangularity contrasts and the [ion-temperature hole](../../E3/hole/README.md). Preserve missing estimates and solver transitions. No physical qualification based on short forecasts alone.

[Model and loss binding](../../../e1/deep_xl.py) · [Tests](../../../e1/tests/test_deep_xl.py) · [Data: Hoffmann et al.](https://doi.org/10.1088/1741-4326/ae4eff)
