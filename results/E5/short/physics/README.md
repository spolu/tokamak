# E5 · Does shorter XXL training improve the physics?

**Not overall.** The 1M fit improves warm separatrix particle flux and some warm electron temperature checks. But the 1.6M fit sustains more accurate cold transport, preserves more usable profiles and passes more fluctuation-power tests. Keep **XXL 1.6M** as the reference. Neither is physically eligible.

Both fits use the same 220 training runs, one-step MSE, seed 17 and batch four. Compare actual terminal checkpoints on the same 16 validation simulations. The [training comparison](../README.md) also measures forecast errors at equal exposure. No test access, new inference for the analysis, clipping, low-density mask or imputation.

| Metric | XXL 1M | XXL 1.6M |
|---|---:|---:|
| Cold final · separatrix flux error | 2.54 | **1.66** |
| Cold final · electron heat error, kW/m² | 11.19 | **3.29** |
| Cold final · at least half the archived flux | 15/16 | **16/16** |
| Cold final · complete radial flux profiles | 4/16 | **16/16** |
| Warm · separatrix flux error | **0.87** | 1.14 |
| Warm · electron heat error, kW/m² | 2.26 | **1.73** |
| Warm · complete radial flux profiles | 14/16 | **16/16** |
| Warm · fluctuation power | 17/21 | **21/21** |
| Warm · correction MSE | 4.18 × 10⁻⁷ | **3.88 × 10⁻⁷** |
| Warm · grid passes | 0/16 | 0/16 |
| Entire cold trajectory · grid passes | 0/16 | 0/16 |

Flux and heat errors are median absolute paired errors at the separatrix. Turbulent particle flux units: 10²⁰ m⁻² s⁻¹. [Summary](summary.csv) · [Per-case values](separatrix.csv) · [Warm screen](screen.csv) · [Power](power.csv) · [Correction](correction.csv)

[![Cold common age, cold final and warm final transport](cases.png)](cases.png)

## Cold startup versus established turbulence

**Cold:** initialize from the true frame zero with null prehistory and predict every subsequent frame without resets. All 12,640 short-model predictions completed. At 800–998 µs both models reach half the positive archived flux in all 16 cases. Median predicted/Gkeyll ratios are 0.760 short and 1.247 long. At the final 200 µs they are **0.770 and 1.119**. Neither reverses direction, but the short forecast for run 00045 falls to **1.9%** of Gkeyll, versus 100.2% for the long fit.

**Warm:** initialize once from four observed frames immediately preceding the same final 200 µs. All 1,600 new predictions completed. Median flux ratios are **1.002 short and 1.082 long**. The short fit reduces median absolute flux error by 24%, but wins only 8/16 individual cases. It also wins 8/16 cold, despite a 53% higher median absolute error. These are not uniform improvements.

**Coverage:** all 16 separatrix sites are measurable in each comparison. Nonpositive midplane density blocks some other radii. The short fit lacks 42 of 544 cold-final run/radius flux values, affecting 12 runs. Four complete profiles cannot determine the 16-run median. Warm, it lacks four values in two runs (00044 and 00048, cells 32–33). Any nonnegative completion puts the warm median relative L1 error between 11.22% and 14.10%, bracketing the long fit's 14.02%. These are order-statistic bounds, not estimates. The long fit's cold-final median is 19.39%.

[Startup by triangularity](startup.png) · [Radial summary](radial-summary.csv) · [Profiles](profiles.csv) · [Profile scores](profile-scores.csv) · [Traces](traces.csv) · [Growth](growth.csv)

## Physical limits

Warm nonpositive electron parallel temperature at positive density falls from **1.152% to 0.663%** with shorter training. Perpendicular violations drop from 0.749% to 0.171%. But cold-final parallel violations rise from **1.049% to 2.614%** and perpendicular violations from 0.482% to 1.504%. These pooled rates use every grid sample. The formal per-run screen does not pass either model in any case. The short fit misses the electron temperature variance check at the edge and the ion temperature variance check at all three sites. All 21 are measurable.

[Whole-grid violations](violations.csv) · [Cold validity](cold-validity.csv) · [Warm validity](validity.csv) · [Spectra and physics](physics.csv) · [Species transport](transport.csv) · [Forecast horizons](horizon.csv)

## Ion-temperature rebound and shaping

| Median absolute rebound error, eV | XXL 1M | XXL 1.6M |
|---|---:|---:|
| Cold 800–998 µs | 6.78 | 3.15 |
| Cold final | 9.90 | 5.40 |
| Warm final | 3.83 | 3.98 |

At 0.1 MW, run 00252 has +7.94 eV archived rebound. The short fit gives +2.02 eV cold and +9.04 eV warm, both classified as hits. The sign test alone misses the cold magnitude error. At 1 MW, run 00254 has +13.07 eV with drift, so classification stays inconclusive; the short fit gives +4.29 and +4.19 eV. Across all cases the short fit has three cold-final false positives. No rebound windows are missing.

The short and long models respectively match 24/24 and 23/24 warm triangularity contrast signs for ion temperature, but only 15/24 and 16/24 for particle flux. Cold final flux signs tie at 14/24. These counts are correlated; they do not establish shaping-response skill.

[![Matched ion temperatures around the separatrix](holes.png)](holes.png)

[Hole measurements](holes.csv) · [Classification and errors](hole-errors.csv) · [Contrasts](contrasts.csv) · [Contrast errors](contrast-errors.csv)

| 1 MW examples | Profiles | Positive minus negative triangularity |
|---|---|---|
| Common age | [PNG](age-profiles.png) | [PNG](age-contrasts.png) |
| Cold final | [PNG](tail-profiles.png) | [PNG](tail-contrasts.png) |
| Warm final | [PNG](warm-profiles.png) | [PNG](warm-contrasts.png) |

[Reproduction](../endpoint.py): run `python -m results.E5.short.endpoint` from the checkout root with Matplotlib to replot the public aggregates. The reducer takes verified private evidence from `e5/short-01/` and `e5/train220/`, the short warm bodies, E0 receipts and the short terminal ledger. It verifies the original XXL summary against the [previously published values](../../endpoints/summary.csv). Wide tables use `short` for 1M and `xxl` for 1.6M.
