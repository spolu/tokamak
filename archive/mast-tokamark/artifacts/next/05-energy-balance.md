# MAST 05 · Electron energy is estimable; heat transport is not identified

**Decision.** Proceed to a two-branch magnetic-coordinate feasibility study (09). Do not fit physical heat flows (11). The equilibrium maps pass internal checks, but the two sides of the plasma disagree on pressure. Neither injected beam energy nor loop voltage identifies the energy absorbed by electrons.

## What we could reconstruct

We used only training shots. Of 5,641, the catalogue flagged 1,248 for all nine requested signals. We took the first 100 in frozen manifest order: 20 for implementation and threshold setting, then **80 for the audit**, without replacements. This favors well-instrumented discharges. No validation or test shot entered these estimates.

| Audit step | Frames or intervals | Shots |
|---|---:|---:|
| Aligned equilibrium and Thomson time grids | 8,115 frames | 80 |
| Magnetic axis, boundary and flux checks passed | 5,436 | 80 |
| Outboard electron inventory | 3,788 | 79 |
| Both branches usable on overlapping flux surfaces | 2,218 | 63 |
| Complete 50 ms power proxies and both endpoint inventories | 2,779 intervals | 77 |

We lost 2,679 frames to missing axes, 1,487 to inadequate outboard coverage and 161 to profile gaps. Of 7,315 possible 50 ms intervals, 4,505 lacked one or both endpoint inventories and 31 lacked complete power traces. Adjacent intervals overlap. We summarize each shot by its median, then report the median across supported shots. Brackets give 95% percentile intervals from 10,000 whole-shot resamples, **not** measurement uncertainties. Different rows can have different support. Medians do not add.

**Geometry.** We normalized poloidal flux between the magnetic axis and median flux on the last closed flux surface (LCFS). On each frame we checked both midplane crossings at 90%, 95% and 100% flux against the equilibrium archive. The 90th percentile across shots of the median maximum absolute discrepancy was **0.00121**; the predeclared limit was 0.01 on at least 50 shots. All 80 contributed. This checks interpolation and conventions within one reconstruction, not accuracy against an independent instrument or availability in real time.

**Inventory.** All 80 stores specified density in m⁻³ and temperature in eV. This does not resolve ambiguous density units elsewhere. The archived pressure has unspecified physical units (`u * a`); its numerical ratio to e × density × temperature was 1.00485 on common positive support above 1 Pa (535,472 pairs). This is a consistency check, not independent calibration.

We used the nominal laser height above the vessel midplane: 15 mm for ATM (58 shots), 14.5 mm for AYC (22). The profiles are on a released 5 ms grid, not necessarily native laser times. Assuming pressure is constant on a magnetic surface, we interpolated outboard electron pressure linearly in normalized flux. We required ≥12 positive points, coverage from ≤0.05 to ≥0.90, and no gap >0.125. Beyond measured support we held the nearest pressure fixed. We integrated 1.5 times pressure with volume element 2πR dR dZ inside the moving LCFS, using four midpoints per equilibrium cell.

- **Electron thermal energy: 15.99 kJ [13.61, 18.76]**. Enclosed volume: 7.96 m³ [7.77, 8.11]. Extrapolation covered 4.25% of volume. Numerical and polygon volumes differed by 0.082%.
- **Diamagnetic energy: 119.23 kJ [109.63, 125.56]**. The equilibrium archive identifies `whmd` as `EFM_WPLASMD`, plasma diamagnetic energy in joules. The median paired electron-to-diamagnetic ratio was 0.141 [0.128, 0.158]. These inventories have different definitions. Their difference is neither missing heat nor an ion-energy estimate.
- **Branch disagreement: 19.59% [17.24, 20.98]**. We integrated absolute inboard–outboard pressure differences and divided by integrated mean pressure on common measured surfaces (median 69.6% of volume; inboard reach ≥0.70). This tests the surface-constant pressure assumption. It does not measure uncertainty in the whole inventory or prove physical asymmetry.

| Change to the inventory calculation | Frames / shots | Median absolute change |
|---|---:|---:|
| Previous equilibrium (5 ms older) | 3,713 / 79 | 2.47% |
| Vessel midplane instead of nominal chord | 3,777 / 78 | 0.66% |
| One midpoint per equilibrium cell | 3,785 / 79 | 0.16% |
| Linear taper to zero at the LCFS | 3,788 / 79 | 0.063% |
| Nearest instead of linear interpolation | 3,788 / 79 | 0.036% |

## Why the balance remains open

We integrated the recorded powers on 201 samples at 0.25 ms spacing, with trapezoids and no gap filling or clipping. We interpolated 11 loop-voltage samples onto that grid before multiplying by measured current. Negative readings occurred in 440 beam and 587 radiation intervals.

| Quantity over 50 ms | Median kJ [95% interval] |
|---|---:|
| Electron thermal energy change | +5.76 [4.56, 6.46] |
| Diamagnetic energy change | +13.91 [11.20, 16.43] |
| Recorded beam energy | 94.95 [91.70, 98.80] |
| Recorded radiated energy | 10.52 [9.76, 11.94] |
| Current × static loop voltage, integrated | 40.59 [37.73, 47.58] |
| Current × dynamic loop voltage, integrated | 44.41 [41.53, 47.47] |
| Absolute difference between those products, integrated separately | 5.82 [5.43, 6.71] |

The choice of loop voltage alone shifts the integrated electrical proxy by roughly the size of the electron inventory change. Neither product isolates resistive heat. For scale only, adding each product to injected beam energy, then subtracting radiation and the diamagnetic change, leaves **110.47 or 113.62 kJ**. Neither number is an estimate of transport loss.

All beam units fields say W; 12 free-text labels say MW despite comparable numerical ranges. A post hoc check dropping those 12 shots gave 95.16 kJ recorded beam energy on 2,436 intervals from 65 shots. The ion diagnostic measures **carbon** temperature. Every shot contained suspect readings; the median fraction outside (0, 10,000] eV was 47.4% of finite values. We did not infer bulk ion energy.

**Missing constraints:** absorbed beam fraction and deposition, inductive energy, ion and fast-particle contributions, electron–ion exchange, local radiation, fueling, boundary losses and diagnostic calibration errors. A free loss per shell could close an equation without identifying its physics. We fitted none. Experiment 09 must keep the two branches separate, test projection error and use no post-cut equilibrium.

## Reproduction

The [frozen protocol and code](https://github.com/spolu/tokamak/tree/3a35cbf) precede the 80-shot audit. With the verified full benchmark cache, run:

```sh
uv run --locked python scripts/energy_data.py
uv run --locked python scripts/energy_audit.py
uv run --locked python scripts/energy_verify.py
```

The verifier decoded all 3,200 arrays independently with the Zarr library and checked the reported quantiles. Private inputs and per-shot data stay local. [Aggregate audit](https://github.com/spolu/tokamak/blob/main/artifacts/next/05-energy.json) · [Verification and label sensitivity](https://github.com/spolu/tokamak/blob/main/artifacts/next/05-verification.json) · [Detailed energy appendix](https://github.com/spolu/tokamak/blob/2b10eef/report/mast-forecasting.pdf#page=5) · [Current report](https://github.com/spolu/tokamak/blob/main/report/mast-forecasting.pdf).

Nominal chord heights: [Kirk et al., §2 (2009)](https://scientific-publications.ukaea.uk/wp-content/uploads/Published/PPCFVOL51p065016.pdf) and [Scannell et al., §II (2010)](https://scientific-publications.ukaea.uk/wp-content/uploads/Published/RSIVOL81p10d520.pdf). Data: UKAEA FAIR-MAST via TokaMark v1, pinned revision `807b6be7`.
