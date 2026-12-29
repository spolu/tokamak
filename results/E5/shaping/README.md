# E5 · The shaping problem

**Given elongation κ, signed triangularity δ and prescribed heating power P, predict six radial profiles:** mean electron density, electron and ion temperature, turbulent electron particle flux, and conductive electron and ion heat flux. **Shaping data** means these Gkeyll measurements with their input coordinates, windows, uncertainty and validity flags. It does not include surrogate predictions.

**[Matched radial profiles](radial.png) · [Profile errors](summary.csv) · [Heating response](power.csv)** · [Edge](edge.png) · [Separatrix](separatrix.png) · [Scrape-off layer](sol.png)

## Dense 2 ms · 1,020/1,020 complete

**All 800 new rollouts reached 2 ms without a numerical stop.** Combined with the frozen pilot, the map has 1,020 model trajectories at 255 shapes. It describes the network, not simulation accuracy on unseen shapes. No held-out fields or targets were opened.

[![Deep XL fixed-time separatrix predictions across powers](dense.png)](dense.png)

- **Heating response:** median separatrix ion temperature rises from 129 to 205 eV between 0.1 and 5 MW. But only 97/255 shapes rise at every power step; 53/255 do for electron temperature. The median within-shape ion-temperature change is +68.4 eV, not the difference of ensemble medians. These are fixed-age model responses, distinct from the matched-age comparisons below.
- **Transport:** 36/1,020 separatrix turbulent particle fluxes point inward, including 21/255 at 5 MW. Conductive ion heat points inward in 977/1,020; this is not net energy flow. All 1,020 separatrix samples have density support.
- **Physical limits:** 822/1,020 complete radial profiles (646/800 new); 33,866/34,680 supported radius-windows. Negative mean electron and ion temperatures remain visible at 9 and 4 supported positions respectively. No clipping, imputation or extra smoothing. None of the 1,020 trajectories passed the whole-grid screen: both electron temperature components exceeded their respective nonpositivity limits over 1,000 frames in every trajectory.

[Coverage and failures](dense-support.csv) · [Power ordering](dense-power.csv) · [Separatrix percentiles](dense-quantiles.csv) · [Reducer](dense_summary.py). `new_replays` includes all 800 non-pilot points. The by-power rows include both reused and new predictions. `fail_*` counts runs exceeding the corresponding calibrated fraction, not cells. Quantiles and paired changes use the viewer units: 10¹⁸ m⁻³, eV, 10²⁰ m⁻² s⁻¹ and kW m⁻².

**Execution.** Four retained native starts plus 251 from 16 CPU workers matched all 220 available training anchors. Worst standardized per-channel RMS discrepancy 6.16 × 10⁻⁹ or less; maximum absolute discrepancy below 2.49 × 10⁻⁷. The 800 new trajectories used one eight-H100 node. Verified 1,604 new inference objects (398,193,480,165 bytes) including all predictions and reports. The guest read back each upload; the controller checked the inventory, versions, sizes and report digests. All dedicated compute, disks, IPs, security groups and watchdog credentials retired. Dedicated resource charges at closeout: €85.40 net including CPU preparation and retries, excluding prior pilot, storage, transfer and tax. Private logical IDs: `e5/shaping-native-01`, `e5/shaping-native-03`, `e5/shaping-dense-01`.

### Reading the dense map

The [extension](https://github.com/spolu/tokamak/blob/b1b7ee1aa8a089279ba0be03a3c9347217731625/results/E5/shaping/DENSE.md) adds a model-only view: 15 elongations × 17 triangularities × four powers. The 1,020 positions include the original 256, with a toggle to mark them. The 220 pilot predictions stay unchanged. Every new prediction used a native frame-zero initialization; no interpolation. Validation and test **coordinates** are not held-out **measurements**.

[Viewer builder](dense.py) checks the frozen pilot, shows pending coordinates explicitly during acquisition, rejects missing reports in the final build and keeps the archive and matched comparisons separate. Select a tile to compare all six profiles against the opposite triangularity, another power or the previous window. At δ = 0 there is no opposite. The dense map uses frames 901–1,000 (1.802–2.000 ms); the preceding window uses 801–900. A missing window is not a zero. The populated viewer and per-coordinate tables stay private.

## Deep XL MSE pilot · 220/220 cold starts completed

**The median particle-flux curve tracks Gkeyll, but the model misses much of the ion heat transport and heating response.** The model ran 1,000 steps (2 ms) from each training case’s own initial state. No numerical stops. These are training cases, not a test of unseen shapes. These numbers describe the pilot alone.

[![Matched-time median profiles across all 220 training cases](radial.png)](radial.png)

At matched ages, **212/220** forecasts retain at least half the positive Gkeyll turbulent electron flux at the separatrix sample; **123/220** are within 20%. The median signed ratio is 1.073. Seven become weakly inward (−1.0% to −3.8% of reference), all at 5 MW: six at κ ≤ 1.3 and negative δ, one at κ = 1.8 and δ = +0.30. One further case retains 48.9%. No missing separatrix values.

| Matched-time median radial error | Lower bound | Upper bound |
|---|---:|---:|
| Electron density | 4.1% | 4.9% |
| Electron temperature | 15.9% | 23.1% |
| Ion temperature | 14.3% | 20.1% |
| Turbulent particle flux | 20.2% | 24.5% |
| Electron conductive heat flux | 26.5% | 35.2% |
| Ion conductive heat flux | 60.8% | 69.9% |

The plot bounds the **signed median at each radius**. The table instead bounds the **median of per-run errors**, each a sum of absolute differences over 34 radii divided by the sum of absolute reference values. The lower and upper extremes place missing errors at zero and infinity. This is not a confidence interval. A small difference between aggregate curves can conceal substantial errors on individual shapes.

- **Coverage.** Gkeyll supplies all 7,480 matched radius-windows. Deep XL supplies 7,384, with 195/220 complete profiles. At fixed 2 ms the model supplies 7,317, with 176/220 complete. Only 10 Gkeyll cases reach that age; seven of the ten have a complete model profile. Do not compare the other 210 fixed-age forecasts with earlier reference windows.
- **Validity.** No trajectory passed the full 3D grid limits over all 1,000 predictions. Both electron temperature components exceeded their respective nonpositivity limits in all 220 rollouts. This is a separate check from the density requirement for a midplane profile.
- **Heating.** At the 52 geometries with all four powers, Gkeyll’s matched separatrix ion temperature rose at every step in 52/52; the model did so in 30/52. The median paired increase from 0.1 to 5 MW was 107.9 versus 74.3 eV. For electron temperature, 51/52 versus 20/52 rose at every step. The matched ages agree within each simulation pair but can differ across powers. The archive-only maps below use uncapped terminal windows.
- **Cost and integrity.** The completed sweep took about 56 minutes including scoring and upload. Billing for the dedicated resources across both attempts was €27.83 net, excluding storage, transfers and tax. All worker and watchdog instances, disks, IPs, security groups and temporary watchdog identities were retired. The successful run retained 444 private objects (109,508,478,250 bytes), including 220 prediction arrays and 220 reports. The guest read back every upload. The controller verified the inventory and retrieved every report. The initial attempt stopped before inference on a [metadata representation mismatch](https://github.com/spolu/tokamak/commit/5213627d97449248095ce47683021c28d19cada1).

[Radial values and coverage](radial.csv) · [Plot code](overview.py) · [Error bounds](scores.py) · [Source reduction](profiles.py) · [Map code](atlas.py)

## Original Gkeyll archive · three radial slices

[![Six quantities across all 220 training cases at the separatrix sample](separatrix.png)](separatrix.png)

## Reading the maps

In the static Gkeyll maps, each colored tile is one of the **220 training runs**. Move horizontally in a panel to change δ, vertically to change κ, and across panels to change P. The axes show discrete scan levels, not uniform physical distances: there is no δ = 0 sample. Each PNG row has one color scale across powers, specific to that site. On a two-sided scale, white is zero. Slashes are held-out shapes; crosses are the four unavailable training archives. No interpolation or extra simulation.

**In the interactive viewer, equal values have the same color across all four views.** Each quantity uses one range spanning the Gkeyll archive, matched pairs, fixed 2 ms and dense neural maps at every radius and power. The matched and fixed model-minus-Gkeyll maps share a separate symmetric range centered on zero. Only supported same-age pairs contribute to that range. Missing values never set limits. Negative mean ion temperatures are unphysical. They and the ion heat fluxes computed from the same radius-window do not set the absolute map or profile limits. This avoids flattening every curve because of an extreme forecast in one comparison window. Arrows mark off-scale values and break the curve there. Hover or select the radius to see the original value. No samples are modified, and negative heat flux alone remains valid. Common colors do not imply common measurement times. Each of the six lower charts has a fixed y-axis across all cases, sources and time windows in the viewer, including the preceding window. Hover to preview another case, click to pin it, and move off the maps to restore the pin.

The PNGs show three independently stored E0 sites. The complete dataset covers all 220 runs at 34 interior radial cells from −3.50 to +7.50 cm. Every independent site was checked against the full cut. Missing values are never plotted as zeros.

## Comparing Deep XL MSE with Gkeyll

The [pilot](https://github.com/spolu/tokamak/tree/5213627d97449248095ce47683021c28d19cada1/results/E5/shaping) starts the model from each training case’s own first frame, then requests 1,000 steps without further observations. These are **in-sample cold rollouts**, not a generalization test. The [comparison viewer](comparison.py) separates three clocks:

| View | Gkeyll | Deep XL MSE |
|---|---|---|
| Matched time | Last 100 frames ending at min(archive end, frame 1,000) | Same frame numbers |
| Fixed 2 ms | Frames 901–1,000, only 10 eligible runs | Frames 901–1,000 (1.802–2.000 ms) |
| Gkeyll archive | Original last 100 frames, ending at 1.040–2.094 ms | Not shown |

Only one run ends at frame 1,000. For the nine longer Gkeyll trajectories, the reducer recomputes the window from the saved frames; it does not relabel the terminal estimates. For 210 shorter trajectories, the fixed-age reference and difference stay blank. The maps let you switch between Gkeyll and the model on the same color scale or show **model minus Gkeyll** in physical units. Select a case to overlay the six profiles. Missing density support, incomplete reads, numerical stops and early archive ends are distinct.

## What changes with power?

At **all 52 geometries with all four powers**, the final-window ion temperature increased at every power step at all three sites. The same ordering holds in the preceding window. At the separatrix sample, turbulent particle flux increased at every step in only 2/52 geometries, and 1/52 in the previous window. Matching temperatures alone will not test transport.

Final-window medians at the separatrix sample, using those same 52 geometries at each power:

| P (MW) | nₑ (10¹⁸ m⁻³) | Tₑ (eV) | Tᵢ (eV) | Γ (10²⁰ m⁻² s⁻¹) | Qₑ (kW m⁻²) | Qᵢ (kW m⁻²) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 9.26 | 88.6 | 107.4 | 8.71 | 15.37 | +0.08 |
| 0.5 | 9.05 | 113.2 | 157.3 | 9.62 | 19.80 | −0.39 |
| 1 | 8.82 | 127.4 | 178.1 | 9.18 | 19.85 | −1.19 |
| 5 | 8.52 | 161.8 | 217.5 | 8.28 | 18.59 | −2.17 |

Across all 220 final windows, **Qᵢ points inward in 149 cases near the separatrix, zero at the edge and 56 in the SOL**. At the separatrix sample 138 show inward Qᵢ in both windows. These are signs of the conductive term, not net energy flow. Individual estimates can be noisy. Runs finish at different ages, so these are descriptive comparisons, not matched-time interventions or proof of steady state.

## Definitions and checks

- Use the frozen [train220 roster](../../E0/train220.md) only. No validation or test trajectories. Coordinates are outboard midplane cell centers at parallel index 8. The separatrix sample is the first open cell, not a value interpolated onto the boundary.
- Window B is the final 100 frames (nominal 200 µs); A is the preceding 100. Require contiguous native frames and one solver revision. Use the same [moment9](../../../e0/moment9.py) and [radial conventions](../../../e1/freerun/radial.py) as the [Deep XL comparison](https://github.com/spolu/tokamak/tree/88ea1e109aaa23e9b815e35cc059136cb5be11b4/results/E5/deep-xl/fig11). Each average spans time and binormal position with normalized Jacobian and trapezoidal weights.
- Γ is cov(nₑ, vᵣ) with vᵣ from E×B drift. Qₛ = (3/2)e cov(Tₛ, Γₛ) uses the **species** particle flux including grad-B drift, not the plotted Γ. Positive is outward. No clipping, smoothing or removal of drifting estimates. A nonpositive density in either species anywhere in a radius-window blocks that radius-window.
- Estimate uncertainty by deleting each of five 40 µs blocks and recentering. Withhold the displayed standard error if undersampled. At the separatrix sample, 397 of 1,320 final estimates carry a drift flag and 68 a short-sampling flag; these may overlap. All three sites have complete support. An independent calculation reproduced all 7,920 estimates and jackknife errors across A and B. All 220 full cuts reproduced the same input moments, drifts, weights and site estimates. The eight native G₀ moment fields also matched the full-object reductions in all 220 cases.

## Reproduction

Use the E1 environment from the repository root with `PYTHONPATH=e1:.`. `INDEX` is the trusted local E0 receipt map from [E10](../../../e10/CHANNELS.md). Only the pinned training entries are opened. Keep `OUT` private.

```sh
python -m results.E5.shaping.profiles --index "$INDEX" --dest "$OUT"
python -m results.E5.shaping.atlas "$OUT/shaping.csv" "$OUT" --viewer
```

The plotter uses Matplotlib 3.11.2. Open `OUT/index.html` locally. Choose a tile, then compare opposite triangularity, another power or the previous window. `--cuts CUTS --geometry GEOMETRY` on the reducer adds full midplane cuts. Only `--partial` allows interim coverage; the maps always require the three sites in all 220 runs. Unread radii have no connecting line. No server, field files or remote libraries are needed to view the generated HTML.

Generate the offline comparison from the authenticated per-case reports with `python -m results.E5.shaping.comparison --source "$OUT/shaping.csv" --index "$INDEX" --cuts "$CUTS" --geometry "$GEOMETRY" --stats "$STATS" --dest "$COMPARE"`. Use `--partial` only for an explicitly incomplete preview. This writes a single local `index.html`; no connection to the GPU worker is needed. The `scores` and `overview` modules take the same five inputs and a destination CSV file or directory respectively. To render the public chart from `radial.csv` alone, run `python -m results.E5.shaping.overview --dest results/E5/shaping`.

[Antoine C. D. Hoffmann et al. · TCV Miller scan](https://doi.org/10.5281/zenodo.20146930) · [Paper](https://doi.org/10.1088/1741-4326/ae4eff). Scientific, non-commercial use. Keep the per-run shaping dataset and populated viewer private. Author approval and co-authorship for publication remain unconfirmed.
