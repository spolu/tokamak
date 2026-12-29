# E5 · The shaping problem

**Given elongation κ, signed triangularity δ and prescribed heating power P, predict six radial profiles:** mean electron density, electron and ion temperature, turbulent electron particle flux, and conductive electron and ion heat flux. **Shaping data** means these Gkeyll measurements with their input coordinates, windows, uncertainty and validity flags. It does not include surrogate predictions.

[Edge · −2.17 cm](edge.png) · [Separatrix sample · +0.17 cm](separatrix.png) · [Scrape-off layer · +4.83 cm](sol.png) · [Reduction](profiles.py) · [Plotter](atlas.py)

[![Six quantities across all 220 training cases at the separatrix sample](separatrix.png)](separatrix.png)

## Reading the maps

Each colored tile is one of the **220 training runs**. Move horizontally in a panel to change δ, vertically to change κ, and across panels to change P. The axes show discrete scan levels, not uniform physical distances: there is no δ = 0 sample. Each row has one color scale across powers. Scales change between radii. On a two-sided scale, white is zero. Slashes are held-out shapes; crosses are the four unavailable training archives. No interpolation or extra simulation.

These three maps cover all 220 runs at three independently stored E0 sites. **They are not 220 complete radial profiles yet.** The full target uses 34 interior radial cells from −3.50 to +7.50 cm. A radius not yet read is distinct from a failed density check. Neither is zero.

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
- Estimate uncertainty by deleting each of five 40 µs blocks and recentering. Withhold the displayed standard error if undersampled. At the separatrix sample, 397 of 1,320 final estimates carry a drift flag and 68 a short-sampling flag; these may overlap. All three sites have complete support. An independent calculation reproduced all 7,920 estimates and jackknife errors across A and B. The first 12 full cuts reproduced the same input moments, drifts, weights and site estimates.

## Reproduction

Use the E1 environment from the repository root with `PYTHONPATH=e1:.`. `INDEX` is the trusted local E0 receipt map from [E10](../../../e10/CHANNELS.md). Only the pinned training entries are opened. Keep `OUT` private.

```sh
python -m results.E5.shaping.profiles --index "$INDEX" --dest "$OUT"
python -m results.E5.shaping.atlas "$OUT/shaping.csv" "$OUT" --viewer
```

The plotter uses Matplotlib 3.11.2. Open `OUT/index.html` locally. Choose a tile, then compare opposite triangularity, another power or the previous window. `--cuts CUTS --geometry GEOMETRY` on the reducer adds full midplane cuts. Only `--partial` allows interim coverage; the maps always require the three sites in all 220 runs. Unread radii have no connecting line. No server, field files or remote libraries are needed to view the generated HTML.

[Antoine C. D. Hoffmann et al. · TCV Miller scan](https://doi.org/10.5281/zenodo.20146930) · [Paper](https://doi.org/10.1088/1741-4326/ae4eff). Scientific, non-commercial use. Keep the per-run shaping dataset and populated viewer private. Author approval and co-authorship for publication remain unconfirmed.
