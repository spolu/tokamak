# Deep XXL · Why does the temperature drift?

[**Three figures · PDF**](thermal-drift.pdf) · [Cold-start examples](../cold/README.md) · [Three-model report](../report/README.md)

**Two errors stand out.** The cold models respond too weakly to heating, even before the first solver revision change. Much of Deep XXL’s ion-temperature error looks like a single wrong temperature scale across the radius. But fixing that scale in the diagnostics leaves large signed heat-flux errors. The evidence separates the errors; it does not identify their cause.

## 1. Heating matters too little in the cold forecasts

[![Fixed-shape response to heating in four archived Gkeyll geometries and three cold models](power.png)](power.png)

Compare the same geometry at 1 and 0.1 MW, then average the four differences equally. All three models see the prescribed heating power at every step. The initial density and temperature profiles agree across powers for each geometry. No model sees later Gkeyll frames. This is a comparison between separate simulations, not a power step applied to one trajectory.

**Rise in separatrix ion temperature (eV) · 1 minus 0.1 MW**

| Simulation age | Gkeyll | XXL MSE | XXL relative L2 | Deep XXL |
|---|---:|---:|---:|---:|
| 200–398 µs | +24.4 | +5.4 | +2.6 | +4.1 |
| 400–598 µs | +37.1 | +6.2 | +5.2 | +6.2 |
| 600–798 µs | +48.4 | +4.6 | +3.1 | +10.2 |
| 800–998 µs | +59.3 | −2.2 | −7.1 | +13.3 |

- **The gap starts early.** The first interval ends before any Gkeyll revision change (earliest at frame 205, about 410 µs). That switch cannot account for the entire discrepancy. The gap also appears at the edge and in the scrape-off layer. At 800–998 µs Gkeyll’s increases there are 79.6 and 40.4 eV; Deep XXL gives 20.9 and 9.7 eV. In all **240** paired comparisons (four shapes × three sites × twenty 40 µs bins from 200 to 998 µs), each cold model’s absolute temperature difference is smaller than Gkeyll’s. These are repeated measurements on four pairs, not independent trials.
- **Deep XXL runs hot at low power.** At 800–998 µs the mean separatrix temperatures at 0.1 MW are 168.9 eV vs Gkeyll’s 120.9. At 1 MW they are 182.2 vs 180.2 eV. All four low-power cases run hot, by 13.9–94.7 eV. The small mean error at 1 MW includes opposite signs.
- **The response can reverse.** Only κ = 1.2 has long enough runs for all four powers through 1.8 ms. At 1.6–1.798 ms, the 5 minus 0.1 MW contrast is +110.8 eV in Gkeyll and −64.2 eV in Deep XXL. Deep XXL gets the heating response backwards at both signs of triangularity. At the same age MSE gives +57.4 eV; relative L2 gives −15.4 eV. Do not extrapolate this result to the shorter κ = 1.8 histories.
- **Other power contrasts.** At 800–998 µs Deep XXL gives +6.7 and +25.6 eV for 0.5 and 5 MW relative to 0.1 MW. Gkeyll gives +40.3 and +86.4 eV. No claim that the model ignores power entirely.

## 2. Temperature level versus profile shape

[![Temperature and heat profiles before and after diagnostic rescaling in three illustrative runs](shape.png)](shape.png)

For each run, take the ratio of Gkeyll to predicted mean ion temperature at one radius. Multiply the forecast profile by that number and score **only the other 33 cells**. This uses the answer to diagnose the spatial pattern of the error. It is not a forecast or proposed correction. Nothing enters feedback.

| Deep XXL · scale set at cell 12 | Original Ti error | After rescaling | Runs with lower error |
|---|---:|---:|---:|
| Cold · 800–998 µs | 10.45% | 3.92% | 13/16 |
| Cold · final 200 µs | 15.4–22.2% | 3.2–3.7% | 14/15 measurable |
| Warm · same final 200 µs | 1.37% | 1.44% | 6/16 |

Cold final errors after anchoring instead at cells 5 and 26 are 3.6–4.6% and 3.6–4.3%. For the 1 MW run `00046`, the separatrix temperature is 81 instead of 167 eV. A single scale takes the error elsewhere from 51.2% to 5.0%. The final discrepancy is largely shared across radii. That does not imply a spatially uniform error everywhere on the grid.

## 3. Correct temperature alone does not give correct heat flux

The ion conductive heat flux is **Qi = (3/2)e cov(Ti, Γi)**. Γi is the full signed ion particle flux including magnetic drift, not the separate turbulent electron flux in the cold-start graphs. A constant temperature offset cannot change this covariance. As a stronger diagnostic, multiply every temperature sample at each radius by that radius’s own Gkeyll/forecast mean-temperature ratio while holding Γi fixed. This matches all 34 mean temperatures and scales the local covariance by the same positive factor. It cannot change a sign.

Deep XXL’s median final cold radial heat error falls from **81.5–83.2% to 55.3–59.7%**. In `00046` it worsens from 98.7% to 122.0%. At common age the median falls from 67.1% to 60.5%. The rescaled flux is a diagnostic identity, not a self-consistent plasma state.

[![Deep XXL signed ion heat flux and the within-snapshot and between-mean error terms](heat.png)](heat.png)

Split the joint covariance exactly into the time average of the within-snapshot binormal covariance and the time covariance of the two binormal means. Compare each signed contribution to its Gkeyll counterpart.

- The within-snapshot error is larger in absolute value at **47/48** run–site pairs in the final window and at 47/48 in the common-age window. The windows can overlap. At the separatrix the median absolute final errors are **1.095 vs 0.067 kW/m²**. The components add before absolute values and medians, not after.
- Only **9/16** final separatrix heat signs match Gkeyll: 1/8 for κ = 1.2 and 8/8 for κ = 1.8. The groups also differ in triangularity magnitude and simulation length. Some signed fluxes are small. An exploratory stricter check requires the two Gkeyll windows to agree in sign, a sampled final estimate above two block SEs in magnitude and no final drift flag. Deep matches 4/7; `00046`, `00047`, `00051` still miss.
- This identifies **where the discrepancy appears**, not whether the underlying error is in fluctuation amplitudes, their correlation, or a feedback between the thermal state and turbulence. These midplane measurements do not close a volume-integrated energy budget.

## Next discriminating test

At fixed shape and the same observed four-frame history, change only the prescribed power in a one-step evaluation. Compare the resulting thermal tendency with matched Gkeyll power perturbations from the same kinetic state, including adaptive source and boundary-loss diagnostics. If the immediate response is correct, test the point at which repeated feedback departs from it. Separately decompose the within-snapshot heat covariance into temperature RMS, ion-flux RMS and alignment. The present archives do not establish which term to change in training.

## Evidence and reproduction

[Matched histories](history.csv) · [Single-radius scaling](scales.csv) · [Full profile errors](errors.csv) · [Heat components](heat.csv) · [Extraction](extract.py) · [Plots](build.py) · [Tests](../../../../e1/tests/test_deep_drift.py)

One seed, 16 validation simulations. No new inference, solver run or test access. Histories cover the common complete 200 µs windows after the first 200 µs, through 1 ms for all shapes and 1.8 ms for the longer group. Each row gives the first native frame in a 20-frame bin at 2 µs cadence. The trace particle flux centers per snapshot. Site indices 5, 12 and 26 denote edge, separatrix and scrape-off layer. Temperatures in eV, heat in W/m² in CSVs, densities in m⁻³, particle fluxes in m⁻² s⁻¹. Radial relative L1 sums absolute discrepancies, divides by summed absolute Gkeyll values, then takes the median over runs. For one missing profile we bound that median by moving its error below or above all observed errors. No estimates filled in. Nonpositive density blocks full radial scores for Deep XXL `00047` in the final window and six-block relative L2 `00255` at both common age and the end. The three diagnostic sites remain available.

From this directory, `uv run --no-project build.py --dest OUT` rebuilds all figures from public aggregates including [the existing profiles](../report/profiles.csv). To regenerate the four tables from saved evidence, run `python -m results.E5.deep.drift.extract --source MSE RELATIVE DEEP --receipts RECEIPTS --dest OUT` in the E1 environment with the repository root on the Python path. The loader verifies terminal ledgers, checkpoints, inputs, clocks and trajectories. The within-snapshot Gkeyll term at all three final sites is independently checked against the native moment cuts.

Data: A. C. D. Hoffmann et al., [TCV Miller Geometry Parameter Scan](https://doi.org/10.5281/zenodo.20146930) · [Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff). Scientific, non-commercial discussion material. Publication requires approval and co-authorship with Antoine C. D. Hoffmann.
