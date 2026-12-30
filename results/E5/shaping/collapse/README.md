# E5 · When the inner density collapses

**The failure spreads in two-cell radial patches, but it does not start from an otherwise steady profile.** Before the first pair loses half its density, electron temperature has already dropped across all 12 closed-field radii. A frozen-model probe finds a strong dependence on how a voltage disturbance lines up with the patches, including in runs that never collapse. Patching likely shapes the failure. It is not a sufficient explanation for why only some trajectories fail.

[Atlas · d0075](https://tokamak-tcv.s3-website.fr-par.scw.cloud/shaping/?run=d0075) · [Earlier ion stripe](../stripe) · [Timing](onset.csv) · [History](history.csv) · [Neighbor changes](edges.csv) · [Atlas census](census.csv)

![Four heating powers, the failing midplane, the sequence of radial losses and two frozen-model probes](collapse.png)

## What the screenshot shows

Deep XL MSE, cold `d0075`, κ = 1.15, δ = −0.525, 5 MW. G938 is frame 38 of G901–1000, nominally 1,876 µs. The electron-density color limit is 8.9454 and fluctuation RMS is 0.28685, matching the screenshot. Throughout this note density is in 10¹⁸ m⁻³. **Blue is negative.** At the outboard midplane, 66 electron densities are nonpositive: all 24 binormal cells at x = 8, 16 at x = 9, all 24 at x = 10 and two at x = 11. There are 1,811 such cells in the full 3D frame, 1,802 of them inside the separatrix. The white marker is at x = 12, just *outside* the affected region. Its positive density does not mean the trajectory is physically usable.

The [earlier stripe](../stripe) was a local two-cell **ion** failure at x = 22–23 in the scrape-off layer. This time the entire **closed region** (x = 0–11) loses most of its density. The earlier two-cell ion test does not flag `d0075` (minimum ratio 0.645, cutoff 0.5). The raw 3D predictions reproduce all nine displayed fields exactly at export precision. No rendering, clipping or missing-value explanation.

## Sequence of events

All four powers use the same geometry and initial fields. Panels (a), (c), (d) and (f) take signed arithmetic means over all 24 × 16 binormal and field-aligned cells at each radius. These describe the network, not a physical volume integral. The dots mark the first fall below half of each cell's own G400–499 mean after that window. Neither the dots nor the colors determine the physical screen.

| MW | Closed mean nₑ, G400–499 → G901–1000 | First pair below half (individual frames) | Next pair | First invalid electron temperatures | First nonpositive nₑ |
|---:|---:|---|---|---:|---:|
| 0.1 | 29.28 → 31.98 | — | — | — | — |
| 0.5 | 29.53 → 32.64 | — | — | — | — |
| 1 | 32.16 → 0.92 | x8/9: G644/645 | x6/7: G650/650 | G647 | G649 |
| 5 | 32.26 → 0.96 | x6/7: G517/516 | x8/9: G522/522 | G521 | G527 |

Last two columns: first closed-region failures from G101 onward, separating startup. Parallel and perpendicular electron temperatures first fail in the same frame at each high power. At 5 MW, both first fail in x = 6. The first nonpositive electron density appears later at (8, 3, 3); at 1 MW it appears at (8, 3, 1). The closed mean drops below 5 at G535 and G666 respectively and stays below 5 through G1000. The screenshot is about 0.8 ms **after** the 5 MW collapse.

**Earlier changes span multiple patches.** At 5 MW the closed mean electron temperature falls from 230 eV in G400–499 to 212 eV at G500 and 202 eV at G510. At G510 all 12 radial means are lower and eight are down over 10%, while closed mean density is still 30.49. At 1 MW the decline is 198 → 155 eV by G636, with 11 radii down over 10%. At the same two dates neither lower-power control has a single radius down that much. These are native temperatures calculated before averaging, with positive electron densities. They identify a precursor, not the cause. The closed mean potential also changes sharply: −250 V at G510 to +300 V over G901–1000 at 5 MW.

At x = 12, 5 MW, the atlas's weighted midplane density falls from 10.94 to 0.61 between the two 100-frame windows. Turbulent particle flux falls from +7.73 to −0.26 in 10²⁰ m⁻² s⁻¹. Density–radial velocity correlation changes from +0.33 to −0.37. This is a loss of outward transport with a small negative residual, not evidence for a large physical inward flux.

## Do cells in a patch move together?

For x = 4–11, take the change in nₑ over one 2 µs step. Subtract the change of each neighboring cell. Compare the RMS of these differences **across** patch boundaries (5→6, 7→8, 9→10) with RMS **within** patches (4→5, 6→7, 8→9, 10→11). A ratio near one means no strong preference. A high ratio means cells in the same patch change together. Use the same edges and dates in the lower-power controls.

| MW | Event window | nₑ profile, earlier G401–499 | nₑ profile, event | nₑ native, event | φ native, event |
|---:|---|---:|---:|---:|---:|
| 5 | G511–528 | 0.95 | **4.92** | 1.39 | **4.27** |
| 0.5 | G511–528 | 0.94 | 0.92 | 1.06 | 1.01 |
| 1 | G637–654 | 0.95 | **5.85** | 1.33 | **3.81** |
| 0.1 | G637–654 | 0.92 | 0.80 | 1.01 | 1.00 |

Profile: average over y,z before taking the RMS. Native: compare at the same individual y,z, then take RMS. The density effect is strongest in the coherent radial profile, not equally large in every eddy. Doubling each event window to 36 steps gives profile ratios of 4.52 and 4.60 at 5 and 1 MW. The first isolated pair changes between powers, but the paired motion persists. Timing and the eight-cell band were selected after inspecting the trace.

## Frozen checks, not corrections

**[Pulse response](phase.csv).** In the newest of eight history frames, perturb only potential over x = 4–11, uniformly in y,z. Use two cycles of `++−−` or `−++−`, each sign worth 1 V. The first moves both cells in each patch together; the second moves them oppositely. Evaluate both signs of the entire perturbation. Measure the RMS of (positive branch − negative branch) / 2 V over the same eight radii and all y,z. The moment fields, geometry, controls and older frames are unchanged. Subsequent steps have no forcing.

| MW | Last history | +2 µs nₑ response, together | Opposite | Opposite / together |
|---:|---:|---:|---:|---:|
| 0.1 | G636 | 0.02347 | 0.13015 | 5.54× |
| 0.5 | G510 | 0.02719 | 0.13260 | 4.88× |
| 1 | G636 | 0.01953 | 0.11330 | 5.80× |
| 5 | G510 | 0.01573 | 0.08282 | 5.26× |

The one-cell shift matters even in the controls. The largest absolute response is **not** in a collapsing run. The two pulses have the same support, mean and RMS, but differ in their jumps at individual radii. The radial background is not translation invariant. This measures sensitivity, not a stability eigenvalue or the effect of replacing the architecture.

**[History changes](branches.csv).** In each of eight frames, take the difference between the G400–499 mean potential profile and that frame's y,z mean over x = 4–11. Split the difference into its mean in each radial pair and the residual within the pair. One branch restores just the within-pair differences. A second moves just the pair means toward their earlier values, scaling that shift down to match the first branch's RMS. Both leave all moments and spatial fluctuations about each radius's mean unchanged. Apply once, then predict 18 frames with no further changes. These artificial histories are not asserted to be physical states.

Mean nₑ in cells 6–9, all y,z. Parentheses give the first nonpositive electron density anywhere in the closed region during the 36 µs probe.

| MW · history end | Initial nₑ | Original at +36 µs | Shift pair means | Restore pair differences | Shift RMS |
|---|---:|---:|---:|---:|---:|
| 5 · G510 | 28.28 | 1.95 (G527) | 2.41 (none yet) | 1.39 (G528) | 8.02 V |
| 1 · G636 | 28.24 | 3.28 (G649) | 3.50 (G650) | 4.25 (G648) | 13.70 V |

**Neither change prevents the large density loss.** At 5 MW, shifting pair means avoids zero crossings through G528 but still loses 91% of the starting band density and leaves 1,022 closed-region parallel electron-temperature failures. Restoring within-pair differences moves the first crossing one step later at 5 MW and one step earlier at 1 MW. These interventions are late in the drift. They do not remove patching.

The unmodified FP32 CPU controls reproduce the original GPU trajectories over 18 steps to within 2.34 × 10⁻⁵ standardized RMS per step. All six closed-region violation counts agree exactly. Across the whole grid, a perpendicular ion-temperature count differs by at most one cell at 1 MW. No density count differs.

## How often does it happen?

Define severe depletion without using parity or flux: mean electron density below 5 over x = 0–11, y and 100 frames at z = 8, including negative values. Then identify the radius with the lowest mean. The cutoff is exploratory, not a replacement for the density screen.

- **36/1,020** fixed-age model runs, 32 shapes. By ascending power: 2, 2, 10, 22. In all 36 the minimum lies on the first cell of a radial patch: x = 6 (1), 8 (12) or 10 (23). Only 3/984 other runs have an even minimum. Cutoffs of 2 and 10 give 35/35 and 36/38 even minima. These are correlated forecasts, not independent trials.
- The 36 account for **35 of 36 inward separatrix fluxes** and 267,244/313,474 (85.3%) nonpositive electron-density samples at the 34 interior midplane radii. Only eight also meet the earlier severe two-cell ion-dip criterion. The two failure patterns overlap but are not interchangeable.
- At matched ages, **7/220** model runs meet this definition. They are exactly the seven inward-flux cases. **0/220** corresponding Gkeyll windows meet it; the lowest closed mean is 25.25.

There is no Gkeyll trajectory at `d0075`, an intermediate coordinate. The four surrounding 5 MW training runs (`00003`, `00007`, `00035`, `00039`) offer same-frame checks against their **own** predictions. All four models collapse. At x = 12 their matched densities span 0.54–0.66 versus 9.85–10.32 in Gkeyll. This rules out a failure limited to the new intermediate grid. It does not give a reference solution at the screenshot coordinate.

## Interpretation and reproduction

The model [encodes and decodes fixed pairs](../../../../e1/forecast/model.py) along x. Cells in each pair share a token; their neighbors across the boundary do not. This makes the observed pairing plausible. There is also no constraint that enforces positive density, admissible temperatures or a particle balance through an autonomous rollout. No direct comparison with an unpatched network exists. The clean test is to remove just radial pairing (1×2×2) while holding history, loss, sampling, depth and training exposure fixed. Check both the pair signature and the earlier thermal drift, full-grid failures and transport. Losing the visible stripes alone is not success.

[Reduction](diagnose.py) · [Figure](figure.py) · [Interventions](../../../../e1/collapse_probe.py) · [Rollout loop](../../../../e1/stripe_probe.py) · [Tests](../../../../e1/tests/test_collapse_probe.py) · [Frozen replay source](https://github.com/spolu/tokamak/blob/b1b7ee1aa8a089279ba0be03a3c9347217731625/e1/shaping_dense.py)

Use the verified `e5/shaping-dense-01` predictions and stats for `d0072`–`d0075`, native shape `s018`, original train220 scales, atlas measurements and [midplane windows](../site). Gₜ maps to row t−1. `trace` verifies the six grid counts at all 4,000 steps and the full four 100-frame midplane clips. `history` uses the Gkeyll moment convention and the same radial drift and averaging rules as the atlas for separatrix quantities. Closed-region statistics have equal cell weights. Missing temperatures after collapse are not imputed. Use `stripe.diagnose.cohorts` in atlas order; `export` takes traces, cohorts, atlas, history rows, edge rows and local probe evidence. No new solver run, training, held-out measurements, atlas edits or modification of saved forecasts.

Gkeyll TCV Miller scan: Antoine C. D. Hoffmann et al. [Dataset](https://doi.org/10.5281/zenodo.20146930) · [Paper](https://doi.org/10.1088/1741-4326/ae4eff).
