# E5 · A density collapse confined to one radial patch

**The stripe is present in the prediction. It is not a blank pixel, a missing radius, or a feature of the corresponding Gkeyll run.** The most severe dips line up with the model's two-cell radial patches. A change to the potential history delays the collapse. Neither a single bad position vector nor the root cause of the initial potential error is established.

![Frame 943, patch alignment, onset by heating power and counterfactual branches](stripe.png)

## Identify the frame

[Atlas](https://tokamak-tcv.s3-website.fr-par.scw.cloud/shaping/?run=d0592) · Deep XL MSE, cold `d0592` / training coordinate `00148`, κ = 1.50, δ = +0.30, 0.1 MW. G943 is frame 43 of the fixed window and frame 89 of the matched window. Both show the same prediction. The electron density at (x, y, z) = (7, 21, 8) is 19.7581 and the full-field scale limit is 51.7884 in 10¹⁸ m⁻³, matching the screenshot. Indices are zero-based. The two dark columns sit 3.50 and 3.83 cm outside the separatrix, not at the open/closed boundary.

Mean over the 24 binormal cells at z = 8, G943 (nominal 1,886 µs). Density in 10¹⁸ m⁻³:

| Source | x = 21 | 22 | 23 | 24 |
|---|---:|---:|---:|---:|
| Gkeyll electrons | 4.67 | 4.58 | 4.67 | 4.28 |
| Model electrons | 5.03 | 1.76 | 0.63 | 4.83 |
| Gkeyll ions | 4.70 | 4.62 | 4.70 | 4.25 |
| Model ions | 4.98 | 1.51 | 0.10 | 4.80 |

**Dark means close to zero.** The white triangle marks the selected radius. The `!` on the map is due to ions, not electrons: 99 and 1,029 nonpositive ion samples at x = 22 and 23 out of 2,400 each in G901–1000; no nonpositive electron densities there. At G943, 287 of the 293 nonpositive ion cells in the entire volume lie in those two columns. At 1 MW with the same geometry the midplane ion means there are 4.94 and 5.00. The geometry and frame-zero densities are smooth across these radii.

## Test the patch hypothesis across the atlas

For each of 33 possible starts, compare the two-cell mean ion density to the mean of its two immediate outer neighbors:

$$R_x = (\bar n_i[x]+\bar n_i[x+1])/(\bar n_i[x-1]+\bar n_i[x+2]),\qquad x=1,\ldots,33.$$

Use all native samples, including invalid ones. For the census the bar means an arithmetic average over 100 frames and y at z = 8, not the transport estimator. All ion denominators here were positive. Take each run's minimum **before** checking alignment. An even start identifies the two radial cells decoded from the same patch. An odd start crosses a patch boundary. The 50% threshold is exploratory, not a change to the physical screen.

| Cohort | Minimum below 0.5 | Of these, even start | Deepest at x = 22 |
|---|---:|---:|---:|
| Model G901–1000 | 127/1,020 | 127/127 | 92 |
| Model matched to archive age, capped at G1000 | 13/220 | 13/13 | 10 |
| Gkeyll same frame IDs | 0/220 | — | 0 |
| Gkeyll archive endpoints | 0/220 | — | 0 |

The 127 runs cover 73 geometries. Deepest starts: 8 (2), 20 (16), 22 (92), 24 (1), 26 (4), 32 (12). **All 35 outside the selected patch also align.** Counts by ascending power: 57, 37, 28, 5. At cutoffs 0.25, 0.40 and 0.60, 101/101, 123/123 and 133/136 deepest dips align. The lowest Gkeyll ratio was 0.865. The scan is post hoc; powers and neighboring shapes are correlated. No independent trial or significance claim. The 127/127 result is for ion density, not every field or invalidity.

Separate metrics: 94 runs have R₂₂ < 0.5; 114 have at least one nonpositive ion sample at x = 22 or 23. This pair accounts for **100,741/132,965 (75.8%)** nonpositive ion samples but only **226/814** blocked radius-windows across the 34 interior cells in the fixed atlas. In 65 runs these are the only blocked radii. Removing just these two failures without disturbing anything else would raise complete profiles from 822 to at most 887/1,020. This is bookkeeping, not a measured improvement. Electron-temperature failures elsewhere remain.

## Trace through all 16 planes

Four verified saved predictions `00148`–`00151`, 1,000 steps each. Both matched and fixed midplane clips reproduce the decoded 3D fields bit for bit at export precision, all nine fields. Counts of nonpositive ions match the original full-grid diagnostics at all 4,000 steps. No Gkeyll history enters these forecasts. For late onset only, distinguish G101 onward from brief startup violations also present in the higher-power controls. Panel (c) uses instantaneous averages over all y and z.

| MW | First late nonpositive ion in pair | First at z = 8 | First R₂₂ < 0.5 | Frames below 0.5 through G1000 |
|---:|---:|---:|---:|---:|
| 0.1 | G741 | G754 | G750 | 251 |
| 0.5 | G841 | G848 | G849 | 152 |
| 1 | — | — | — | 0 |
| 5 | — | — | — | 0 |

Both low-power cases first cross zero at **(23, 6, 15)**, the end plane. The potential is already falling. At 0.1 MW the pair/neighbor ratio falls from 0.97 at G740 to 0.22 at G756 and never recovers above half. At 1 and 5 MW its late minimum is above 0.91. These are network dynamics, not evidence for a physical boundary instability.

## Frozen-model interventions

[Probe code](../../../../e1/stripe_probe.py) · [model](../../../../e1/forecast/model.py) · [field-aligned mixer](../../../../e1/forecast/mixers.py). FP32 CPU, terminal update 400,000, no gradients. A 2×2×2 non-overlapping patch enters a single encoder and decoder. Radial mixing operates on 18 patch positions, not 36 separate cells. Neighboring columns can communicate through attention but have no overlapping decoder or explicit continuity condition. The output is an absolute moment vector, not a positivity-preserving update.

1. **Check indexing.** `patchify` and `unpatchify` round-trip exact cell IDs. In the open region swap x = 22–23 with 24–25 in all eight frames, geometry and radial position vectors together. After undoing the swap the one-step standardized RMS difference to the archived GPU target is below 4×10⁻⁷ at G746 and G943. No evidence of a hard-coded bad tensor slot. This does not isolate a training-time error.
2. **Move one input at a time.** At G943, full y,z mean ion density at x = 23/25 is −0.035/3.361. Swap just the histories: 3.347/−0.031. Just the learned positions: −0.00009/3.585. Just geometry: 0.007/3.155. A one-step control change from 0.1 to 1 MW hardly moves it. The established collapse travels with history; this does not prove what first triggered it.
3. **Perturb potential.** With full original histories through G739/G839/G739/G739 at ascending power, add ±1 V over y,z at x = 23 in only the newest frame. Take the difference of the mean predicted potential at x = 23 divided by 2 V. Gains: **1.546, 1.425, 0.809, 0.677**. The first two states amplify this disturbance locally. Different states, not a power-only ablation. A one-step diagonal response is not a stability eigenvalue.
4. **Branch before failure.** Start at G739 and G839, two steps before each late violation. For x = 22 and 23, replace just the binormal mean of potential in the initial eight-frame history with the linear interpolation between 21 and 24 at each time and z. Preserve fluctuations, moments and all other radii. No further intervention for 16 steps. In a separate control, replace only radial position vector 11 with the midpoint of vectors 10 and 12 throughout the branch. Unmodified CPU controls agree with the archived runs within 8×10⁻⁶ standardized RMS at every lead, with identical pair counts.

| MW | First violation, original → potential change | Bad pair cells at +32 µs, original → potential change | Whole-grid bad ions at +32 µs | Pair with position change only |
|---:|---:|---:|---:|---:|
| 0.1 | +4 → +18 µs | 216 → 42 | 216 → 42 | 196 |
| 0.5 | +4 → +12 µs | 160 → 44 | 189 → 130 | 148 |

The potential intervention **delays**, not prevents, the failure. At 0.5 MW it leaves 86 violations at x = 21. Changing the position vector alone actually worsens the whole-grid count to 305. No intervention was applied to the atlas. No altered history is asserted to be a valid kinetic state.

## Implication

Strong evidence that the learned instability locks to patch boundaries. Evidence for local feedback through potential. No proof that non-overlapping patches alone cause the initial drift, or that removing them fixes transport. A clean next ablation is stride-one radial decoding with overlapping predictions for shared cells, keeping y/z patching, history, objective, draws and optimizer fixed. Check actual compute cost. Test all starts and both phases, all 3D failures, field and turbulence errors, heating and transport. A less visible stripe is not sufficient. No retraining or correction in this study.

[Window census](census.csv) · [3D onset](onset.csv) · [swaps](swap.csv) · [potential responses](pulse.csv) · [16-step branches](feedback.csv) · [reducers](diagnose.py). Raw predictions, checkpoint and clips are not in Git. For reproduction use [the frozen pilot loader](https://github.com/spolu/tokamak/blob/5213627d97449248095ce47683021c28d19cada1/e1/shaping_pilot.py), verified `e5/shaping-pilot-02` predictions, and the [clip format](../site/README.md). Rows for Gₜ use file offset t−1. `swap.csv` compares the joint swap against the permuted target, all others against the original. Probe densities are full y,z means in 10¹⁸ m⁻³. `pulse.csv` ion responses use those units per volt.

Gkeyll TCV Miller scan: Antoine C. D. Hoffmann et al. [Dataset](https://doi.org/10.5281/zenodo.20146930) · [Paper](https://doi.org/10.1088/1741-4326/ae4eff).
