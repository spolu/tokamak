# E10-C8-V · What does the previous-token head remember?

**Two of the 32 learned directions behave like a spatial sine–cosine pair.** Together they capture 74.6% of the projected value fluctuations. Keeping just the two leading directions of the changes recovers **91.6% of this head’s effect on electron density**, compared with 10.7% for random pairs. The clearest physical links are to density and the electric field across the plasma, not to an individually identified hidden kinetic moment.

[Quadrature and circular filters](spectral.png) · [Physical readouts](values.png) · [Spatial paths](paths.png) · [Methods and code](METHOD.md) · [E10-C8 campaign](../README.md)

The [previous experiment](../stencil/README.md) found that block 2, head 11 of the frozen FAFT XL can replace its eight-way temporal attention with an adaptive blend of the two newest values. Here we examine what it blends. All measurements concern this one head, one checkpoint, eight training pilots and 16 validation simulations. The findings do not establish a two-variable model of the plasma.

## What the two directions represent

At each 2 × 2 × 2 patch, the network computes a 32-component value V before mixing time. The head’s output projection W determines how strongly each direction reaches the rest of FAFT. We measured lengths after W and found the principal directions on **training pilots only**. We examined two signals separately: fluctuations around the binormal mean and changes between consecutive tokens 2 µs apart. The two bases are not identical.

| Signal | Leading direction | First two | First four | First eight |
|---|---:|---:|---:|---:|
| Fluctuation of V | 50.9% | **74.6%** | 80.9% | 87.1% |
| Change in V | 52.4% | **79.8%** | 83.7% | 88.8% |

Across simulations, the leading pair captured 67.2–77.5% of fluctuation power and 73.3–82.8% of change power. These are squared norms of neural signals, not plasma energy. [All 32 directions](principal.csv)

We selected the best single physical match for each direction on the pilots. On validation, the leading fluctuation direction aligned with the patch-mean binormal electric field (median cosine **0.597**), the second with potential (**0.483**). The leading change directions aligned with changes in the binormal gradient of common density (**0.506**) and the density difference across the two binormal cells of a patch (**0.524**). Each match had the same sign as on the pilots in 16/16 runs. These are partial associations, not identities.

## The pair is approximately in spatial quadrature

In a [follow-up](SPECTRAL.md), we measured how the two coordinates vary around the periodic binormal direction y. If one behaves like cosine and the other like sine, the same spatial Fourier component should appear a quarter-cycle apart in the two coordinates. We found a separation close to 90° across several modes:

| Binormal mode | V fluctuation: phase | Coherence magnitude | V change: phase | Coherence magnitude |
|---|---:|---:|---:|---:|
| 1 | +89.5° | 0.817 | −66.4° | 0.552 |
| 2 | +93.2° | 0.914 | −79.9° | 0.893 |
| 3 | +89.8° | 0.926 | −85.9° | 0.914 |
| 4 | +88.1° | 0.868 | −90.0° | 0.874 |
| 5 | +86.5° | 0.621 | −96.8° | 0.636 |

Phase is the angle of mean complex coherence across runs; magnitude is the median run magnitude. For each of modes 1–5 the imaginary component had the same sign in all 16 cases within each basis. The signs in the two columns depend on arbitrary principal-axis orientation; **they do not imply opposite propagation**. The highest mode, 6, is real on this 12-patch grid. [Phase data and ranges](phase.csv)

One possible interpretation is that the head delays both the strength and spatial phase of a turbulent pattern. A moving pattern can then change both coordinates even if its amplitude stays constant. This is a hypothesis about representation: the phase measurement is spatial, not temporal, and does not measure a drift speed or prove that FAFT tracks eddies.

![Spatial phases and coherence in the two learned directions, and matched local versus full-ring fits](spectral.png)

**[Follow-up: E10-C8-P · Phase dynamics](../phase/README.md).** Measured E×B drift reduced phase loss by 55% versus no motion. The binormal mean flow alone performed slightly better. Removing rotation inside the head increased median electron density forecast error by 28.7%. [Interventions](../phase/phase.png) · [Frozen-flow controls](../phase/mean.png)

## Does FAFT actually use the pair?

We projected only the head's **history contribution** onto the two leading pilot directions of V changes, preserving the current value, attention weights and all other computational paths. We then let the remaining layers compute the forecast. A recovery of 0% means as far from intact FAFT as removing this head’s direct history entirely. A recovery of 100% means agreement with intact FAFT. This is separate from error against Gkeyll.

| What reaches the head from history | Density correction recovered | Nine-field correction recovered |
|---|---:|---:|
| Typical random pair of directions | 10.7% | 8.4% |
| **Two pilot directions** | **91.6%** | **79.6%** |
| Binormal modes 1–2 only | 12.6% | 11.2% |
| Binormal modes 3–6 only | 79.7% | 83.2% |

The pilot pair beat all eight random pairs on joint recovery in 16/16 runs. Keeping the pair increased median density MSE against Gkeyll by **2.67%**, versus **37.58%** for removing direct history. The rank-two check used 64 further histories, not the histories that motivated it. The comparison is by rank, not by equal retained signal norm. [Substitutions](substitutions.csv) · [By field](fields.csv)

Two **feature directions** are not the two lowest **spatial modes**. In fact, 86.6% of the head’s history power lies in modes 3–6 on the patch grid. This does not conflict with lower modes carrying particular [transport contrasts](../../channels/README.md): the signals, spatial grids and measurements differ.

## Density and potential both matter

We shifted each selected input family by half the periodic y interval across all eight observations. We recalculated the values but inserted only those values into the intact head’s original newest-query weighted sum. The forecast never saw the altered inputs through any other route.

| Shifted inputs on the value path | Median electron density MSE increase |
|---|---:|
| Common density, keeping ion–electron imbalance | **20.11%** |
| Potential | **12.26%** |
| Parallel second moments, both species | 8.06% |
| Perpendicular second moments, both species | 4.34% |
| Electron M1 | 1.68% |
| Density imbalance, keeping common density | 0.98% |
| Ion M1 | 0.83% |

Each edit increased electron density error in every run. Unlike the [earlier matched-amplitude encoder test](../README.md), these shifts preserve each pattern’s natural amplitude and do **not** make equally large input changes. In particular, the imbalance is usually small compared with the common density. This comparison measures dependence at the observed amplitudes, not sensitivity per unit charge. [All edits](interventions.csv)

![Dimensionality, physical readouts, input shifts through V and physical versus neural substitutions](values.png)

## Can measured fields replace V?

The 32 values let a linear readout recover 54.4% of radial E×B velocity fluctuation power, 52.6% of binormal electric field power, 50.7% of potential power and 47.1% of common-density power. Recovering a physical field from V is not the same as reconstructing V from that field. [Decoding](decoding.csv) · [Local encoding](encoding.csv)

The [spatial decomposition](SPATIAL.md) suggested looking beyond one patch. On a third set of 64 histories, we fit matched local and circular linear filters. The latter can use the entire periodic y line at fixed radial and parallel patch coordinates. We did not refit FAFT.

| Measurements | V fluctuation power explained: local → ring | V change power explained: local → ring | Joint forecast correction recovered: local → ring |
|---|---:|---:|---:|
| Common density + potential | 24.8% → 46.8% | 34.0% → 54.7% | 26.9% → 43.7% |
| Nine native fields | 40.0% → 66.6% | 45.1% → 71.3% | 43.5% → 72.6% |
| Fields, gradients and physical proxies | **62.4% → 78.5%** | **65.2% → 78.3%** | **66.0% → 81.9%** |

With the full feature set, the circular filter improved reconstruction of V changes in 16/16 runs and joint forecast recovery in 15/16. But it missed the [90% substitution requirement](PLAN.md). Its median joint MSE increased 1.52%, with a worst increase of 7.79%. At 5 MW, κ = 1.2 and δ = +0.15 it recovered only **5.1%** of the joint correction and explained **−19.2%** of V fluctuations, worse than predicting zero fluctuation. The best median physical approximation is not a robust replacement. [Ring comparison](ring.csv)

## Where is the signal built?

Block 2’s spatial increment accounted for a median 65.1% of the signed projection along the adjacent V change. We then split both spatial blocks into their constituent operations, tracking the actual attention-weighted history contribution. The largest term was **block 2’s binormal Fourier operation**, with a 51.7% median signed share (39.7–68.4%). Removing just that term from the history contribution raised median density MSE by **15.58%** and joint MSE by **4.24%**. The corresponding density increases from removing the second block's radial and parallel terms were 1.61% and 2.78%.

These are interventions at the head, not removal of entire spatial layers. Signed contributions include cancellation and are not percentages of forecast skill. [Residual decomposition](accounting.csv) · [Spatial paths](paths.csv) · [Bands](bands.csv)

![Signed path contributions, effects of removing each component, and spectrum of the head’s history contribution](paths.png)

## Scope and verification

- [Primary plan](PLAN.md) · [Spatial extension](SPATIAL.md) · [Circular-filter extension](SPECTRAL.md) · [Methods, data definitions and commands](METHOD.md) · [Numerical checks](summary.json). The extensions followed inspection of earlier results. Pilot fits use 152 histories. The three validation panels use distinct last observations from the same 16 simulations; some input frames overlap. No sealed tests or new solver work.
- Direct substitutions checked the cached evaluations within 2.12 × 10⁻⁷ standardized RMS. Additive paths reconstructed projected signals within 7.60 × 10⁻⁷ relative norm. Independently replacing the eight individual tokens before attention summation reproduced both physical substitution score sets on two histories within 4.24 × 10⁻⁶ relative error. Matched local fits were checked against the original pilot normal equations; the frequency-domain regression also passed a direct real-space convolution test.
- This study identifies a compact, spatially structured signal in **one head**. It does not show that the full simulator can dispense with other directions, the velocity distribution or longer history. The [TCV scan](https://doi.org/10.5281/zenodo.20146930) and [Hoffmann et al.](https://doi.org/10.1088/1741-4326/ae4eff) provide the simulation context. Scientific review only.
