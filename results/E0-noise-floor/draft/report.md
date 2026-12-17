# How much does a hidden kinetic change alter the next Gkeyll frame?

**E0-noise-floor · 17 December 2026 · Working draft** · [PDF](report.pdf)

Can two kinetic states that look identical in a single nine-field snapshot give different predictions 2 µs later?

**Yes, at all three checkpoints.** The starting fields matched at float32 precision. The next frames differed mostly in the binormal mean of electron parallel momentum and potential. A much smaller perturbation also produced comparable or larger differences.

### One-step loss on the nine forecast fields

| Starting frame | Persistence | A/B · tiny change | A/C · hidden change | A/archive |
|---|---:|---:|---:|---:|
| 25 · initial transient | 0.102790 | 0.001080 | 0.001700 | 0.007960 |
| 125 · flow development | 0.148457 | 0.003557 | 0.002815 | 0.005918 |
| 550 · late turbulence | 0.115649 | 0.005170 | 0.0000181 | 0.008894 |
| **Mean** | **0.122298** | **0.003269** | **0.001511** | **0.007590** |

Persistence copies the current frame. The other columns compare an unchanged restart (A) with alternative futures. All use nine-field standardized mean squared error (MSE) with provisional scales. No model was trained.

![Pair MSE divided by persistence at each origin, on a logarithmic scale.](paired-loss.png)

*Figure 1. Each point uses the persistence loss at its own start. Lower means closer agreement. Across starts, the ratio of mean losses is 2.67% for A/B, 1.24% for A/C and 6.21% for A/archive.*

**At frame 550, A/B loss was 286 times A/C loss**, although C changed the distribution much more. These are sensitivity measurements, not a model loss floor.

## Designing a paired restart

We used one training trajectory from the Gkeyll TCV Miller scan: run **00193**, elongation κ = 1.7, triangularity δ = −0.6, source power 0.5 MW. Its grid has 36 × 24 × 16 spatial cells and 12 × 8 velocity cells per species. The source is an incomplete archive, but the selected checkpoints and comparison files were complete, decoded and checked. No validation or test run entered this experiment.

### Three branches from each checkpoint

- **A · Unchanged restart.** Reload the archived electron and ion distributions. Compare A with the original continuation to measure how closely a restart reproduces the archive.
- **B · Tiny perturbation.** Add a parallel-velocity slope to both species. The change is about 6 × 10⁻¹¹ in relative distribution coefficient L2. B probes sensitivity to a small, directed change, not pure roundoff.
- **C · Hidden kinetic change.** Alter the correlation of parallel velocity with magnetic moment, changing which particles carry perpendicular energy. Relative coefficient L2 changes by about 6 × 10⁻⁴. The eight moment contractions stay fixed before spatial Jacobian division, while the higher perpendicular energy-flux moment M3perp changes.

B and C each alter just one hybrid basis coefficient per velocity cell: zero-based modes 4 and 15 respectively, out of 48. The addition is ε f₀ cos(2π(j + ½)/24), with ε = 10⁻¹⁰ or 10⁻³, constant coefficient f₀ and binormal cell index j. The outermost radial and field-aligned cell layers remain untouched. No evaluation cells are omitted.

### Were the C starts really indistinguishable?

The state contains M0, M1, M2par and M2perp for each species, plus electrostatic potential φ. These encode density, parallel momentum and two kinetic energies up to fixed mass factors. We measured the actual solver diagnostics after it recomputed φ and before it advanced.

| Frame | Start → target (µs) | A/C unequal float32 values | M3perp change, e / ion |
|---|---|---:|---:|
| 25 | 50.001747 → 52.000825 | 0 / 124,416 | 3.38e−4 / 1.21e−4 |
| 125 | 250.002249 → 252.003449 | 0 / 124,416 | 2.71e−4 / 9.84e−5 |
| 550 | 1100.031751 → 1102.031572 | 0 / 124,416 | 3.12e−4 / 8.75e−5 |

M3perp changes are relative L2 over all spatial DG coefficients. Native float64 outputs were not bitwise identical: the largest A/C relative cell-mean RMS differences were 3.09 × 10⁻¹⁵ for the eight moments and 1.34 × 10⁻¹⁴ for φ. B, by contrast, changed 1,622, 437 and 421 stored values at the three starts. Its initial standardized MSE was of order 10⁻¹⁸.

**Nine verified continuations.** Each branch advanced to the exact archived next 3D timestamp in 710–836 adaptive steps. All 198 selected diagnostic files passed digest checks. We reproduced the scores with Postgkyl and checked the serialized data blocks independently.

## Where the trajectories separate

Write each field as its mean over the binormal coordinate y at fixed (x, z), plus the residual. These components are orthogonal on our uniformly weighted grid. Their squared errors add exactly when both use the same per-field scale. This is a spatial decomposition, not a time average or a test of statistical stationarity.

### The mean carries nearly all the paired loss

| Comparison | Mean component’s share of MSE | Fluctuation component’s share |
|---|---:|---:|
| Persistence | 4.13% | 95.87% |
| A/B · tiny change | 99.03% | 0.97% |
| A/C · hidden change | 99.59% | 0.41% |
| A/archive · restart | 99.39% | 0.61% |

In other words, persistence misses mostly the evolving fluctuations. The restarted solutions disagree mostly about the binormal mean. A single aggregate MSE hides this difference.

### Two fields dominate the response

Each entry below is a **percentage of the archived one-step RMS change** of that field. In the fluctuation columns, subtract the y mean from both the difference and the archived change before taking their RMS. These are not percentages of the field amplitude or shares of MSE.

| Frame | Pair | φ full | φ fluct. | Electron M1 full | Electron M1 fluct. |
|---|---|---:|---:|---:|---:|
| 25 | A/B | 25.44% | 0.041% | 8.96% | 0.186% |
| 25 | A/C | 50.69% | 0.079% | 6.31% | 0.135% |
| 125 | A/B | 45.11% | 0.258% | 15.41% | 1.465% |
| 125 | A/C | 46.91% | 0.261% | 13.05% | 1.241% |
| 550 | A/B | 15.01% | 0.192% | 24.52% | 2.876% |
| 550 | A/C | 5.83% | 0.090% | 0.62% | 0.105% |

At frame 25, the A/C potential difference was **15.26 V RMS**, but only **5.46 mV RMS** after removing the binormal mean. That mean is not a harmless constant: a single global offset accounts for only 0.31% of the squared difference. The remaining spatial variation could affect electric fields and flows. We did not measure a transport response.

At frame 125, the B − A and C − A spatial patterns nearly coincide: cosine similarity +0.99993 for φ and +0.99998 for electron M1. At 25 they point in opposite directions (−0.99990 and −0.99737). At 550 the cosines are +0.96574 and −0.98092. Such alignment is consistent with a shared sensitive spatial structure. It does not identify a physical or numerical mechanism.

## Why these numbers are not a loss floor

Under squared error, the best deterministic forecast is the conditional mean. For two independent futures drawn from the same conditional distribution, the expected pair MSE is twice the irreducible MSE. **These branches are not such draws.** B changes the observed fields. C matches one snapshot; we did not match the eight-frame history. A/archive changes the numerical execution. Neither halving A/B nor subtracting it from A/C isolates closure error.

### Numerical checks and limits

- **Restart fidelity.** The A/archive potential RMS differences were 28.37%, 55.57% and 67.91% of the archived increments. Frame 125 triggered the original 50% review stop. After review we retained 125-A and later 550-A as flagged paired controls, not successful archive reproductions. All other fields passed the threshold.
- **Numerical execution.** The archive used two A100s. Each restart used one RTX PRO 4500 Blackwell GPU. Frame 25-C used a different physical device from 25-A/B; each later triple used one physical device. A/B/C required 836/835/834, 736/737/738 and 710/712/710 steps. Equal step counts do not guarantee equal timestep sequences.
- **Sampling.** One trajectory, three selected times, one trial per branch. The first two starts used Gkeyll `75c25360e3de`; the last used `6362e2a19fa5`. Phase labels are approximate. We cannot separate phase, revision and checkpoint effects or infer long-horizon skill.

### Scoring at +2 µs

The train32 scales are unavailable. We estimated each field’s population standard deviation σ from 41,472 archived starting cells. We rounded cell means to float32, then averaged ((X − Y)/σ)² in float64 over all cells, nine fields and three starts, without clipping or masking. Leaving one start out of the scale fit puts A/B at 2.58–2.71% of persistence and A/C at 1.18–1.29%. These are sensitivity ranges, not confidence intervals.

### Conclusion · What would matching Gkeyll mean?

**Matching A/archive would be a major one-step forecasting result.** Gkeyll restarted from both species’ full 5D distributions. A neural operator would use eight frames of nine 3D fields, geometry and power. Across these three starts, the restart’s mean MSE was **0.007590 versus 0.122298 for persistence**: 6.21% as large, or **93.8% lower**. That is a benchmark for this run, not a theoretical limit.

To test that claim on unseen geometries, score forecasts and restarts against the same targets with the same scales. Keep the full-field objective, but check means and fluctuations separately. A model could match the total MSE yet miss the fluctuations that drive transport.

The stronger goal is to preserve transport, spectra and fluctuation distributions over long rollouts at 1% of Gkeyll’s end-to-end compute. Isolating closure error would require repeated restarts and plausible kinetic states consistent with the same observed history.

### Sources and status

Antoine C.D. Hoffmann et al., [TCV Miller scan](https://doi.org/10.5281/zenodo.20146930), [simulation study](https://doi.org/10.1088/1741-4326/ae4eff) and [scan analysis, §IV.A](https://arxiv.org/abs/2605.01117v3). [Release terms](https://github.com/gkeyllorg/gkyl-paper-inp/blob/bcb47342f9c05f0fdf09491f557de6f181ff9c73/2026_PRL_tcv_miller_scan/SCANDATA.md): scientific, non-commercial use. This working draft does not imply author approval. Co-authorship remains unconfirmed.

[Reproduction instructions](https://github.com/spolu/tokamak/tree/7db1e18/results/E0-noise-floor) · [Restart driver](https://github.com/spolu/tokamak/blob/fb51b22/e0/noise_run.py) · [MSE scorer](https://github.com/spolu/tokamak/blob/fb51b22/e0/noise_loss.py)

[Restart method and verification](../README.md#reproduction) · [E1 objective](../../../PROTOCOL.md#shared-training-objective) · [Scoring implementation](../../../e0/noise_loss.py)
