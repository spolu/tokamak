# E10 · Which gyrotropic moments can we measure?

**Full 5D DG supports all 12 raw moments per species through degree five.**
The first six reproduce simultaneous native diagnostics to <8×10⁻¹⁵ relative
RMS. The other six are projections, not independently validated solver outputs.
Using only 5D cell means gives **23–24% error in v⁴ and 30–41% in v⁵**, even
with exact integration of the piecewise constant approximation.

One separate [E0 training run](../../../E0-noise-floor/draft/report.md),
00193 (0.5 MW), frames 25, 125 and 550. Both species, all 36×24×16 spatial
cells, uniform weights. Not the 1 MW [fluid trials](PLAN.md). No evolution,
closure fit or forecast test.

## What the cells retain

Let w = μB/m and d = p + 2j. Each field is the raw velocity integral of
v∥ᵖ wʲ against the distribution, divided by **n₀ v₀ᵈ**. Here n₀ = 2×10¹⁹ m⁻³,
v₀ = √(100 e / m) = 4.194×10⁶ m/s for electrons or 6.896×10⁴ m/s for ions
(100 eV in joules; solver masses). No division by local density or centering.
At degrees ≤2, 3, 4 and 5 this gives 4, 6, 9 and 12 fields per species.

Ranges across six species–frame pairs. RMS is the dimensionless full-DG
cell-mean amplitude. Errors are RMS differences of spatial cell means divided
by that amplitude. **Velocity means** retain all spatial coefficients but
only the constant velocity mode in each velocity cell. **5D means** retain
only mode 0. Both use the same maps, geometry and exact velocity integrals as
the full projection; neither adds float32 rounding or midpoint error.

| Weight | Full RMS | Velocity means error | 5D means error |
|---|---:|---:|---:|
| 1 | 0.902–1.14 | <10⁻¹³% | 0.22–0.24% |
| v | 0.0371–0.254 | 1.49–1.72% | 1.74–2.22% |
| v² | 1.80–3.12 | 7.15–7.38% | 7.34–7.60% |
| w | 1.64–3.03 | 2.96–4.53% | 3.26–4.88% |
| v³ | 0.297–1.62 | 12.89–14.56% | 13.13–14.82% |
| vw | 0.128–0.429 | 3.02–6.58% | 3.37–7.00% |
| v⁴ | 12.7–26.2 | 22.53–24.11% | 22.79–24.32% |
| v²w | 4.04–8.68 | 10.02–10.77% | 10.30–11.09% |
| w² | 7.23–15.9 | 5.89–7.42% | 6.42–8.01% |
| v⁵ | 4.24–16.6 | 30.15–40.25% | 30.40–40.57% |
| v³w | 1.06–3.21 | 13.82–18.77% | 14.13–19.21% |
| vw² | 0.822–3.11 | 4.62–8.28% | 4.90–8.84% |

Velocity averaging preserves the density contraction. Discarding spatial
modes also changes the cell mean after weak Jacobian division. Conversely,
the mixed P₂(v)P₁(μ) mode can change v²w without changing any of the first
six integrals. Neither six exact labels nor the 5D means uniquely determine
that moment. [Synthetic checks](../../../../e1/tests/test_ladder_project.py).

## Projection and checks

* Verified the split, control plan, staged byte counts and SHA-256 receipts
  for the 47 inputs. The E0 source was a prefix, not a complete archive.
  Checked native float64 layouts, MPI coverage, grids and exact simultaneous
  clocks and revisions (25/125: `75c25360e3de`; 550: `6362e2a19fa5`). Static
  geometry carries the later revision; serial velocity maps have no revision
  metadata. Checked their digests, bounds, shape and positive slopes.
* Integrated all 48 hybrid modes on the mapped 12×8 velocity grid, one x slab
  per MPI box at a time. The stored distribution includes the phase Jacobian.
  Used the `gyrokinetic_mom_3x2v_ser_p1` prefactor π Δξᵥ Δξμ/(2m) on reference
  cells. Four Gauss nodes in v and two in μ integrate through degrees seven
  and three, including the basis factors. No extra velocity Jacobian.
* `jacobgeo` was absent. Reconstructed J independently at the interior
  two-point Gauss nodes per axis: `cmag` = J B/√g₃₃ and `B3` = B/√g₃₃
  (`derived_geo_quad_3x_Ser_p1`, `calc_metric.c`). Used their **nodal ratio**,
  not a ratio of cell means or a fit to M0. For the moment weight used
  `bmag_corn`, not the interior B. Projected products to spatial P1 before
  [weak division by J](../../../../e0/physics.py). For B² used three Gauss
  nodes per axis to integrate the product and P1 test function exactly.
* Compared all eight spatial coefficients and the spatial means separately
  to M0, M1, M2par, **M2perp/2**, M3par, **M3perp/2** after normalization.
  All 36 checks passed the 10⁻¹⁰ relative RMS gate. Maxima: 6.67×10⁻¹⁵ DG,
  7.56×10⁻¹⁵ cell means. [CSV](projection.csv) reports fractions, not percent;
  blank reference columns mean no native comparison.

These are moments of a finite, truncated DG representation. Accurate
integration does not establish velocity-tail convergence, positivity,
realizability, or predictive value. Three selected snapshots cannot establish
transfer to other powers, grids or shapes.

[Projector](../../../../e1/gyrofluid/ladder/project.py): from the repository
root, `PYTHONPATH=e1:. python -B -m gyrofluid.ladder.project "$NOISE"` with the
verified local E0 noise root and a fresh output path. Writes only the aggregate
CSV; `measure()` returns the rows without writing.
