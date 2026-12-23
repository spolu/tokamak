# E9 · Direct ion flux probes

[Results](../results/E9/README.md) · [Plan and input definitions](../results/E9/PLAN.md) · [Protocol](../PROTOCOL.md#e9--how-local-is-transport)

[Outward follow-up and commands](../results/E9/outward/README.md) · [Frozen six-lead plan](../results/E9/outward/PLAN.md)

## Reproduce from public files

From the repository root, use the [E1 environment](../e1/README.md). No training payloads or remote access needed for the tests or plots.

```bash
export PYTHONPATH="$PWD/e1:$PWD" OMP_NUM_THREADS=3
e1/.venv/bin/python -B -m pytest -q -c e1/pyproject.toml --tb=short e9 e10
e1/.venv/bin/ruff check --config e1/pyproject.toml e9 results/E9/plot.py
e1/.venv/bin/ruff format --config e1/pyproject.toml --check e9 results/E9/plot.py
(cd e1 && uv run --offline --locked --no-sync --with matplotlib==3.11.2 \
  python -B ../results/E9/plot.py)
```

## Authorized local inputs only

E9 reads verified E0 and E3 caches, never raw archives or tests. Under the private root: `inputs/` (eight pilots), `h1/receipts/` (train32 and validation16 manifests, clocks, geometries and diagnostic cuts), `fig11/` (authenticated final 200 validation frames), `e3/weights/` (original nine-field `faft-zero-xl-400k`), `free2/w01/` (E3 evidence) and `fidelity/panel/faft-zero-xl-400k/` (existing E3 warm forecasts). Do not publish fields, per-origin predictions, checkpoint payloads or per-history derivatives.

Use a new private destination. Run sequentially. This uses small CPU fits; the frozen XL probe used MPS. Set `--device cpu` for a CPU-only replay. Floating-point details, especially the dual basis and gradients, may vary by backend.

```bash
set -eu
umask 077
export PYTHONPATH="$PWD/e1:$PWD" OMP_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=2
py=e1/.venv/bin/python
src=e1/.private
d=.cache/e9-reproduction
mkdir -m 700 "$d"
$py -Bu -m e9.dataset "$src" "$d/data"
$py -Bu -m e9.probe "$d/data" "$d/probes"
$py -Bu -m e9.score "$d" "$d/tables"
$py -Bu -m e9.local "$d" "$d/tables"
$py -Bu -m e9.delay "$src" "$d/data" "$d/tables"
$py -Bu -m e9.faft "$src" "$d/data" "$d/faft" --device mps
$py -Bu -m e9.warm "$src" "$d" "$d/tables"
```

## Measurements

- [dataset.py](dataset.py) uses the frozen [E3 readout](../e1/freerun/radial.py) and [E0 native diagnostics](../e0/moment9.py) at z = 8. Hold the final 200 contiguous frames, one solver revision. Sample 126 origins, last observed index 49…174 inclusive. For each horizon h = 5, 10, 25 frames, label `t+1…t+h`; persistence uses `t−h+1…t`. Average over time and binormal sites with normalized Jacobian weights (half weight at the two y endpoints). Use one **joint** center per window: G = cov(ni, vE,x); signed particle flux = mean Γi including grad-B; conductive heat = 1.5 e cov(Ti, Γi). Units: 10²⁰ m⁻² s⁻¹, 10²⁰ m⁻² s⁻¹ and kW/m². Cross-check all targets and past windows via stored E0 drifts and `numpy.cov`. This includes the additional 50-frame trailing control. The features and timing scans instead center each snapshot over y.
- `diagnostics.json`: E0 [block_check](../e0/floor.py) on each 200-frame series, 20-frame blocks. Integrated autocorrelation time = 2 µs × (1 + twice the sum before the first nonpositive lag). Drift compares early and late pairs of blocks. `half_change` compares full 100-frame halves. `half_cells` uses the first interpolated radial half-correlation crossing inward and outward relative to x = 12. `nonpositive` counts densities, parallel and perpendicular temperatures, electron then ion in each pair, over 34 interior radial cells × 24 binormal sites × 200 frames. Across the pilots we retained 23 nonpositive ion parallel temperatures; on validation 11 ion parallel and one electron perpendicular. No nonpositive density on this cut. These are not whole-grid validity checks.
- [views.py](views.py) uses four slots ending at t. Older dynamic entries absent from a view are zeros **after** scaling. Center and scale active measurements on pilots only. Multiply by √(1400 / number of active dynamic columns). The only varying pilot geometry control is signed triangularity; κ is fixed at 1.7. Repeat standardized δ in all slots with gain √140. Power is present only in `Power`, with the same gain. No source or feedback traces. A and D gradients use x = 11 and 13, spacing 3.33 mm per cell. F also uses binormal E×B shear, with potential support to ±2. Distant rings are at distances 6…10 on both sides. In `Stale` only their times change to t−43…t−40. `R0` includes four frames of F plus current G; `R` adds previous instantaneous G and ending-at-t joint G over 10, 20 and 50 µs.
- `G3D`: standardize the nine native channels across 8 × 175 pilot input frames and space. Project onto the span of those 1,400 frames via dual eigendecomposition. Preserve cross-products against all pilot frames (relative Gram residual 6.49×10⁻¹⁵ against stored FP32 cross-products). Use one scalar RMS after centering these coordinates. Components orthogonal to the training span cannot influence this probe. No validation basis, target-guided selection or spatial inductive bias.
- [probe.py](probe.py): 1,402 inputs per slot, a 32-channel linear lift, two causal RoPE blocks with four heads, hidden width 64 in each feedforward network, last-token layer norm and nine outputs. 62,345 parameters per view, not equal active dimension. Minimize equal MSE across three standardized fluxes × three horizons. CPU FP32 AdamW, decay 0.01, cosine LR 0.001 → 0.0001, 512 updates, physical batch four. Draw pilot run and origin uniformly with replacement. Pair initializations and draws by seeds 17–19. No validation selection. Linear control: center the flattened active input on pilots, give it unit mean squared norm, solve ridge with unpenalized intercept and penalty 0.05 × 1,008. Affine controls use one raw scalar and a separate intercept at each horizon.

## Scorecards

- [score.py](score.py): `runs.csv` contains aggregate run errors. `scores.csv` pools equal support over runs, origins and seeds; `rmse` takes the root **after** averaging squared errors. `skill = 1 − MSE / MSE(pilot mean)`. For `within`, subtract each run's mean error per seed and divide resulting MSE by mean within-run target variance. `nonoverlap` uses every 25th origin from 49, not a new fit. `threshold` is the pilot 90th percentile for each target and horizon. Bursts exceed it; reversals require opposite signs to the previous equal-length window. Blank means no support. `contrasts.csv` reports `1 − MSE(added) / MSE(base)` and run wins; seed limits are paired, not confidence intervals. `lags.csv` averages run Pearson correlations between a snapshot measurement at t−lag and a **future block** G. Positive lag here means an older input, unlike `delays.csv` below.
- [local.py](local.py): reconstruct ridge D in physical units from the pilot normal equations. The 14 standardized dynamic columns have equal weight; the four identical δ entries collapse to one with 5.6× the squared weight of a dynamic column. Check all 6,048 validation predictions against the original. To use `local.json`, take the requested horizon's intercept plus Σ coefficient × (input − mean) / std. Use m⁻³, eV, V, m/s and gradients per meter (`d_` prefix); `delta` is dimensionless. `stale.csv` compares the unchanged rule to delaying one group by 80 µs. Positive means the current group helped. Post-hoc.
- [delay.py](delay.py): `delays.csv` averages per-run corr(ring[t], G[t−τ]) over the same anchors t = 49…174. Here G is **instantaneous** and positive τ means the ring follows G. `direction.csv` compares pilot-selected offsets with their negatives, holding ring time fixed, then holding G time fixed (`alternate`). `detrended` removes linear time trends on the 200-frame records before the first comparison. These diagnostics can use both sides of a time point; none feeds the predictors. Check x = 26 on 24 further E0 training cuts.
- [faft.py](faft.py) and [warm.py](warm.py): `warm.csv` uses only t = 99. `XL_wins` compares XL squared error with each method's seed-mean squared error per run. `warm-direction.csv` repeats the seven fixed delays on frames 100…199 only, anchoring instantaneous G at 120…179. Compare each trajectory against itself. `six_outer` first averages the six positive-delay differences within a run, then counts positives. Detrend each 100-frame series separately for the sensitivity check.
- `faft.json`: differentiate G through the first one or ten autonomous steps. Backpropagate from the joint readout in FP64 through FP32 transitions, accumulating all overlapping feedback paths. Compare the 20 µs value with the saved E3 forecast (max absolute difference 1.92×10⁻⁵ in score units). For `all_energy` and `phi_energy`, square standardized input derivatives, normalize to unit sum per run, then average. `lag` is oldest to newest. Gate **only the first transition** using the [E10 definitions](../e10/xl.py): scale the learned change since initialization of one Fourier map or the newest non-self write of one head. Rank RMS over the 16 origins. For potential edits, remove each binormal arithmetic mean, then scale that fluctuation at one radius across all z in the newest frame. Use 16 spectrum-matched random phases per ring, coherent across z. Check x = 10 by ±1% central differences. These gradients and edits measure the model, not kinetic responses.
