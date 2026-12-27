# E10 · Reproduce the radial crossover test

[Plan](../results/E10/replication/PLAN.md) · [Results](../results/E10/replication/README.md) · [Poloidal pilot and equations](SURFACE.md) · [Initial local analysis](CHANNELS.md)

## What counts as replication?

A pair has the same κ, absolute δ and heating power. Each pair gets one vote. Use the signed turbulent ion E×B rate G, its contribution L from binormal modes 1–2 and M from 3–5. Subtract the PT rate from the NT rate separately for each band. At every cell x define

$$D(x)=\big[L_{NT}(x)-L_{PT}(x)\big]-\big[M_{NT}(x)-M_{PT}(x)\big].$$

Thus D > 0 means the NT − PT difference is **more positive** for modes 1–2. It does not mean greater absolute turbulent power in those modes. Average D over x=1–11 and x=12–34 **within a pair**, then over pairs. Do not sum particle rates across successive radii. x is a flux label; the 36-cell grid has centers at $(x+0.5-12)\times 10/3$ mm relative to the LCFS. Indices 0 and 35 are radial boundary cells, excluded as in the pilot. Open lines do not reconnect across z ends.

- **Broad** requires negative mean closed D, positive mean open D and a larger open than closed D in a majority of pairs, on the full primary window **and each half**. `broad` is the indicator on *one* row. `both_signs` counts the stronger claim for individual pairs, not just an increase. `closed_negative`, `open_positive` and `rise_positive` are separate counts.
- **Location** requires negative mean D at x=10 and positive at x=13 on the primary window, both halves and the spectral derivative. `bracket` is the per-row check. `transitions` lists the first cell on the right of each sign change, without smoothing. `exact` requires all eleven closed means negative and all 23 open means positive. The 34 cells are correlated measurements, not experimental replicates.
- **Composition.** For each arm, compare f=L/G at x=5 and 26, then subtract the PT change from the NT change. f refers to each run's outward turbulent channel, not signed transport including magnetic drift. No division by a nonpositive denominator. This comparison need not agree with the signs of D.

## Panel and time

Only the [fixed train220 and validation16 exports](../results/E0/train220.md) enter the receipt map. Four runs lack partners. The 16 test cases stay sealed. The 104 additional pairs have known local results but had no prior poloidal assessment. `new104` includes `expansion92` and `old12` (original train32 pairs outside the pilot). `pilot12` is the original pilot/validation full-field panel. `pooled116` includes everything. Never add nested panels.

[replica.py](replica.py) requires consecutive slots at 2 µs cadence with each timestamp within 0.05 µs of its slot. All windows use solver revision `6362e2a19fa5`. No wrapping time, interpolation, outcome-dependent timing or resampling.

| Window | Support |
|---|---|
| `common` | Last 200 slots shared across all available signs and powers at each (κ, absolute δ). Primary. |
| `early`, `late` | First and second 100 slots of `common`. |
| `terminal` | Last 200 slots in each run, **not** necessarily the same ages. |
| `shared` | Latest ≤200 final-revision slots common to all powers and triangularities at each κ. |
| `overlap` | Intersection of the two terminal tails if ≥60 slots, as in the pilot. Only 96 pairs qualify. Use as a bridge, never as the primary estimate. |
| `spectral`, `turn`, `open` | Same ages as `common`, changing only the indicated derivative or boundary convention. |

## Integrity and physics

[replica_inputs.py](replica_inputs.py) checks controls, clocks, marker pins and labels against the same [offline evidence](CHANNELS.md#authorized-offline-inputs-only). Use verified local objects when available. For missing objects, use the [E0 export endpoint](../results/E0/exports.md) without credentials, redirects or bucket enumeration. Verify `_verified.json` against the known digest. Request only `core/fields.npy` and `core/geometry.npz` with exact `If-Match`, range, size and advertised SHA-256 checks, then hash the entire reassembled object **before** decoding. Reuse geometry only on a full SHA match. The derived private cache retains just ion density and potential over the union of needed times and a receipt linking its hash to the source. It contains no temperatures, neural outputs or distribution functions. Compare all retained frames at z=8 and x=5,12,26 against independent E0 cutouts. The analysis verifies the receipts and bytes again.

The pilot computed density from M0 and potential from `core`. The replication uses the same density in the E0 core primitive export. Reproduce the 12 original pairs on the exact overlap and terminal windows at every radius, separately for both signs and the three rates. Check [E0's](../e0/reference.py) nonperiodic endpoint y derivative at the historical outboard sites, separately from the primary periodic calculation.

Use the [frozen shell method](SURFACE.md#what-the-integral-measures). Subtract the binormal mean per frame and angular position. Sum real cospectra weighted by $3L_y\,\Delta z\,J$; no phase matching across angles. The three identical sectors are a geometric convention, not three samples. `rate` is in 10²⁰ ions/s. For `normalized` divide by each run's own $dV/dx$ **before pairing**, giving 10²⁰ m⁻² s⁻¹. Use the actual lower/upper deck shifts on closed cells at cell centers, one-sided z ends on open cells. `turn` uses a full-turn map identification on closed cells; `open` deliberately uses one-sided z even there. `spectral` replaces the y derivative symbol by the continuum wavenumber (zero Nyquist). No control changes the underlying solver, resolution or sector width.

The [primary moment calculation](surface.py) and [independent direct Fourier projection](surface_check.py) evaluate the three rates separately. The latter cancels J analytically. It also checks the summed measure against the Miller volume derivative. The first new shape exposed a one-spacing roundoff difference in the nominally axisymmetric geometry. [The implementation note](../results/E10/replication/PLAN.md) fixes the tolerance and checks against full cell-wise weights and metric factors. No adjustment of n or φ, clipping, low-density masking or invalid-cell omission. `flagged_G` is the additive contribution at nonpositive ion density to the centered product with **unchanged** means. It cannot exclude indirect numerical effects.

## Output dictionary

All paths below are under [results/E10/replication](../results/E10/replication/).

- `profiles.csv`: one pair, window and radius per row, both arms' rates and measures. `mechanism.csv`: primary windows, density flags and [two separate exact decompositions](SURFACE.md#where-the-difference-enters). `N`, `V`, `O`, `A` and `measure` split the **low-band** contrast into density and velocity RMS, temporal amplitude overlap, amplitude-weighted phase and shell weight. `order_*` averages alternative replacement orders. `*_geom`, `*_fields`, `*_parallel` split a given band via the conversion coefficient, density–potential covariance with the y derivative and the z-derivative correction. The latter is not parallel exhaust. Do not sum across decompositions. `audit.csv`: geometric and numerical discrepancies, sample lengths.
- `tests.csv`: signed regional changes and crossing counts by panel, window, weighting and stratum. `equal_geometry` weights each (κ, absolute δ) equally for means; counts and medians remain pair statistics. `omit_geometry` removes all powers of one shape group. `means.csv` gives the 34 mean and median radial contrasts and sign counts. `pairs.csv` records the main regional scores per pair. `shares.csv` contains the edge-to-SOL comparison. `accounting.csv` averages the two factor decompositions at four radii.

**Post-hoc interpretation checks.** `locations.csv` distinguishes the regional criterion from both bracketing signs **per pair** at x=10 and 13, the adjacent signs at 11 and 12, and the full 34-cell sign pattern. It also pools the three tested magnitudes ≥0.30; that cut was not an a priori threshold. `composition.csv` tests uniform scaling at the four named sites with strictly positive G. Write $b=(L-M)/G$. Then $D=\operatorname{mid}(b)\,\Delta G+\operatorname{mid}(G)\,\Delta b$, exactly per pair. The first term is the difference at unchanged band composition, the second is the change in composition. These are not physical interventions.

## Public reproduction

Use the E1 environment from the repository root. No retrieval needed.

```sh
set -eu
export PYTHONPATH="$PWD/e1:$PWD" OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=1
py=e1/.venv/bin/python
src=results/E10/replication
dst=$(mktemp -d)
$py -B -m e10.replica_report "$src" "$dst"
for k in tests means pairs shares accounting locations composition; do cmp "$src/$k.csv" "$dst/$k.csv"; done
$py -B -m pytest -q -c e1/pyproject.toml --tb=short e9 e10
(cd e1 && uv run --offline --locked --no-sync --with matplotlib==3.11.2 python -B ../results/E10/replication/plot.py)
```

## Authorized full-data reproduction

Only with approved transfer scope and a trusted offline `PANEL` map. If the compact cache already exists, skip acquisition. Only the first command after setting the paths performs remote reads. The transfer journal reserves bytes before each attempt and includes failed retries. The reader bounds time, disk space and transfer, checks HOLDs, and locks its destination. The scorer can run concurrently in a separate directory with bounded `--wait`. Do not repeat a completed acquisition. Keep logs, private receipts, compact fields and per-pair work files out of Git.

```sh
umask 077
base=.cache/e10-replication-replay
$py -Bu -m e10.replica_inputs e1/.private "${PANEL:?private offline index required}" "$base/source" --workers 10
$py -Bu -m e10.replica "$PANEL" "$base/source" "$base/analysis"
$py -Bu -m e10.replica_report "$base/analysis" "$base/analysis"
for k in "$base"/analysis/*.csv; do cmp "$k" "$src/${k##*/}"; done
```
