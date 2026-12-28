# E10 · Frozen model probes

**XL C8 B8, relative L2, startup-reweighted:** [Results and reproduction](../results/E10/c8/README.md) · [Weights and interventions](c8.py) · [Equal-size controls](c8_control.py) · [Polarization check](c8_polarization.py) · [Reduction](c8_report.py). Use the pinned C8 endpoint, not the four-frame B8 fit.

**E10-SEP · Triangularity and the separatrix scale crossover:** [Findings](../results/E10/sep/README.md) · [Methods](SEP.md) · [Native potential traces](../results/E10/sep/TRACE.md) · [Even–odd test](../results/E10/sep/parity.png) · [Control design](../results/E10/sep/CONTROL.md) · [E10-SEP-B results](../results/E10/sep/phase/README.md) · [Experiment plan](../results/E10/sep/phase/PLAN.md) · [Matched kinetic readout](PHASE.md) · [E10-SEP-T window study](../results/E10/sep/time/README.md) · [Time methods](TIME.md) · [E10-SEP-C full-turn test](../results/E10/sep/turn/PLAN.md) · [Operator checks](../results/E10/sep/turn/OPERATOR.md) · [Original full-turn readout](TURN.md) · [Matched H100 amendment](../results/E10/sep/turn/H100.md)

**Radial crossover replication:** [104 additional pairs and all 116](../results/E10/replication/README.md) · [Radial plots](../results/E10/replication/crossover.png) · [Method and reproduction](REPLICATION.md)

**Poloidal pilot:** [Results](../results/E10/surface/README.md) · [Methods and reproduction](SURFACE.md) · [Radial crossover](../results/E10/surface/radial.png)

**Particle and thermal transport:** [Results](../results/E10/channels/README.md) · [Protocol and checks](../results/E10/channels/PLAN.md) · [Offline reproduction](CHANNELS.md)

**Alignment:** [Ion transport efficiency, phase and triangularity](../results/E10/alignment/README.md) · [Methods and reproduction](ALIGNMENT.md)

## FAFT XL 400k · Ion heat

[Results](../results/E10/xl/README.md) · [Frozen choices](../results/E10/xl/PLAN.md) · [Weight probes](xl.py) · [Interventions](intervene.py) · [Physical readouts](transport.py). This study uses the **original** nine-field `faft-zero-xl-400k` at update 100,000, not E4b or a 1M intermediate. The independent [endpoint manifest](../results/E2/checkpoints.json) pins the state. The E3 loader checks its checksum before weights-only loading, identity, transforms, input markers, architecture, parameter count and finite values. Never run these scripts against sealed tests.

From the repository root, use the E1 environment. `ROOT` points to a private, already verified cache: `e3/weights/` (original endpoint), `h1/receipts/` (E0 metadata, geometry, reference diagnostics), `inputs/` (eight pilots), `fig11/` (authenticated final 200 validation frames), `free2/w01/` (E3 receipts) and `fidelity/panel/` (E3 predictions). No cloud APIs, restarts or training. Only `transfer` needs E3 predictions. Keep per-history observations in a new private directory. `OUT` must not exist yet.

```sh
set -eu
umask 077
export PYTHONPATH="$PWD/e1:$PWD" OMP_NUM_THREADS=3
PY=e1/.venv/bin/python
ROOT=e1/.private
OUT=.cache/e10-xl-reproduction
DEV=mps  # or cpu
mkdir "$OUT"
"$PY" -B -m e10.xl "$ROOT" "$OUT/pilot" pilot --device "$DEV"
"$PY" -B -m e10.xl "$ROOT" "$OUT/validation" validation --device "$DEV"
"$PY" -B -m e10.intervene "$ROOT" "$OUT/edits" --device "$DEV"
"$PY" -B -m e10.atlas "$OUT" "$OUT/atlas.json"
"$PY" -B -m e10.check_law "$ROOT" "$OUT/law.json"
"$PY" -B -m e10.crosscheck "$ROOT" "$OUT/law.json" "$OUT/crosscheck.json"
"$PY" -B -m e10.displacement "$ROOT" "$OUT/diagnosis.json"
"$PY" -B -m e10.transfer "$ROOT" "$OUT/transfer.json"
```

Public-only checks and figure regeneration:

```sh
PYTHONPATH="$PWD/e1:$PWD" e1/.venv/bin/python -B -m pytest -q -c e1/pyproject.toml e10
(cd e1 && uv run --locked --with matplotlib==3.11.2 python ../results/E10/xl/plot.py)
```

### Measurement contract

- **Inputs.** Four observed, standardized frames. Use the fixed offsets in the [plan](../results/E10/xl/PLAN.md) within each final 200-frame tail. Probes predict one frame at +2 µs. Fixed fields and prescribed controls come from that run only. The physical transfer test uses real Gkeyll blocks, not those single-step forecasts.
- **Spectral gates.** Rebuild the exact CPU seed-17 initialization. For block `l`, bin `k`, move all nine 32-channel groups along `W(l,k) − W₀(l,k)` with a real scalar gate. Take the inner product of that displacement with the derivative at the trained weights, including real and imaginary parts. Control draws (seed 815) right-multiply each group displacement by its own signed permutation of output channels; these preserve displacement norm on any fixed activation. Report the ratio of Frobenius norms, not a phase or a fraction of plasma energy. Bins 0 and 6 are real. Results refer to the 12-patch y grid, not a Fourier decomposition of the 24 physical cells.
- **Temporal gates.** At the newest query add `g × (head output − current value)` before mixing the heads. Gate zero leaves the forecast intact; −1 substitutes its own current value. The older tokens and other routes stay active. Report the derivative of each readout with respect to each of 102 gates. Head numbers in the report start at 1. Sensitivities are RMS over histories; squared shares normalize within a gate family, not across the network. The cosine and through-zero slopes pool all relevant gates and four windows inside each run before taking a median across runs.
- **Readouts.** Compute `P`, `X`, `Q` and the scalar-temperature variant in FP64 on the CPU using the actual E0 Jacobian weights, trapezoidal endpoints, native spatial differences, and `bmag`. Match the differentiable readout against the [E3 midplane stencil](../e1/freerun/radial.py) for every history. Backpropagate the resulting adjoint through FP32 FAFT. Detach the E×B drift in both P and X for `fixed_v`; subtract from the full derivative to isolate `velocity_only`. No clipping, masking or physical correction. Require positive ion density for ratios.
- **Validation edits.** Use last input index 86 once in each validation tail. For the first block DC and bin 3 (the strongest nonzero pilot gate), check learned changes and rotation 1 with ±0.02 steps. Check block 2 head 9 the same way, then perform full self-only substitutions for all 17 heads of that block separately. Compare the nine-field standardized full-grid MSE and the physical readouts to the actual next frame. The largest relative RMS discrepancy of the 15 finite-difference checks was 0.13%. On the first validation case at index 86, the CPU vs Apple M4 Max MPS relative norm differences were below 4×10⁻⁶ for levels, spectral derivatives and temporal derivatives.
- **Temperature edits.** At z = 8, change only ion `M2par` and `M2perp` by opposite increments `∓2 e nᵢ/mᵢ` for a ±3 eV change in `Tperp−Tpar`. Hold density, flow and total thermal energy fixed. At the newest input edit one of x = 11, 12, 13; at x = 12 also edit each older input separately. Four balanced random binormal sign patterns use the same pointwise absolute increments. Report half the difference between opposite edits. These are off-trajectory model probes, not perturbed kinetic solutions.
- **Files.** [atlas.json](../results/E10/xl/atlas.json) contains aggregate maps, per-run slopes, controls and interventions. Readout order is `P, X, Q, iso, P_fixed, X_fixed`. Intervention order is `P, X, Q, MSE`; the ablation error table starts with intact then all 17 cuts. [law.json](../results/E10/xl/law.json) stores same-block and next-block scores. [crosscheck.json](../results/E10/xl/crosscheck.json) independently reconstructs separatrix covariances from the E0 reference cuts, including the other 24 train32 runs. [diagnosis.json](../results/E10/xl/diagnosis.json) and [transfer.json](../results/E10/xl/transfer.json) are post-hoc tests on the same validation panel. The former compares profiles from A to 20 µs blocks from B. The latter uses the frozen E3 trajectory with no new observations. MAEs use kW/m², temperatures use eV. Normalized MAE divides each run’s MAE by its own mean absolute target, then gives every run equal weight.

## Reproduce the Axial-T pilot

[Results](../results/E10/README.md) · [Aggregate measurements](../results/E10/pilot.json) · [Model](../e1/forecast/model.py) · [Protocol](../PROTOCOL.md#e10--extract-a-rule)

Frozen-model analysis only. No training, network requests or writes to the input store. Use the [E1](../e1/README.md) Python 3.12 environment (Torch 2.11.0, NumPy 2.5.5). Run from the repository root.

## Public checks

```sh
export PYTHONPATH="$PWD/e1:$PWD"
e1/.venv/bin/python -m pytest -q -c e1/pyproject.toml e10
e1/.venv/bin/ruff check --config e1/pyproject.toml e10 results/E10/plot.py
(cd e1 && uv run --locked --with matplotlib==3.11.2 python ../results/E10/plot.py)
```

## Authorized inputs only

Use local copies and pin SHA-256 from the independent private selection receipts, **not** from the files under test.

| Path variable | SHA variable | Stable checkpoint ID | Fit revision |
|---|---|---|---|
| H1 | H1_SHA | `e1/h1-01/recover/25000.pt` | `c4378ae` |
| WARM | WARM_SHA | `e1/h4-01/warm/recover/03125.pt` | `e638e3e` |
| SCRATCH | SCRATCH_SHA | `e1/h4-01/scratch/recover/03125.pt` | `e638e3e` |

Set INPUTS to the E1 root containing `v1/train/` for the eight verified pilots. We check the checkpoint digest before weights-only loading, model contract, strict state dict, finite parameters, E1 file hashes, marker identity and train32 transforms. Seed 17, CPU initialization as in E1. No pilot refit. Each command creates a new private output directory; use a fresh OUT per reproduction.

```sh
set -eu
umask 077
export PYTHONPATH="$PWD/e1:$PWD"
PY=e1/.venv/bin/python
OUT=.cache/e10-run
DEV=mps  # or cpu
"$PY" -m e10.experiment "$INPUTS" "$OUT/probe" --device "$DEV" \
  --h1 "$H1" "$H1_SHA" --warm "$WARM" "$WARM_SHA" --scratch "$SCRATCH" "$SCRATCH_SHA"
for task in circuit ablate parity; do
  "$PY" -m "e10.$task" "$INPUTS" "$OUT/$task" "$H1" "$H1_SHA" --device "$DEV"
done
"$PY" -m e10.rule "$INPUTS" "$OUT/rule" "$H1" "$H1_SHA" "$OUT/circuit"
"$PY" -m e10.summarize "$OUT/probe" "$OUT/circuit" "$OUT/ablate" \
  "$OUT/rule" "$OUT/parity" "$OUT/pilot.json"
```

The published run used local Apple M4 Max MPS FP32 for the probes, CPU FP32 for the independent forecast check and float64 for reductions. Maximum absolute CPU/MPS discrepancy in per-window, per-field MSE: 4.2×10⁻⁸. Small device-dependent differences expected. Keep detailed outputs private. Only the aggregate JSON and regenerated figures belong in Git.

## Support and averaging

For each pilot, count backward from the last eligible origin (offset 1). History = t−7…t, target = t+1. One frame = 2 µs. Use all nine E1 standardized fields, no clipping or low-density masks. Compute the cell/window mean within each run, then average the eight runs equally. Ratios of panel MSE use these means.

- Discovery: offsets 176, 126, 76, 26. Check: 196, 146, 96, 46. No shared inputs or targets between these panels. Exhaustive head cuts use offset 96. Two preliminary spot checks at offset 101 informed the probe design and overlap two check histories, not the discovery head attribution. These are exploratory checks, not a holdout.
- Follow-up: all eligible origins whose nine-frame windows touch neither panel (3,582). These can overlap each other. The extra parity check takes the midpoint ranks of 32 equal bins per run from this set. Those 256 windows do not overlap one another within a run.
- Full-grid errors include radial endpoints. For gradient diagnostics and the drift rule, remove the binormal mean and use x indices 1–11 and 12–34 separately. Index 12 approximates the separatrix in the [pilot convention](../results/E0/train8-method.md). Centered differences exclude x endpoints; y is periodic. All z included. No claim of independent samples or formal confidence intervals.

## Weight and response definitions

**Inputs.** In each 2×2×2 patch, form eight orthonormal patterns per field: mean, three face contrasts and their products. Entry for position d and mode b is (−1)^(b·d)/√8 in [patchify](../e1/forecast/model.py) order, z fastest. Let W be the encoder and ΔW = W − W₀ relative to seed initialization. For the two φ contrasts Q, overlap = ‖V₂ᵀQ‖²_F / 2 with V₂ the leading right singular vectors. These quantities depend on the input scaling and layer parameterization. They are not physical energy fractions.

**Weight edits.** Replace W by W − ΔWQQᵀ, or use one column. For the matched controls factor ΔWQ = UR and subtract U′RQᵀ with a random orthonormal U′ perpendicular to U (seed 815). This preserves the norm of the hidden displacement for every possible input, not just its expected size. Use 16 controls in discovery and the first four on the check panel. Do not retrain.

**Physical reference.** At cell centers use δφ = 1.5 sin(mπx/Lx) V or 1.5 sin(2πy′/Ly) V, y′ measured from the first edge, m=1 unless specified. The drive is constant along z. Set f to the intact +2 µs forecast. In the [E0 drift convention](../e0/physics.py), the transverse template is

```text
K = b_z / (jacobgeo × bmag)                   # covariant component, not bmag_corn
T = Δt K [(∂y δφ)(∂x f) − (∂x δφ)(∂y f)]   # first-order displacement
D = [F(history + δφ) − F(history − δφ)] / 2
gain = <D,T> / <T,T>        cosine = <D,T> / (‖D‖ ‖T‖)
```

Subtract y means from both D and T. Pool inner products over origins and cells before forming each run's ratio. Each model supplies its own template; weight/head interventions keep the intact template fixed. The along-gradient control differentiates f along the drive axis instead. Halving the drive and doubling D changes the interior electron-density response by less than 0.1% RMS for both drives. The localized pulses are −1.5 and +1.5 V on shells j and j+1 at every lag. Report the squared response fraction by distance to the closer shell.

**Temporal paths.** For the radial template on interior electron M0, backpropagate the scalar inner product of the intact output with fixed T. For a previous-frame perturbation, every path into the forecast crosses time at least once. Clamp each block's newest temporal residual write to its clean value in two perturbed passes. Older tokens still evolve. At each layer record the odd response of each head **before** its output projection and the clamp. Contract with the unclamped output gradient there. This assigns paths by first entry to the newest frame; subsequent within-frame paths remain in the gradient. Normalize by ‖T‖². The maximum absolute head-sum error versus the lag-one derivative was 2.0×10⁻⁵ per window. All run-level lag derivatives matched central differences within 4.8×10⁻⁵.

**Intervention.** Number blocks and heads from 1. Rank signed lag-one contributions on discovery, then fix (1,3), (2,5), (2,6). For each candidate triple, replace the selected newest-query head outputs by their own current value projections (self-only attention). Keep all other routes open. Recompute the prediction and previous-frame response. The aggregate head arrays use index 0 for intact, followed by [triples()](ablate.py) in enumeration order. The 90 groups overlap; their rank is descriptive, not a p-value.

**Small rule.** For each x,z compute d(t) = Δt K ∂x⟨φ(t)⟩y / Δy in cells. Shift the latest field in y by d, or a lag-weighted sum of d, via a periodic Fourier phase; keep the real Nyquist component. The eight weights are the discovery mean lag derivatives, newest first. “Unit” variants divide by the sum of the included coefficients. No external fit. This tests one term only, not the full drift or a kinetic closure.

**JSON.** `discovery.models.*.measurements` stores [region, field, (gain, cosine)] means plus interior electron-density run pairs. Shift and linearity arrays instead give RMS error ratios. `trace` contains signed lag/head projections. `check.rule` and `followup.by_run` give fluctuation MSE, not the nine-field E1 score. `parity` gives full-grid scores and ratios of mean per-run fluctuation RMS. See [summarize.py](summarize.py) for ordering and pairing checks.
