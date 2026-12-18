# E10 · Reproduce the Axial-T pilot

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
