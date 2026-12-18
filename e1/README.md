# E1 · Axial-T

[Experiment plan](../results/E1/PLAN.md) · [Protocol](../PROTOCOL.md#e1--first-forecast-with-axial-t) · [Private export layout](../results/E0/exports.md)

Run from this directory. The Python 3.12 environment, lock and tests are independent of E0.

```sh
cd e1
uv sync --locked
uv run --locked ruff check forecast tests
uv run --locked ruff format --check forecast tests
uv run --locked pytest -q
```

## Verified inputs

Supply an authorized local export cache under `.private/inputs/v1/{train,validation}/<id>/`. The loader checks the root split digest and accepts only `pilot`, `train32` or `validation`. Each run requires a schema-1 `_verified.json` and the five files in `forecast.exports.INPUTS`. The independent pilot comparison also needs `reference.npz`; the model never reads that file.

For optional object staging use `uv sync --locked --group storage`. An authorized caller supplies a GET-only function bound to the private Paris export bucket. It takes the key and an optional `IfMatch` and returns a boto3-compatible response. No bucket name or credentials belong in the repository.

```python
from pathlib import Path
from forecast.exports import cohort, stage

for case in cohort("pilot"):
    stage(get, Path(".private/inputs"), case, reference=True)
```

The marker fixes paths, sizes, ETags and SHA-256 values. Matching files are reusable after interruption; a conflict fails closed. Keep the staging directory private and trusted. Do not mount a writable shared cache or give GPU nodes account credentials.

## Reproduce the offline checks

```sh
uv run --locked python -m forecast.pilot .private/inputs
uv run --locked python -m forecast.smoke .private/inputs
```

The first command recomputes scales, persistence and fluctuation diagnostics from the arrays before comparing all 72 pilot run/field losses with the independent reference sums. The second runs one full-resolution CPU forward/backward pass on a real eight-frame history. It makes no optimizer update. Neither is validation.

## Interfaces

- `data.load(root, case)` checks the two clocks, revisions, field labels, geometry and controls. It packs one float32 state per frame. `origins` returns positions of the last history frame, not the target.
- `stats.fit(runs, panel)` requires the entire ordered training panel. `Windows.sample` draws a run uniformly, then an eligible origin in it. Refit on train32 before validation; pilot normalization is disposable.
- `AxialT(history, geometry, controls)` expects standardized tensors with shapes `[B,8,9,X,Y,Z]`, `[B,11,X,Y,Z]` and `[B,3]`. Its output is the standardized next state, not an increment. `rollout_loss` backpropagates through all predictions; `recompute=True` trades compute for memory.
- `metrics.evaluate` resets history at every eligible origin. A prediction callback receives a batch of histories plus **one** run's unbatched static conditioning. It never receives future frames. Report the ratio of aggregate scores, not an average of ratios.
- `training.save` writes immutable private checkpoints. Use unique paths, pin each returned digest externally, and supply the identical model, transforms, code revision and complete schedule settings to `resume`. Exact reproducibility is tested on CPU; GPU kernel determinism needs its own check.

Use the data only under the [source terms](../results/E0/README.md). Arrays, private receipts, weights and run-level statistics are not included.
