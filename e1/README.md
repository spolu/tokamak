# E1 · Axial-T

[Experiment plan](../results/E1/PLAN.md) · [Protocol](../PROTOCOL.md#e1--first-forecast-with-axial-t) · [Private export layout](../results/E0/exports.md)

Run from this directory. E1 has its own Python 3.12 environment and lock. E3 imports the repository's E0 reference diagnostics read-only.

```sh
cd e1
uv sync --locked
uv run --locked ruff check forecast freerun nullstart tests
uv run --locked ruff format --check forecast freerun nullstart tests
uv run --locked pytest -q
```

## New forecast fits · train from frame 1

**[Scale-up default: per-field relative L2](../results/E5/norms/decision.md).** `startup.prepare` and `StartupTraining` default to `objective="relative"`. The capacity check and optimizer use [fit C’s loss](forecast/relative.py): FP32 spatial `‖prediction − target‖₂ / (‖target‖₂ + 1e−6)` per standardized example and field, then a mean over all 36 ratios. The update logs report this objective as `batch_train_loss` in `forecast.fit` or `loss` in `forecast.e5_run`. Monitors, full scores, early stopping and checkpoint selection still use standardized MSE.

Use the [shared dataset preparation](forecast/startup.py) for new four-frame, one-step fits. [Protocol](../PROTOCOL.md#dataset-preparation-for-new-fits) · [E4b evidence](../results/E4b/README.md). The launchers below reproduce historical experiments, **not** the default training support.

```python
from forecast import startup

training, validation, baselines = startup.prepare(root, device, guard)
```

Pass these panels unchanged to `forecast.fit.train` and the training panel to the capacity check. Use physical batch four. The existing loader admits train32 and validation16 here; this does not unlock larger cohorts or test cases. For later cohorts, wrap the approved standardized training panel in `startup.StartupTraining` and keep validation unwrapped. Fit each set of scales on its own training frames only, never on padding.

- Preserve contiguous IDs from zero. Sample a run uniformly, then one target uniformly from frame 1 through its final frame. Fill only missing pre-zero **standardized dynamic inputs** with zeros. Keep real geometry and controls. The first three targets use padding; frames 4–31 are ordinary four-observation examples. No oversampling.
- The optimizer has 27,094 distinct train32 targets. The existing 32-frame eligibility rule still governs scores, persistence, monitors and selection: 26,102 / 12,144 train / validation resets and 26,006 / 12,096 four-step origins. Do not change `data.HISTORY`, `origins`, the raw exports or the frozen E3 contracts.
- New relative L2 fits record `settings.objective = "relative"` alongside `settings.startup` in `identity.json` and checkpoints; `baseline.json` records the planned sampler census and ordered draw digest for that schedule and sampler seed. Check the saved RNG state at actual checkpoints; an early stop does not consume the full plan.
- For a cold rollout use [initial](nullstart/replay.py) on the standardized initial state once and feed back predictions. Report separately from four-observation warm continuations. Repeated frame zero is an E3B control only.

## E5 · Train220 production

For the [XXL pair](xxl_norms.py), `xxl_norms.bind_pair()` defaults to `"relative"` and binds the same loss for the parity probe, throughput checks and distributed updates. The checkpoint identifies this fit by `settings.run = "relative"`. Binding configures one process; it does not launch a job. The original E5 configurations, short XXL and E4b launchers still reproduce MSE training.

[Three-fit protocol and GPU estimates](../results/E5/PLAN.md) · [Ion-temperature dip](../results/E3/hole/ion-temperature-hole.pdf). `forecast.e5` specifies both XL schedules, the 95,958,088-parameter XXL and the [2 + 2 + 4 GPU split](../results/E5/PLAN.md#one-eight-gpu-node). Every rank makes the same ordered global draw via `startup.draw`, then slices IDs and targets with `e5.rank_slice(run, rank)` before calling `StartupTraining.batch`. Do not call `sample` independently with a smaller local batch. `freerun.hole` scores the fixed three-cell ion-temperature test on aligned, unstandardized moment9 windows and reports panel errors against input repetition and Gkeyll variability. Run it separately on warm, common-age cold and final cold windows.

```sh
PYTHONPATH=.. uv run --locked python -B -m results.E5.estimate
uv run --locked pytest -q tests/test_e5*.py
```

[`forecast.e5_panel.training()`](forecast/e5_panel.py) derives train220 by excluding only `00054`, `00111`, `00179` and `00241` from the frozen fit rows. Use `inspect` with each E0 marker, its independently pinned digest and both index files. Pass the ordered train and validation receipts to `lengths` before sampling. This checks metadata, not payloads. Require a separate checksum pass on the actual inputs. The historical train32 gates stay closed to the new runs.

These offline commands read the [completed benchmark](../results/E5/README.md) and test the projection. Add `--prior` to the calculator to apply the pre-probe assumptions to train220. [`forecast.e5_inputs`](forecast/e5_inputs.py) calibrates only on the verified training roster, replays the global sampler and packs authenticated runs. [`forecast.e5_probe`](forecast/e5_probe.py) checks initial histories, parity, throughput and same-layout recovery. After the [preflight gates](../results/E5/PLAN.md#benchmark-and-gono-go), [`forecast.e5_run`](forecast/e5_run.py) trains one independent DDP group and [`freerun.e5_replay`](freerun/e5_replay.py) evaluates its actual endpoint. Only an authorized, guarded controller may launch jobs.

## Frozen reference · C=4, B=4, H=1

[Closeout and E2 handoff](../results/E1/closeout.md) · [Checkpoint, schedule and metrics](../results/E1/reference.json). Reuse the selected run; no new fit is needed. The reference is `forecast.scan.Setting("context", 4)`, **not** the eight-frame default of the older E0 checks, pilot and direct fits. Do not change `data.HISTORY` to reproduce it.

Use `AxialT(history=4)` and `panels.prepare(root, device, history=4, support_history=32, sample_group=4)`. Reset validation uses 12,144 eligible origins; four-step validation uses 12,096. Compare against persistence recomputed with `score_run(..., history=32)` on the same runs, not the native eight-frame baseline returned by `prepare`. The fitted model receives only four frames. See [the launch path](forecast/scan.py) for the exact transformation and schedule.

## Scale and E2 comparisons

[Plan and exact variants](../results/E2/PLAN.md). Build a fresh model via `forecast.comparison.build(name)`. For authorized training, call `forecast.comparison.launch(root, dest, revision, publish, guard, name=name)` on a single isolated H100 with the same cache and storage contract as the context scan. `forecast.comparison.JOBS` excludes the already-fitted baseline. The capacity probe uses the requested model, not the reference.

### E2d big run

[FAFT zero-shift M/L/XL schedule](../results/E2d/big/PLAN.md). `forecast.big.launch(root, dest, revision, publish, guard, size="m")` (or `size="l"`, `size="xl"`) runs one scratch fit per isolated H100. The default 5× run uses one million targets (250k updates). For a [2× run](../results/E2d/double/PLAN.md), pass `targets=400_000` to both `forecast.big.schedule` and `forecast.big.launch` (100k updates). Use a new destination and initialize from scratch. Use `forecast.fit.artifacts(plan, through=result["updates"])` to verify the actual output set after early stopping, not the maximum schedule.

## E3 · Free Run

[E3 closeout](../results/E3/README.md) · [Reproduce the full screen](../results/E3/fidelity/README.md) · [Setup](../results/E3/setup.md) · [Plan](../results/E3/PLAN.md) · [Frozen calibration](../results/E3/setup.json) · [Free runs](../results/E3/free-runs.md)

`freerun.free_runs.launch` checks the frozen inputs, reconstructs the Gkeyll baseline, generates one record per checkpoint and run, and verifies each before publication. `freerun.fidelity` reads those verified private outputs for E3-3; do not call the launcher again. The frozen E3-4 screen found no eligible finalists.

Run `PYTHONPATH=.. uv run --locked python -m freerun.setup RECEIPTS WEIGHTS PILOT` for the offline audit. It loads the selected checkpoints on CPU but makes no predictions. Use `freerun.setup.frozen()` before replay or scoring; it checks source, manifest and calibration hashes. The runner consumes four frames, never the independent midplane references.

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

## Dedicated GPU probe (separate approval required)

On a dedicated, time-limited worker with the verified pilot cache and exactly one visible GPU, specify the authorized device explicitly. Use `--device rtx4500b` or `--device rtx6000b` for the corresponding RTX PRO Blackwell, or `--device h100` for an H100. Timing results are specific to the measured device.

```sh
uv sync --locked --no-dev
uv run --locked --no-dev python -u -m forecast.probe .private/inputs --device rtx4500b
```

This command **does perform disposable optimizer updates**. It never uses validation and does not retain a checkpoint. Do not start a GPU just to run the unit tests. The probe checks for `HOLD` under the input root and a 20-minute deadline between updates. Use a separate job timeout, guest shutdown and external lease guard; the Python timeout cannot stop a blocked driver.

- Compare FP32 with BF16 autocast on the same initial weights and one training window. Stop for inspection if relative loss change exceeds 2% or gradient cosine falls below 0.98. These are engineering checks, not scientific thresholds.
- Repeat that batch for 32 AdamW updates (seed 17, LR 0.0003). Require loss reduction; time a local save and a verified restore after perturbing a parameter. Discard these weights.
- Reset the model and sampler for each timing configuration. H=1: B=1/4/8/16. H=4: B=1/4. H=16: B=1/2. H=64: B=1. Use activation recomputation for H>1. At most 87 warmup and timed updates combined. Record OOM explicitly and skip larger batches at that horizon.
- JSON lines report data load, scale fitting, checkpoint I/O, synchronized update time including sampling and host-to-device copies, origins/s, predicted frames/s and peak allocated/reserved GPU bytes. Provisioning, staging and teardown are separate. Do not extrapolate training cost from CPU checks.

## Full H=1 fit

See [the frozen schedule and output schema](../results/E1/h1.md). On a separately authorized worker, `forecast.fit.launch(root, dest, revision, publish, guard, gpu="rtx4500b")` runs the full experiment. Use the complete train32 and validation exports including `reference.npz` plus the pinned training scale file in the repository. Supply a new destination, exact source revision, a `publish(path)` callback that verifies private object readback before returning, and a `guard()` that raises on a hold or deadline. Neither callback provisions resources. Keep independent shutdown and cleanup guards.

Plot `curves.csv` against `step` or `elapsed_s`. Compare `train_loss` and `valid_loss` **within** each scope: `monitor` uses fixed windows, `full` scores the entire panel. Only `full` checkpoints participate in selection. The `batch_train_loss` column in `updates.csv` measures the sampled batch before each update and is not directly paired with validation.

## Historical matched 200k fits · not the active schedule

E1 retired direct H>1 and curriculum training. New models optimize H=1 only; free rollouts are evaluation-only.

[Direct H=4 and H=8](../results/E1/direct200.md) · [Direct H=1](../results/E1/h1-200k.md). Use one independent process per model with exactly one visible H100, a **read-only** input cache and distinct empty output paths. Call `forecast.matched.launch(root, dest, revision, publish, guard, horizon=4)` or `horizon=8` with the same verification and lease requirements as H=1. Each process checks two disposable updates before initializing a fresh seed-17 model. Run neither against the sealed test panel.

For the H=1-only control pass `horizon=1` to the same entry point. This uses the original batch of four and scores four-step rollouts without optimizing them. H=1 has no eight-step evaluation. All controls use 50 recovery intervals of 4,000 predicted frames each.

- `frames = examples * horizon` equals `4 * step` for direct H=1 or `32 * step` for direct H=4 and H=8. `training_s` excludes evaluations, checkpoint transfers and setup.
- `valid_loss` measures +2 µs after a fresh history. Select only on full rows using this column.
- `valid_lead_4` measures +8 µs on histories with four targets. Use it for comparisons across **all** models, not the four-lead average `valid_h4_loss` or `valid_h8_lead_4`.
- `valid_h8_lead_8` measures +16 µs; `valid_h8_loss` averages all eight leads. Both require histories with eight targets. Blank fields mean no measurement, not zero. Training counterparts have the `train_` prefix; four- and eight-step training scores use fixed windows only.
- Each fit emits 359 objects, including 50 checkpoints, 51 fixed-window rows, three full rows and 250 fragments of 200 updates (H=1) or 25 updates (H=4 and H=8) each. Compare the last checkpoint at 200k even if another wins selection.

## Interfaces

- `data.load(root, case)` checks the two clocks, revisions, field labels, geometry and controls. It packs one float32 state per frame. `origins` returns positions of the last history frame, not the target.
- `stats.fit(runs, panel)` requires the entire ordered training panel. `Windows.sample` and unwrapped `Panel.sample` use complete histories for historical controls. Use `startup.prepare` for new forecasts. Pilot normalization is disposable.
- `model(history, geometry, controls)` expects standardized tensors with shapes `[B,C,9,X,Y,Z]` (C=4 for the frozen reference), `[B,11,X,Y,Z]` and `[B,3]`. Its output is the standardized next state, not an increment. `rollout_loss` backpropagates through all predictions; `recompute=True` trades compute for memory.
- `metrics.evaluate` resets history at every eligible origin. A prediction callback receives a batch of histories plus **one** run's unbatched static conditioning. It never receives future frames. Report the ratio of aggregate scores, not an average of ratios.
- `training.save` writes immutable private checkpoints. Use unique paths, pin each returned digest externally, and supply the identical model, transforms, code revision and complete schedule settings to `resume`. Exact reproducibility is tested on CPU; GPU kernel determinism needs its own check.

Use the data only under the [source terms](../results/E0/README.md). Arrays, private receipts, weights and run-level statistics are not included.
