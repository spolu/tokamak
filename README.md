# tokop — MAST profile forecasting

**[Forecasting plasma profiles in MAST (PDF)](report/mast-forecasting.pdf)** · [LaTeX source](report/mast-forecasting.tex) · [Experiment tracker](NEXT_EXPERIMENTS.md) · [C2/D2 plan](M_EXPERIMENTS.md)

The first four pages explain what MAST measures, how much spatial context helps and how recorded beam power changes the heating forecast. The [architecture guide (pp. 5–6)](report/mast-forecasting.pdf#page=5) gives layers, parameter counts and prediction methods for the pilot controls, full-data operators, A–D and all twelve C2/D2 variants. [Guide source](report/architectures.tex).

TokaMark v1, task 3-1, temporal split. Forecast ten pairs of 120-channel electron temperature and density profiles at 5 ms intervals. [CPU results](results.md) · [design](Tokamak%20transport%20neural%20operator%20design.md) · [command log](artifacts/commands.md).

## Motivation

Do Fourier and attention operators forecast MAST profiles better than local stencils? **Better forecasts alone don’t prove nonlocal heat transport.** Global models can fill gaps in sparse measurements. Even local diffusion is simple in Fourier space: short wavelengths decay fastest.

The physics question: **at fixed local conditions and gradients, does radial heat flux depend on the plasma farther away?** Turbulence spreading or cascades of instabilities could couple distant regions.

A test: predict when a temperature rise reaches a distant radius after short, intense versus long, weak heating pulses. Match initial profiles and injected energy, account for where heat is deposited, then compare against calibrated local transport models.

## C2/D2 · Paired physics experiments

[Training resumed](artifacts/m/CD2-resume-timing.md) on four H100s: six cumulative stages, two spatial mixers and three matched seeds. The [frozen protocol](artifacts/m/CD2-protocol.md) keeps every window, including direct fallback when magnetic geometry or units do not support conservative updates. [Scaling results](artifacts/m/CD2-scale-results.md): error fell 0.56% for C and 1.05% for D vs matched M-1 seeds. C2.0 led by 0.39%. [Earlier magnetic prediction](artifacts/m/CD2-geometry-results.md) reversed the ranking: D2.2 led by 0.37%, but both models reconstructed fewer closed boundaries. [Sharing information along predicted surfaces](artifacts/m/CD2-flux-results.md) improved closure but reduced forecast error on only one seed per family.

[The thermodynamic decoder](artifacts/m/CD2-thermo-results.md) raised C’s error by 8.68% and D’s by 7.29% vs the preceding stage. Both worsened on all three seeds. [Adding conservative shells](artifacts/m/CD2-shells-results.md) did not recover that loss. D2.2 remains best in this screen (0.41003).

## M-1 · Ten-frame past-only forecasts

[Final report](artifacts/m/M-1-final-results.md) · [Results and reproduction](artifacts/m/README.md) · [Design](M_EXPERIMENTS.md). Across five matched seeds, GRU + Fourier had the lowest mean profile NRMSE (0.41176). Spatial attention won three seeds against Fourier with temporal attention fixed, but lost on mean error. Neither met the four-win rule. All 20 fits verified; four H100s released. No official test evaluation.

## Original training and validation on one H100

[Follow-up reports and reproduction](artifacts/followup/README.md) · [Past-only forecasts](artifacts/followup/03-past-only.md) · [Energy audit](artifacts/next/05-energy-balance.md)

[Matched-capacity controls](artifacts/followup/01-capacity.md) · [Radial heating maps](artifacts/followup/02-heating.md) · [Actuator information](artifacts/next/06-actuator-information.md)

[H100 runbook and pulse counts](H100.md) · [Frozen campaign](configs/h100.yaml) · [Full data audit](artifacts/full/audit.json). Prepare locally with `uv run --locked python -m tokop.cli prepare`, validate with `uv run --locked python -m tokop.cli campaign --check`, then build the private archive with `uv run --locked python scripts/bundle.py`. On the GPU host, extract it and run `bash scripts/h100.sh`. The runner profiles six models up to 25.44M parameters and checks time caps before starting the sweep. Eight matched seeds plus extra complete rounds if needed target six hours of training within a 12-hour budget. The first 100 validation shots select epochs; only the rest enter the new comparison. The official test split stays sealed.

## Run locally

From the repository root, with [uv](https://docs.astral.sh/uv/) and Git:

```sh
uv sync --locked
source .venv/bin/activate
python -m tokop.cli smoke --fixture manufactured --device cpu
pytest -q
```

After installation, smoke needs neither network nor benchmark checkout. It writes an analytic diffusion fit, pulse plot, learned checkpoint, predictions and scores under `artifacts/manufactured/`. These are **not MAST results**. The real-data integration test skips until audit completes.

### First real run

```sh
python -m tokop.cli audit --task 3-1 --split temporal --cache-limit-gb 50 --train-shots 100 --val-shots 16
python -m tokop.cli baseline --model persistence --split val
python -m tokop.cli baseline --model mean --split val
python -m tokop.cli --threads 6 train --config configs/cpu.yaml --model attention --train-shots 100 --seed 17
ckpt=artifacts/runs/attention-100-17-benchmark_replay/best.pt
python -m tokop.cli --threads 6 evaluate --checkpoint "$ckpt" --split val
python -m tokop.cli --threads 6 predict --checkpoint "$ckpt" --inputs artifacts/mast/val.npz --output artifacts/mast/forecast.npz
python -m tokop.cli report --runs artifacts/runs
```

Other models: `local`, `fno`, `cnn_lstm`. Add `--zero-actuators` at training to remove all four control streams and their masks. Change `protocol` in YAML to `command_only` to mask all actuator samples at or after the upstream cut: no future schedule version has been verified as available in advance. The default `benchmark_replay` includes realized future traces. Never compare the protocols as if they were the same task.

- `audit` checks the pinned archive inventory, clones the pinned benchmark under `.cache/`, and mirrors only selected arrays from the benchmark's public v1 S3 endpoint. It never needs a full tarball. It verifies sizes, means and missing counts against the pinned per-shot stats, plus store hashes for this pilot. A checksum or persistence mismatch stops the comparison.
- Pilot membership: both target signals present in the upstream shot statistics, neither excluded by the temporal outlier file. Filter first, then shuffle sorted IDs separately in each split (seed 17). Select a prefix, up to 10 evenly spaced eligible upstream windows per shot including endpoints. Keep sparse observations. No test shot arrays downloaded. The CLI intentionally exposes validation only.
- `artifacts/mast/` holds the active train and validation NPZ files and provenance. `artifacts/runs/<run>/` holds model weights, curves, metrics, example plots and per-shot predictions. Audit replaces the active cohort; retraining the same run name replaces its outputs. Move prior runs aside before changing validation cohorts. Raw data and checkpoints stay local.
- `configs/cpu.yaml`: 10 epochs. `configs/pilot.yaml`: up to 50, patience 8. Both use batch 64, AdamW at 0.001, gradient norm cap 1, equal per-signal masked MSE and minimum upstream validation NRMSE. For a larger pilot, repeat audit and train with `--train-shots 1000`. The pilot also supports `--device cuda`; only CPU execution verified locally. Reassess timing and the design's GPU budget before scaling.

### Expanded validation and CPU sweep

Keep the original 100/16 audit active. Reproduce the five pilot fits using the [command log](artifacts/commands.md), then:

```sh
python -m tokop.cli --threads 6 rescore --val-shots 100
python -m tokop.metrics.slices
python -m tokop.cli --threads 4 scale --jobs 4
```

- `rescore` freezes seed 17 checkpoints, rechecks all original windows and their shot scores, and scores the nested validation prefix separately under `artifacts/rescore-100/`. The `added` comparison excludes all 16 shots used for checkpoint selection; `observed_added` also excludes windows with no observed input profile.
- `scale` runs four models × seeds 17/18/19 on CPU. `--jobs` sets concurrent fits (1–5, default 1), `--threads` controls PyTorch threads per fit. Start with four workers × four threads on a 16-core host. Each worker loads its own data and needs several GB of RAM. Compare total throughput, not individual epoch speed. The coordinator alone scores each completed seed and updates the summary.
- The sweep audits 1,000 train / 100 validation shots separately, checks nesting, selects epochs on the original 16, then scores the 100 and the added 84. Each seed writes predictions and paired differences under `artifacts/runs/scale1000/seed-<seed>/`. The top-level `summary.json` updates after each seed. It averages scores within shot across completed seeds **before** the paired bootstrap. Rerunning skips completed fits and restarts an interrupted fit. A lock prevents duplicate sweeps.
- `python -m tokop.metrics.slices --runs artifacts/runs/scale1000/seed-17 --data artifacts/runs/scale1000/data` repeats the exploratory diagnostics after that seed finishes.

### Mixer controls and diagnostics

Start from the completed three-seed sweep. Keep its fits and the original audit in place.

```sh
python -m tokop.metrics.study
python -m tokop.metrics.error_maps
python -m tokop.metrics.sensitivity
python -m tokop.metrics.pulses
python -m tokop.cli --threads 4 scale --jobs 5 --ablations
python -m tokop.metrics.study --ablations
python -m tokop.metrics.error_maps --ablations
python -m tokop.metrics.sensitivity --ablations
```

- `study` checks cohort IDs, score parity, budgets, checkpoint hashes and seed aggregation. It writes scores, training curves and fit details to `artifacts/scale1000/` or its `ablations/` subdirectory. Raw predictions stay under `artifacts/runs/scale1000/`.
- `error_maps` pools valid errors **within each shot**, averages seed RMSEs, then weights shots equally. The fixed-support check requires the same channel at the origin and all ten targets. These exploratory slices differ from official NRMSE.
- `sensitivity` differentiates ten replay forecasts with respect to 12 input temperature probes, checks ±1 eV perturbations and plots absolute derivatives. `pulses` scans full cached NBI traces for just the 84 added validation shots using [fixed rules](configs/pulses.yaml). Neither measures physical transport.
- `--ablations` reuses the 12-mode and local checkpoints. It trains six controls × three seeds under the same 10-epoch budget. `dilated` uses stencil dilations 1, 2, 4 and 8. `smooth` low-passes the initial input (including the residual skip) once, using a fixed 12-mode Fejér filter on an even extension. It divides by filtered observation mass and restores the original mask. Both match local's parameter count. `pointwise`, `fno1`, `fno4`, `fno24` change the learned spectral branch to 0, 1, 4 or 24 modes at fixed width, **not** fixed parameter count. The one-mode case retains DC only.

### Input contract

`predict` needs only a checkpoint and an NPZ with these arrays (N windows). Extra fields, including labels, are not loaded. Use NaN for missing observations, seconds for all timestamps.

| Key | Shape | Meaning |
| --- | --- | --- |
| `t0` | N | upstream window cut |
| `profile_t`, `profile_x` | N × 2, N × 120 × 2 | observation times, [Tₑ, nₑ] in release units |
| `actuator_t`, `actuator_x` | N × 220 × 4 | 20 past + 200 replay samples, spacing 0.25 ms |
| `channel_coords` | N × 120 | increasing Thomson major radius in m |

Actuator order: plasma-current setpoint (A), line-density setpoint (m⁻²), recorded NBI power (W), integrated total gas (count, not a rate). Output `prediction` is N × 10 × 120 × 2, in native order and units. Leads are relative to the profile timestamp, not necessarily the cut. Density units are inconsistent in the source; see [audit notes](results.md).

### Models and scoring

- Track A: one shared step repeated ten times without teacher forcing. Encode the 20-sample history and each 20-sample step plus validity masks. Lift state, initial masks, position and controls to width 32. Four mixer blocks, linear change head. All operators share a uniform latent grid; linearly interpolate inputs and predicted changes only. The audited radius grid is already uniform. No interpolation of labels.
- Local: three-point replicated-edge stencils, radius 4 per step, 40 over ten steps on the latent grid. Fourier: 8 reflected cells on either side, radial rFFT, 12 complex modes (98,304 real spectral parameters), inverse and crop. Attention: single head with learned relative-position bias. Direct control: CNN encoder and actuator-driven LSTM decoder, matched pilot parameters and update budget, **not** the published checkpoint.
- Track B: manufactured 64-cell volumes and specified per-cell sources and outer losses only. `physics/balance.py` updates cell inventories with signed total face rates, shared donor limiting and zero axis flow. `models/shell.py` supplies learned face rates. No measured shell geometry, deposition or transport claim.
- Training and persistence fallback use temporal train moments. The pinned upstream evaluator uses default **random-split standard deviations** inside `aggregate_windows_metrics`, even for temporal membership. We preserve that behavior for parity and report `temporal_scale_nrmse` separately. No random-split shots are substituted. The upstream mean branch reads an uninitialized local; we apply its temporal-mean formula and use its unmodified scorer. The persistence check calls the upstream evaluation loop on the **same task windows**, not the standalone script's different input selection.
- Window MSE ignores missing labels; take the square root of mean window MSE per signal and shot, divide by the signal scale, average signals then shots. Report pairs identical validation shots and resamples whole-shot differences 10,000 times. Per-channel, lead and change RMSE pool valid observations, not shot averages. Change requires a valid initial and target reading at that channel.

### Provenance

Rousseau et al., [TokaMark](https://arxiv.org/abs/2602.10132v3), based on FAIR-MAST (UKAEA). [Data card](https://huggingface.co/datasets/UKAEA-IBM-STFC/tokamark-v1) · [benchmark](https://github.com/UKAEA-IBM-STFC-Fusion-FMs/tokamark) · [reference models](https://github.com/UKAEA-IBM-STFC-Fusion-FMs/tokamark_baseline) · [versions, hashes, licenses](artifacts/pilot/manifest.json). The archive card lists CC BY 4.0; some MAST metadata lists CC BY-SA 4.0. No upstream data, code or weights are redistributed here.
