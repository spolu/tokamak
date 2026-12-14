# MAST experiments 05–10

[Live tracker](../../NEXT_EXPERIMENTS.md) · [Research PDF](../../report/mast-forecasting.pdf) · [Previous comparisons](../followup/README.md)

## 05 · Electron inventory

[Report](05-energy-balance.md) · [Audit](05-energy.json) · [Independent Zarr check](05-verification.json). The branch-preserving coordinate feasibility check can proceed. The physical closure fit cannot. See the report for the frozen selection, exclusions, uncertainty and commands.

## 06–07 · Information available at the prediction cut

[06 · Which actuator records help?](06-actuator-information.md) · [Scores and intervals](06-scores.json) · [Curves](06-curves.json). Completed all 45 fits and verified 30 archived endpoints, seeds 17–21. The peer GPU and public IP have been released. No memory screen launched.

[Plan](../../configs/information.yaml) · [Actuator controls](06-inputs.json) · [Profile histories](07-history.json). These are input checks, not fitted results. No official test arrays. Use the existing verified train/validation task cache and the full campaign's prepared data. Do **not** regenerate the reference campaign.

```sh
uv run --locked python -u scripts/history_data.py
uv run --locked python -u scripts/information.py
uv run --locked pytest -q
```

The first command verifies the raw store hashes, extracts each ten-frame history relative to the archived input time, and flips future values and missingness for each window. It checks the newest frame and both six-frame temperature baselines against their archived counterparts. A pre-record slot is missing, never a wraparound index. The earlier frames have no effect on eligibility. A frame counts as observed for a variable if at least one channel is finite. The second command checks every actuator feature column against the corresponding replay or past-only column and tests prediction invariance on 64 selection windows per arm. Neither command starts a paid allocation.

### Scoring

```sh
# Before the actuator screen: confirm the exact 30 endpoint fits (seeds 17–21).
uv run --locked python scripts/screen_scores.py actuator --reference-only
# After the corresponding stage has completed and its files have been retrieved:
uv run --locked python scripts/screen_scores.py actuator
uv run --locked python scripts/screen_scores.py memory
```

The scorer verifies the stage ledger, software and fit hashes, selection epoch, input invariance and saved profile scores. It checks CPU event forecasts against stored GPU peak and arrival errors. As in 03, the 72-shot sustained profile NRMSE uses CPU inference across all arms. The event peak and timing contrasts use GPU outputs. It computes the differences on common supports in the order specified by the plan. A four-name key `a-b-c-d` means (a − b) − (c − d). A positive ten-minus-one frame interaction means a shrinking Fourier advantage when both gaps are negative. The 8,646-window complete-history sensitivity additionally requires both variables somewhere on each of ten input frames; it does not require every channel. Reused endpoint timings are not new stage costs.

## 09 · Magnetic coordinates

[Report](09-flux-coordinates.md) · [Projection checks and exclusions](09-coordinate-checks.json). Run `uv run --locked python scripts/coordinate_audit.py` after 05. The paired resampling checks pass, but the release does not establish that the reconstructed equilibrium was available at the cut. No training admitted.

## 08 · Spatial bases

[Configuration](../../configs/transfer.yaml) · [Initial ranks and parameter counts](08-bases.json). Run `uv run --locked python scripts/basis.py` to check the 40 architecture–seed combinations on manufactured inputs. No MAST targets enter this audit. FNO12 and Local will use the verified 03 past-only fits for seeds 17–21, never their ten-seed summary. Six new configurations require independent profiling.

The original 12 complex modes represent DC and eleven cosine/sine pairs on the 136-point reflected grid. Imaginary DC has zero gradient. Each real direction instead gets one independent 32×32 channel matrix per block. Copy the real DC matrix, then scale the independent non-DC components by √2 to match expected squared Fourier gain. The cosine, scattered-frequency, random and Haar operators share the same initial weights, lift, pointwise path, readout, padding and crop. They do **not** share the Fourier model’s phase coupling. Representing the constant explicitly in all fixed bases avoids penalizing the random control for missing the mean. One random draw per seed is shared across blocks. The orthonormal Haar construction uses an unbalanced tree of 23 contiguous leaves, with the two exterior leaves extended through the pad.

The learned model starts from the first 18 random directions. Each block learns independent, column-normalized analysis and synthesis factors (no orthogonality constraint). Its 101,394 stored parameters include 144 redundant column scales. Local and dilated have 103,058 parameters and replicated edges. Numerical ranks use a relative singular-value cutoff of 10⁻⁶; stable rank is the squared Frobenius norm divided by the squared spectral norm. Both describe the reflected analysis and cropped synthesis maps separately, not the nonlinear predictor. The fixed projections retain all 23 directions. Unit tests reconstruct the complex FFT operator in real coordinates including reflection, phase mixing and crop.

## 10 · Regime generalization

[Split audit](10-splits.json) · [Frozen definitions](https://github.com/spolu/tokamak/blob/a0080f1/NEXT_EXPERIMENTS.md). Run `uv run --locked python scripts/regime_data.py` with the original training archive and pinned shot-statistics table. The script does not use target profiles. It writes shot assignments and fit-only normalization moments privately to `artifacts/runs/next/regimes/split.json`. The public audit includes aggregated covariates, holdout overlap and hashes. The 50 ms current descriptor uses the first 201 samples of each eligible recorded target segment; it is not measured current. Shot-level descriptors can depend on later events and define retrospective subgroups only. Separate comparisons reuse some of the same discharges. No official test arrays or validation shots enter this work.

### Execution contract

- **Paused after `actuator` (13 December 2026).** Do not launch `memory` or any further stage without renewed authorization. The CPU preflight for 08 and 10 (`scripts/transfer_data.py`) finished before the pause; it did not train models.
- Separate GPU stages: `actuator` on the former past-only host, `memory` on the former capacity-control host. Each requires verification of its predecessor, full release of the prior lease, and a distinct guarded launch. No automatic stage chaining. The controller also requires retrieval of the 25M feasibility probe before reusing the past-only host.
- `scripts/scw_screen.py` packages only the pinned code, configurations and aggregate audits. It reuses the verified prepared data and locked environment on the persistent root. Only the memory host needs the five extra private history archives. Both hosts recheck inputs. No raw shot stores, energy arrays, credentials, or reference checkpoints in the deployment.
- `scripts/screen_gpu.py` profiles every arm with five warmups, 100 synchronized updates, validation, initialized optimizer checkpoint write and read, peak memory and an input-invariance check on 256 selection windows. It checks the entire projected comparison against 12 hours per stage and 2 hours per fit before allowing any fit. Timings include setup inside the runner; cloud lease time is separate. Stop on overrun, do not shorten an arm based on its score.
- Private logs: `artifacts/runs/next/{actuator,memory}/{monitor,campaign,guard}.log`. The stage's `campaign/` contains the cumulative ledger, profiles, fingerprints and one directory per arm and seed. The controller retrieves completed fits before releasing the GPU; the watchdog uses the temporary IP identity to scope shutdown. Neither start command belongs in a data-preparation or test script.
- Each fit contains the best and last checkpoints, training curve, scores and one hashed prediction array. The array stacks report, isolated and sustained rows in that order. Use the sizes in `scores.json` → `layout`; do not include event rows in the profile score. Fitted predictions must pass the same missingness interventions. Use `screen_gpu.load_best` with the exact configuration, **not** the replay loader.
- Recheck hashes and scores offline. Within each shot, average seed-specific errors, not predictions. Bootstrap whole shots, require common timing support across all compared arms and seeds, and report detection misses. Exploratory validation only.
