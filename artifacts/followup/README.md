# MAST follow-ups · reproduction notes

[Original hypotheses and decisions](../../NEXT_EXPERIMENTS.md) · [Frozen follow-up plan](../../configs/followup.yaml) · [Replay recipe](../../configs/h100.yaml) · [Event rules](../../configs/pulses.yaml)

All comparisons are exploratory on the temporal **validation** partition. The first 100 validation shots select epochs; the other 1,257 supply report scores. No official test arrays. Private inputs, shot-level scores, checkpoints, recovered baseline frames and predictions stay under the ignored `artifacts/runs/` tree.

## Before the follow-ups

From the repository root, use the existing audited `artifacts/runs/full/data/` and completed `artifacts/runs/full/campaign/`. The latter contains seeds 17–26 for six replay architectures. Do **not** relaunch the original campaign. For the offline checks, the pinned benchmark checkout and 6,998 train/validation task stores must also be present. See [H100 setup](../../H100.md).

```sh
uv run --locked python scripts/check_reference.py
uv run --locked python scripts/actuator_audit.py
uv run --locked python scripts/radial_response.py local fno12 wide24 xl48
uv run --locked python scripts/response_report.py
uv run --locked python scripts/closure_check.py
uv run --locked pytest -q
```

- `reference.json` checks upstream persistence on both partitions, saved checkpoint/prediction digests, per-shot rescores and mean scores for all 60 fits.
- `03-actuators.json` records the release metadata and masks. The name `command_only` means **strictly before the cut**, not access to a future schedule. Two interventions change withheld values and missingness. Prediction checks supplement full feature checks. They do not prove availability on a live machine.
- The first radial pass reconstructs histories and compares the 1.15 m band with the frozen event scorer; the four-model maps are private until the controls finish.
- [04 · Conservative closures](04-conservative-closures.md) separates the [physical data gate](04-readiness.json) from [manufactured law recovery](04-manufactured.json). The MAST closure fit stops at the data gate.

## Paid H100 work

The follow-up allocation was authorized separately from the completed campaign. Keep that ledger intact. Each follow-up stage retains a 12 h runner guard and 2 h/fit guard; add the stage ledgers for follow-up runner time, not the cloud bill. No limit changes within a stage. Stage A fits the 91-wide ordinary and dilated controls. The past-only stage retrains Local, FNO12 and Wide24. Each uses ten matched seeds, identical update order per seed/epoch and the same early stopping rule, **not** necessarily equal realized epoch counts. Use one job at a time.

`scripts/scw_followup.py launch` is specific to the authorized persistent node and **starts billable compute**. It reuses the original environment and a read-only-by-convention link to the audited arrays, with separate working directory, systemd unit and output paths. Redirect its stdout/stderr to `artifacts/runs/followup/monitor.log`. After the fresh `lease.json` appears, independently run `scripts/scw_followup.py guard` against that lease. Keep the controller host online. The controller mirrors completed fits, checks digests and releases the node including the temporary IP. The guard checks lease identity before any fallback stop. Verify with `python3 scripts/scw_h100.py status`.

Stage B is conditional. **Only after the first allocation is released**, the same launch and guard with `--gate` use a separate short profiling lease and logs under `artifacts/runs/followup/gate/`. This runs `probe_capacity.py` only. It tests full-batch width-512 stencils, with five warmup and 100 measured synchronized updates, validation, peak allocation and checkpoint I/O. Probe weights are discarded. Do not mix the probe with training. The gate does not auto-admit new fits.

## After each matched stage

```sh
# After all 20 controls have copied and verified:
uv run --locked python scripts/followup_scores.py A
uv run --locked python scripts/radial_response.py stencil91 dilated91
uv run --locked python scripts/response_report.py --with-controls
# After all 30 past-only fits have copied and verified:
uv run --locked python scripts/followup_scores.py past
```

The scorer rejects incomplete stages, mismatched data/software, incorrect seed/protocol, changed checkpoint or prediction bytes, and rescore disagreements. It checks fitted past-only predictions under perturbation. For each contrast, it averages errors within shots across seeds, then bootstraps paired shots 10,000 times. Four-arm contrasts are (past Fourier − past Local) − (replay Fourier − replay Local) on the same shots. The timing cohort requires detections by truth and every included model and seed; fewer than ten joint arrivals means no timing estimate. Original profile scores use stored CUDA predictions. The separate 72-window sustained profile scores use CPU checkpoint inference. No response maps use future masks as inputs.

The public summaries contain model-level results, learning curves and aggregates only. The private `01-per-shot.json` and `03-per-shot.json` retain the seed-specific profile scores. The raw event alignment, response arrays and native aggregate grid are under `artifacts/runs/followup/`.

Data: UKAEA FAIR-MAST / TokaMark v1, Rousseau et al., arXiv:2602.10132, benchmark revision `807b6be7733d3a1653bfb76a3b592f7c8372ab15`.
