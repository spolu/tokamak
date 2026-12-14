# MAST follow-ups · reproduction notes

[Original hypotheses and decisions](../../NEXT_EXPERIMENTS.md) · [Frozen follow-up plan](../../configs/followup.yaml) · [Replay recipe](../../configs/h100.yaml) · [Event rules](../../configs/pulses.yaml)

All comparisons are exploratory on the temporal **validation** partition. The first 100 validation shots select epochs; the other 1,257 supply report scores. No official test arrays. Private inputs, shot-level scores, checkpoints, recovered baseline frames and predictions stay under the ignored `artifacts/runs/` tree.

## Research report

The [report](../../report/mast-forecasting.pdf) opens with a four-page overview of the dataset, spatial reach, [ten-frame forecasts](../m/M-1-final-results.md), [heating inputs](../next/06-actuator-information.md) and [C2/D2 plan](../../M_EXPERIMENTS.md). The [architecture guide](../../report/architectures.tex) on pages 5–6 covers every trained model family and the active C2/D2 variants. Compile the [source](../../report/mast-forecasting.tex) with `tectonic report/mast-forecasting.tex` from the repository root. The [measurement schematic](../../report/mast-measurements.png) and both figure PDFs are included; no private data are needed to build the report.

To regenerate the two quantitative figures, run `uv run --locked python scripts/paper_figures.py` with the archived 01 scores, 02 native maps and Wide24 reconstructions, sustained windows and 06 actuator fits. Figure 3 shows mean changes, not mean peaks. At each frame we take the median across measured channels in the reference band, subtract the shot's six-frame baseline, then average the 72 shots and five matched seeds. The script checks the per-seed peak errors against the published 06 scores. Use `--supplement` for the [earlier report's](https://github.com/spolu/tokamak/blob/2b10eef/report/mast-forecasting.pdf) three detailed plots.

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
- [03 · Past-only forecasting](03-past-only.md) compares ten matched seeds: [scores and paired intervals](03-scores.json) · [curves](03-curves.json). The [input audit](03-actuators.json) records the release metadata and masks. The name `command_only` means **strictly before the cut**, not access to a future schedule. Two interventions change withheld values and missingness. Prediction checks supplement full feature checks. They do not prove availability on a live machine.
- [01 · Matched capacity](01-capacity.md): [profiles and contrasts](01-scores.json) · [curves](01-curves.json) · [width-512 gate](01-capacity-gate.json). All 20 width-91 fits retrieved; no width-512 training.
- [02 · Heating response](02-heating.md): [six-model maps](02-response.png) · [radial scan](02-bands.png) · [intervals and detection counts](02-bands.json). The first radial pass reconstructs histories and compares the 1.15 m band with the frozen event scorer. The second pass adds the controls.
- [04 · Conservative closures](04-conservative-closures.md) separates the [physical data gate](04-readiness.json) from [manufactured law recovery](04-manufactured.json). The MAST closure fit stops at the data gate.
- [05 · Energy reconstruction](../next/05-energy-balance.md) tests that gate on a separate training-only sample. The audit reports the supported inventory, branch discrepancy and missing inputs. [Audit](../next/05-energy.json) · [Independent Zarr verification](../next/05-verification.json).

## Paid H100 work

The follow-up allocation was authorized separately from the completed campaign. Keep that ledger intact. Each follow-up stage retains a 12 h runner guard and 2 h/fit guard; add the stage ledgers for follow-up runner time, not the cloud bill. No limit changes within a stage. Stage A fits the 91-wide ordinary and dilated controls. The past-only stage retrains Local, FNO12 and Wide24. Each uses ten matched seeds, identical update order per seed/epoch and the same early stopping rule, **not** necessarily equal realized epoch counts. Run one job per GPU.

`scripts/scw_followup.py launch` is specific to the authorized persistent node and **starts billable compute**. It reuses the original environment and a read-only-by-convention link to the audited arrays, with separate working directory, systemd unit and output paths. Redirect its stdout/stderr to `artifacts/runs/followup/monitor.log`. After the fresh `lease.json` appears, independently run `scripts/scw_followup.py guard` against that lease. Keep the controller host online. The controller mirrors completed fits, checks digests and releases the node including the temporary IP. The guard checks lease identity before any fallback stop. Verify with `python3 scripts/scw_h100.py status`.

### Two-host execution

The run started on one H100. After four matched Stage A rounds, a second H100 took the 30 past-only fits. The primary kept training the remaining Stage A controls. No architecture, seed, data or stopping rule changed.

- `python3 scripts/scw_peer.py launch` **starts billable compute** on a separately provisioned peer with its own server, disk, host alias and lease. It verifies the new host key against the provider fingerprint, installs the locked environment and transfers only the audited train, validation and event inputs. Both hosts must produce the same campaign fingerprint. Keep the peer log at `artifacts/runs/followup/peer/monitor.log`; the peer watchdog starts automatically. Check with `python3 scripts/scw_peer.py status`.
- Once both fingerprints exist, `python3 scripts/relay_peer.py` relays only verified complete past-only fits via the controller. A staging directory, checksums and atomic rename keep incomplete results out of the primary runner's resume path. A boundary guard stops the original service if Stage A finishes before handoff. On success the primary rechecks hashes and skips training every imported fit. The peer ledger transfers intact before the primary's replay of the admission checks. **Do not add the two copies of the past-stage ledger**; the final primary copy includes the peer's time. Count distinct model–seed pairs, not lines across the two logs.
- The peer ran `probe_capacity.py` after past-only training. [The width-512 probe](01-capacity-gate.json) exceeded the per-fit cap for both stencils. No Stage B fits ran. Stage B is conditional: profile full-batch width-512 stencils with five warmup and 100 measured synchronized updates, validation, peak allocation and checkpoint I/O. Discard probe weights. No automatic fit admission. Peer results and accounting: `peer/campaign/probe{,-budget}.json`. On **single-host** runs only, the separate `--gate` launch and guard after primary shutdown substitute for this probe. Never run both.

## After each matched stage

```sh
# After all 20 controls have copied and verified:
uv run --locked python scripts/followup_scores.py A
uv run --locked python scripts/radial_response.py stencil91 dilated91
uv run --locked python scripts/response_report.py --with-controls
# After all 30 past-only fits have copied and verified:
uv run --locked python scripts/followup_scores.py past --peer  # omit --peer for a single-host run
```

The scorer rejects incomplete stages, mismatched data/software, incorrect seed/protocol, changed checkpoint or prediction bytes, and rescore disagreements. It checks fitted past-only predictions under perturbation. For each contrast, it averages errors within shots across seeds, then bootstraps paired shots 10,000 times. Four-arm contrasts are (past Fourier − past Local) − (replay Fourier − replay Local) on the same shots. The timing cohort requires detections by truth and every included model and seed; fewer than ten joint arrivals means no timing estimate. Original profile scores use stored CUDA predictions. The separate 72-window sustained profile scores use CPU checkpoint inference. No response maps use future masks as inputs.

The public summaries contain model-level results, learning curves and aggregates only. The private `01-per-shot.json` and `03-per-shot.json` retain the seed-specific profile scores. The raw event alignment, response arrays and native aggregate grid are under `artifacts/runs/followup/`.

Data: UKAEA FAIR-MAST / TokaMark v1, Rousseau et al., arXiv:2602.10132, benchmark revision `807b6be7733d3a1653bfb76a3b592f7c8372ab15`.
