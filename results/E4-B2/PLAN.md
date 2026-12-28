# E4-B2 · Which extra moments help an eight-frame XL forecast?

**Approved design · 28 December 2026. Production gated by preflight.** Start with four new six-block XL fits. Reuse the completed nine-field C8 control. Test electron and ion third moments separately, together, and as training targets without extra inputs. Keep the sparse kinetic comparison separate.

[Original E4-B](../E4/README.md) · [C8 control](../E5/startup/README.md#final-forecasts--32m-targets) · [Cold and warm transport](../E5/startup/c8/README.md) · [Index audit](support.py) · [Arms](../../e1/e4_b2.py)

## Why repeat E4-B differently?

The [train32 comparison](../E4/PLAN.md) added four M3 fields to **inputs, targets and feedback at once**. Reset MSE on the original nine fields rose 20.8%, +8 µs MSE rose 23.6% and warm physical passes fell from 11/16 to 3/16. The deficit already appeared before the first predicted M3 entered the history. Electron M3 was much harder to predict than ion M3. That does not tell us whether either species carries useful information.

## E4-B2 · Full 2 µs cadence

`9` = electron and ion `M0`, `M1`, `M2par`, `M2perp` in [moment9 order](../../PROTOCOL.md#forecast-state--eight-native-moments-and-potential), then `phi`. `E` = `elc_M3par`, `elc_M3perp`; `I` = `ion_M3par`, `ion_M3perp`. These are native velocity moments, **not** radial heat fluxes. Keep E0’s numerical units of 10³⁰ s⁻³.

| Arm | Each of 8 inputs | Predict and supervise | Feed back | Parameters |
|---|---|---|---|---:|
| `xl-c8-base` · existing | 9 | 9 | 9 | 28,049,704 |
| `e4-b2-e` | 9 + E | 9 + E | 9 + E | 28,067,128 |
| `e4-b2-i` | 9 + I | 9 + I | 9 + I | 28,067,128 |
| `e4-b2-ei` | 9 + E + I | 9 + E + I | 9 + E + I | 28,084,552 |
| `e4-b2-aux` | 9 | 9 + E + I | 9 only | 28,067,144 |

**Primary contrast: `ei` vs `aux` on common-nine reset MSE.** Both learn the same 13 targets. Only `ei` sees M3 in the observed history. At reset there is no prediction feedback yet. Compare the same pair on four free steps and autonomous trajectories to see whether any advantage survives predicted M3. Those later differences include both the initial history and subsequent feedback; they do not isolate feedback alone.

- `aux` vs `base`: does learning M3 help the nine fields without requiring any new observation at deployment?
- `e`, `i`, `ei` vs `base`: which extra state, if any, is worth carrying? Compare `ei` vs each species alone. These comparisons change supervision as well as state. Report the per-run interaction `ei − e − i + base`, not an assumption of additive gains.
- `ei` vs `base` repeats the original scientific question under the new recipe. Do not attribute a change from the old train32 result to loss, context or data volume individually.

### Match the existing control

Use [the C8 default schedule](../../e1/xl_start.py), not the startup mixture. It is the protocol’s uniform sampler and the stronger completed C8 short-forecast control. The [startup-weighted fit](../E5/startup/c8/README.md) sustained more cold transport; keep it as context, not a second interchangeable control.

- Frozen [train220](../E0/train220.md), validation16, no test access. Draw a run uniformly, then a target uniformly from frame 1 through its last frame. Preserve transients and solver changes. Only observed history during training. Fit scales on real train220 frames, including frame zero, before any validation. Reproduce the original nine scales exactly. Fit one FP64 population mean and standard deviation per extra field, shared across arms. Pad missing slots with literal zeros **after** standardization. Keep real geometry and prescribed controls.
- Six FAFT zero-shift blocks, widths 544/288, 17/18 heads, 2×2×2 patches, C8, physical B8, H=1. Scratch seed 17. Widen only patch projections. Clone the common **initial** weights, not a trained checkpoint. Zero the additional trainable input columns and share initial decoder rows by field name. Keep the common projection operations intact. For the new decoder use a shared PCG64 bank (seed sequence `[17,3]`, uniform PyTorch Linear bounds, FP32) sliced by field. Pin SHA-256 of the concatenated binary digests of the common and extra parameters. The common digest comes from the original x86 worker, not a Mac recreation. Check the original four common step-zero scores before the first update.
- Per example and supervised field, use FP32 `‖ŷ − y‖₂ / (‖y‖₂ + 1e−6)` over the full standardized spatial grid. Average equally over B8 and the 9, 11 or 13 outputs. No clipping, masking or physical loss. No rollout training. FP32 weights, BF16 autocast, AdamW decay 0.01, 8,000 updates of warmup to `3e−4 × √2`, cosine to 10%. No accumulation or recomputation.
- 400,000 updates = 3.2M targets per fit. Match the control’s two-rank partition, 40 ordered draw digests, sampler states, initialization, calibration, evaluation support and numerical policy. Control: `e5/xl-start-01/xl-c8-base`, [deployment](https://github.com/spolu/tokamak/commit/5507d3e42705330446df91607d824f517169da50), step 400000. If equivalence fails, stop and request a fresh control. Never silently substitute another fit.

### Readout and decision

Evaluate standardized MSE on the **common nine only**, never raw optimization losses. Average within each simulation, then across simulations. Report each added field separately against persistence. Log every update, recover and monitor every 10k updates, full validation every 50k. Use the [existing stop rule](../E5/PLAN.md#measurements-and-stopping) on full common-nine reset MSE. Report the minimum and actual terminal checkpoint separately. Compare equal completed budgets and measured GPU-hours; no extrapolated endpoints.

1. Report reset, +2/+4/+6/+8 µs on the four-step panel, their mean, per-run paired changes and wins, field contributions and both geometry groups by sign and power. The [control](../E5/startup/README.md#final-forecasts--32m-targets) scored **.002566 reset / .006481 four-step / .011772 at +8 µs**. A gain at one intermediate checkpoint does not decide the experiment.
2. Replay each actual terminal checkpoint in FP32, TF32 off. Per fit: 16 uninterrupted cold trajectories from G₀ plus seven nulls and 16 warm continuations from the eight observations before the final 100 targets. Give each arm only its specified inputs. No solver refresh. G₉ is the first cold prediction with no observed dynamic input. Stop at nonfinite output or standardized field RMS above 100. Record all failures and missing windows, including auxiliary failures.
3. Score the [same physics](../E5/startup/c8/README.md): startup, cold frames 400–499, cold tail and warm tail. Report grid and midplane validity, moment correction, 21 power checks, signed particle and heat flux, 34-cell radial errors with missing-support bounds, thermal response, paired triangularity contrasts and the [ion-temperature hole](../E3/hole/README.md). Recompute transport from common fields. Preserve drift flags. The control recovered ≥half of reference separatrix flux in 9/16 cold tails but passed **0/16** whole-cold grid checks.
4. **Follow-up rule:** call M3 history promising only if `ei` beats `aux` at reset in the mean and in ≥10/16 runs. Nominate a deployable state for replication only if it also beats `base` on mean reset and +8 µs, reduces median absolute cold-tail separatrix flux error on complete support and does not lose warm grid or power passes. Prefer fewer required fields among qualifying arms. This is a one-seed screen, not proof of closure or physical eligibility. Keep the full [physical requirements](../E5/PLAN.md#physics-scorecard--every-fit-all-16-validation-runs) and whole-cold validity separate.

## Which other data are usable?

**Index audit, not a new payload readback.** Verified all 236 pinned E0 markers and core, extended and kinetic indices. All four M3 labels, units and clocks are present. Kinetic snapshots align at frames 0, 5, 10, …, with matching native times and solver revisions. Counts below are before sampling; the origin is the last observed frame `t`. Training needs `t+1` in the run; scored forecasts additionally require `t ≥ 31` and every target through the indicated lead.

| Support | Train220 | Validation16 |
|---|---:|---:|
| Real 3D frames | 181,003 | 12,656 |
| M3 one-step targets from frame 1 | 180,783 | 12,640 |
| Standard reset / four-step origins | 173,963 / 173,303 | 12,144 / 12,096 |
| Paired electron–ion kinetic snapshots | 36,286 | 2,537 |
| Kinetic origins with a next target | 36,237 | 2,536 |
| Simultaneous kinetic reset / four-step origins | 34,697 / 34,578 | 2,424 / 2,411 |
| Exact warm-tail starts with kinetic data | 49/220 | **1/16** |

**E4-C remains parked.** If opened separately, compare three fresh C8/B8 XL predictors on the **same simultaneous origins**: nine-field history alone, plus the four M3 values at `t`, or plus the two mapped 12×8 velocity grids at `t` (192 local values). Use matched input projection capacity and null unused slots. Train and score the same nine targets. Start with a +2 µs information test; do not compare a sparse fit to the dense control, repeat snapshots between saves, interpolate from the future or claim autonomous skill. E0 retains cell means, not all 48 DG coefficients. A recurrent kinetic model needs a separate design.

**Do not bundle other fields into E4-B.** Total M2 overlaps its two components. Core flows and temperatures, Hamiltonian diagnostics and derived `vr`, `Gamma`, `thermal` are not clean independent tests of higher kinetic moments. Adaptive source diagnostics are not prescribed controls; do not supply realized future forcing. A source-state ablation would answer a different question.

Reproduce the counts from [local E0 receipts](../E0/exports.md#per-run-keys) only. `ROOT` contains each `_verified.json` and three `index.json` files under the original prefixes. `PINS` is the trusted E5 input map keyed by prefix including its trailing slash, with marker `sha256` and E5 input `bytes`. No archive, field array or GPU required.

```sh
cd e1
PYTHONPATH=.. uv run --locked python -B -m results.E4-B2.support ROOT PINS
```

## Resources and admission

Four independent two-H100 groups on one eight-GPU node, four examples per rank. Share a read-only 13-field host cache (~129.65 GiB of dynamic FP32 data). The [nine-field reference](../E5/startup/README.md#concurrent-preflight) processed 43.35 targets/s per pair: ~20.5 optimizer hours each, ~164 optimizer GPU-hours for four fits. The earlier node ran ~23 h and cost ~€588 including its watchdog. **Not a quote or a cap.** Wider-input throughput, peak memory, staging, evaluation and storage need fresh estimates.

One dedicated node and independent shutdown guard, 36 h including cleanup, €1,200 campaign cap. Private logical namespace `e4/b2-xl-01/`. Verify inputs, job identity and sampler; require concurrent FP32/BF16 loss agreement within 2%, gradient cosine ≥0.98, peak allocation below 90%, exact next draw, LR and optimizer update on recovery, and projected completion before cutoff. No replacement dispatch.

[Field cache](../../e1/forecast/e4_fields.py) · [Autonomous replay](../../e1/freerun/e4_replay.py). Save all M3 outputs separately, including for `aux`; only common fields enter physics. Score M3 errors against standardized FP32 targets in FP64, with per-run persistence from native values. Common full reset retains the original FP64 reference calculation.

Data: Hoffmann et al., [TCV Miller Geometry Parameter Scan](https://doi.org/10.5281/zenodo.20146930) · [Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff). Scientific review only.
