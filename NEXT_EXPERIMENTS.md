# Next experiments: what explains the Fourier advantage on MAST?

**Status: proposed, not run.** The completed TokaMark 3-1 replay campaign found lower profile and heating-peak errors with Fourier models, but no resolved improvement in arrival time. The next four experiments separate model capacity, spatial structure, actuator information and transport physics. Start with **1 at 0.81M parameters**. Run **2** on existing checkpoints, without waiting for larger fits.

## Shared protocol

- Reuse the [audited temporal split](artifacts/full/audit.json): 5,641 training shots, 100 validation shots for model selection and 1,257 for reporting. These validation results have already informed this plan; all follow-ups are exploratory. Keep all 2,004 official test shots sealed. Do not select events, radii, seeds or models by report performance.
- Freeze a new configuration, code/data hashes, model sizes and contrasts before each run. Write new outputs separately; never change the completed H100 campaign or its ledger. Reproduce persistence and the archived reference scores before comparing new fits.
- Unless explicitly varied below, reuse the [campaign recipe](configs/h100.yaml): seeds 17–26, identical shot windows and batch order, masked inputs, float32, AdamW, effective batch 256, learning rate 0.001, gradient norm cap 1, up to 50 epochs, patience 8, best selection NRMSE. Forecast ten 5 ms steps without teacher forcing. Match optimization steps and report actual wall time and memory separately.
- Primary profile score: mean shot NRMSE with the pinned TokaMark scales. Also report temperature and density errors by lead, the observed-origin subset, and change errors on channels observed at both endpoints. Average seed-specific errors within shot, then bootstrap paired whole shots 10,000 times. Report 95% intervals, seed spread, sample counts and failures. A negative candidate-minus-reference error favors the candidate. Do not count seeds, pixels or windows as independent shots.
- No new compute reservation is implied. Before paid training, profile 100 synchronized updates after warmup, validation, peak memory and checkpoint I/O. Check the cumulative ledger and the 2 h/fit and 12 h total caps; stop for approval before any overrun. If only a subset fits, declare a smaller matched comparison **before** fitting, not after seeing scores.

## 1. Match the capacity of local and Fourier models

**Question.** Does Fourier mixing still help when the stencil model has the same number of trainable weights and a wider receptive field?

| Stage | Frozen Fourier reference | New local and dilated controls | Parameter gap |
|---|---|---|---:|
| A, primary | Wide24, width 64, 808,210 parameters | width 91, 803,742 each | −0.55% |
| B, resource-gated | XL48, width 256, 25,441,810 parameters | width 512, 25,203,218 each | −0.94% |

Use the existing four-block operators: three-point stencils with dilations `(1,1,1,1)` or `(1,2,4,8)`, replicated boundaries and the same lift, control encoder, change head and rollout. Count weights programmatically. Check memory before Stage B. If microbatching is necessary, accumulate gradients with the full batch's valid-target denominators, clip once per optimizer update and verify one-step agreement. Parameter matching does not imply equal FLOPs.

**Decision.** Compare Fourier minus ordinary local and Fourier minus dilated at each size, including the observed-origin subset. A negative interval against both controls supports an advantage beyond parameter count and this increase in spatial reach. If the dilated control closes the gap, prioritize a receptive-field explanation. An interval crossing zero is inconclusive, not proof of equivalence. Report the capacity-matched results alongside the existing 103K/106K comparison.

**Deliverable:** size, throughput and memory table; per-seed curves, paired differences and shot-level scores.

## 2. Map the heating response over radius and time

**Question.** Is the improvement mainly a better estimate of the temperature excursion, or does it also recover the spatial progression of the response?

1. Reuse the frozen [event rules](configs/pulses.yaml), event IDs and checkpoint hashes. Keep the 72 sustained starts separate from the two isolated pulses. Reproduce the original 1.15 ± 0.02 m result first. Use the same first qualifying event per shot and type. Never filter on prediction quality.
2. Reconstruct the six pre-onset frames at all measured radii from the cached diagnostic traces. Align to the original forecast cut and save the actual offset from beam onset. Predict from the original inputs only. Use baseline histories and future target masks for scoring, never as new model features.
3. Plot observed and predicted temperature change from the local pre-onset mean, signed bias, and paired absolute-error differences by native channel and 5 ms frame. Compare Local, FNO12, Wide24 and XL48, then add the controls from experiment 1. Include support counts; mask cells with fewer than ten distinct shots. Use the same valid observations for both models.
4. For arrival maps use fixed bands centered at 0.35, 0.40, …, 1.45 m (±0.02 m, at least three valid channels). Require six valid baseline frames and ten complete outcome frames per band. Arrival is the first of two consecutive frames above baseline mean + 3 sample SD; repeat at 2 and 4 SD. Report misses, false alarms, last-frame maxima and timing MAE separately. Require ≥10 joint arrivals common to truth, both models and every seed. Never encode a miss as a zero timing error.

**Decision.** Keep the original band as the reference contrast. Treat the maps as descriptive, not a search for a significant radius. A lower peak MAE alone supports amplitude prediction. Assess timing separately with threshold sensitivity and the 5 ms sampling limit. Do not interpret diagnostic major radius as a flux coordinate, or an onset-aligned response as a measured heat velocity.

**Deliverable:** radius–time panels with coverage, peak errors, arrival errors and detection counts; a table of excluded events and reasons.

## 3. Remove future measured actuators

**Question.** How much of the apparent forecasting skill requires knowing the realized future actuator trace?

- Audit each actuator's timestamp, meaning and availability at the forecast cut. The current `command_only` implementation is **past-only**: it masks all samples at or after the cut. Only admit a future setpoint in a separate protocol if an archived, timestamped schedule proves it was available at the cut. Never substitute measured beam power for a planned command.
- Enable the protocol explicitly in a new campaign configuration; the current sweep intentionally accepts replay only. Retrain Local, FNO12 and Wide24 on identical windows under the restricted protocol. Reuse the corresponding replay checkpoints. A replay model evaluated with future inputs removed is a sensitivity check, not a replacement for retraining.
- Test that perturbing all realized future actuator values and missingness changes neither restricted features nor predictions. Retain the same training-only normalization, evaluation masks and event IDs. Use realized onset only to score responses retrospectively.

**Decision.** Estimate (i) restricted minus replay error within each architecture and (ii) Fourier minus local error within each protocol. Report the paired difference of these contrasts, overall and for sustained starts. If the gain disappears without future traces, limit the claim to replay. Past-only skill does not establish a response to a proposed schedule.

**Deliverable:** signal-availability manifest, leakage tests and a model-by-protocol table of profile, peak and timing metrics.

## 4. Compare conservative local and global transport closures

**Question.** With identical independently specified geometry, sources and losses, does access to distant plasma state improve the prediction of shared face flows and diagnostic profiles?

**Data gate.** Require a validated time-aligned equilibrium, diagnostic-to-flux mapping, shell volumes and their evolution, density units, particle sources, electron heating deposition, exchange, radiation and boundary losses. Record provenance and uncertainty. Injected beam power is not deposited electron heat. If these inputs cannot be specified independently, stop the real-shot closure comparison and report the missing inputs. Keep manufactured tests separate from MAST evidence.

**Implementation.** Extend the [manufactured shell model](src/tokop/models/shell.py). Evolve electron count and thermal energy per shell. Predict one particle flow and one heat flow per internal face, shared with opposite signs by adjacent shells. Apply identical source, loss, boundary and positivity rules to both models. Account for moving volumes where necessary. Change only the face-flow predictor: local gradients versus a parameter-matched global mixer. Do not fit an unconstrained source per shell.

**Checks and decision.** Verify zero flux, known diffusion and transported pulses, finite gradients, positive states and closed/open inventory balance to relative tolerance 10⁻¹⁰ in float64. Test recovery of known local and nonlocal synthetic laws before fitting real data. On MAST, project to measured channels and compare masked forecast errors, heating response, balance residuals and limiter activity under predeclared source and geometry perturbations. Only compare inferred flows with independent measurements or known synthetic truth. Even a robust forecast gain would support a predictive closure, not identify nonlocal heat transport uniquely.

**Deliverable:** data-readiness decision, balance-test results, matched closure comparison if feasible, and a list of unresolved physical ambiguities.
