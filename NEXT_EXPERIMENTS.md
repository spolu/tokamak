# Next experiments: what explains the Fourier advantage on MAST?

**Live register · 14 December 2026.** [Current paper](report/mast-forecasting.pdf) · [Results and reproduction](artifacts/followup/README.md). The reference campaign reduced profile and peak errors under recorded-actuator replay. It did not resolve an arrival-time gain at the reference radius. The official test split remains sealed.

**Original series paused after 1A and 6.** Both hosts stopped and protected, public IPs released, artifacts retrieved. No further original-series launches.

## Complete: [C2 and D2](M_EXPERIMENTS.md) · [final results](artifacts/m/CD2-final-results.md)

D2.2 led on mean error (0.41003), beating M-1D by 1.72% on average and winning all three seeds. C2.3 was close at 0.41061. All 36 fits and 240 paired intervals verified. Four H100s released after 34.68 aggregate hours. No further runs scheduled.

Both families map ten Thomson frames and trailing magnetics to ten parallel 5 ms leads using past-only actuators. Each of six width-192 blocks mixes time with causal attention, then space with **C: grouped Fourier** or **D: self-attention**, then applies a pointwise SwiGLU. Keep the same masking, reconstruction and forecast tasks. Compare each new stage with its immediate predecessor, not suffix order.

| Pair | Cumulative change | Test |
|---|---|---|
| C2.0 / D2.0 | Scale to 3.03M weights | [Complete](artifacts/m/CD2-scale-results.md): C −0.56%, D −1.05% profile error vs M-1; each won 2/3 seeds. C2.0 led by 0.39%. |
| C2.2 / D2.2 | Predict equilibrium after block 2; penalize axis errors | [Complete](artifacts/m/CD2-geometry-results.md): gradient error fell but closure dropped to 63.4% for both. Forecast error vs .0: C +0.07%, D −0.68%. |
| C2.3 / D2.3 | Add gated predicted flux-surface context to blocks 3–6 | [Complete](artifacts/m/CD2-flux-results.md): vs .2, C −0.23%, D +0.40% error. Only one seed improved in each family. |
| C2.1 / D2.1 | Positive latent density and energy, separate measurement residual | [Complete](artifacts/m/CD2-thermo-results.md): vs .3, C +8.68%, D +7.29% error. Both worsened on all three seeds, including on direct fallback. |
| C2.4 / D2.4 | 64 shells with shared faces, sources and an open edge | [Complete](artifacts/m/CD2-shells-results.md): vs .1, C +0.34% (unclear), D +1.90% error (worse on 3/3 seeds). Shells covered about 34% of windows. |
| C2.5 / D2.5 | Conductive power plus signed residual transport | [Complete](artifacts/m/CD2-conduction-results.md): vs .4, C +0.27%, D +0.52% error. Both intervals include zero. |

[Three-seed amendment](artifacts/m/CD2-resume-timing.md) · [Frozen protocol](artifacts/m/CD2-protocol.md). All 12 probes passed. The user reduced the original 60-fit plan to 36 fits before any fit finished. All comparisons used seeds 17–19, including M-1 references. C2/D2 had a 26-epoch ceiling vs M-1’s 30. Each pair is a separate 12 aggregate H100-hour stage with a 2 h/fit guard. No use of the old ledger. [Rehashed diagnostic metadata](artifacts/m/CD2-inputs.json): 3,431/5,641 training and 819/1,357 validation shots have explicit SI density units. Retain the others on the direct path. No true EFIT input or label-dependent routing. D-only logit bias and replay are outside this run.

**[M-0 and M-1 complete](artifacts/m/M-1-final-results.md)** · 20 verified fits, 8.446 aggregate H100-hours. B had the lowest mean NRMSE (0.41176). C had lower mean error than D but won only two seeds; primary comparison unresolved. A/B stay archived.

| ID | Question | Status / next decision |
|---|---|---|
| 1 | Is the Fourier gain explained by capacity or spatial reach? | **Complete.** [At 0.81M](artifacts/followup/01-capacity.md), dilation closed 64% of the gap; Wide24 still won 7/10 seeds. [25M probe](artifacts/followup/01-capacity-gate.json) rejected both larger fits: 7.02–7.17 h each exceeds the 2 h cap. |
| 2 | Does heating timing improve across radius? | **Complete.** [Maps and intervals](artifacts/followup/02-heating.md): XL48 lowered peak error in 22/22 supported bands vs Local; no resolved timing gain at 1.15 m. |
| 3 | Does the gain survive removing future actuators? | **Complete.** [Ten-seed report](artifacts/followup/03-past-only.md). FNO12 beat Local by 2.62% without future traces; peak MAE rose from 74.3 to 166.6 eV. |
| 4 | Can conservative models distinguish prescribed laws? | **Complete.** [Report](artifacts/followup/04-conservative-closures.md). Synthetic check passed; real-shot closure not identified. |
| 5 | Can we reconstruct MAST electron energy and constrain a balance? | **Complete.** [Audit](artifacts/next/05-energy-balance.md): electron inventory on 79/80 shots. Power balance not identifiable. |
| 6 | Which actuator information matters? | **Complete.** [Five-seed screen](artifacts/next/06-actuator-information.md): target records gave the larger all-window profile gain. Adding beam alone cut Wide24 peak MAE from 150.8 to 61.0 eV. |
| 7 | Can more diagnostic history replace global mixing? | **Paused.** [Histories recovered](artifacts/next/07-history.json); no training. |
| 8 | What is special about the Fourier basis? | **Paused.** [Basis audit](artifacts/next/08-bases.json) and CPU preflight passed. No GPU run. |
| 9 | Does coordinate choice change the comparison? | **Stopped at availability check.** [Projection report](artifacts/next/09-flux-coordinates.md): 596/800 origins usable, all projection checks passed. No as-issued equilibrium evidence; no forecast fit. |
| 10 | Does the advantage transfer across regimes? | **Paused.** [Audit](artifacts/next/10-splits.json): five holdouts passed support checks and CPU preflight. No training. |
| 11–13 | Physical closures, simulation transfer, predict-first comparison | **Conditional**, not automatic continuations of a positive replay score. |

Update the register, paper, and linked evidence at each completed comparison or material data gate. Commit and push verified milestones. Email completed reports and material changes; do not email raw data. Count unique verified model–seed pairs, not copies relayed between hosts.

## Shared protocol

- Reuse the [audited temporal split](artifacts/full/audit.json): 5,641 training shots, 100 validation shots for model selection and 1,257 for reporting. These validation results have already informed this plan; all follow-ups are exploratory. Keep all 2,004 official test shots sealed. Do not select events, radii, seeds or models by report performance.
- Freeze a new configuration, code/data hashes, model sizes and contrasts before each run. Write new outputs separately; never change the completed H100 campaign or its ledger. Reproduce persistence and the archived reference scores before comparing new fits.
- Unless explicitly varied below, reuse the [campaign recipe](configs/h100.yaml): seeds 17–26, identical shot windows and batch order, masked inputs, float32, AdamW, effective batch 256, learning rate 0.001, gradient norm cap 1, up to 50 epochs, patience 8, best selection NRMSE. Forecast ten 5 ms steps without teacher forcing. Match optimization steps and report actual wall time and memory separately.
- Primary profile score: mean shot NRMSE with the pinned TokaMark scales. Also report temperature and density errors by lead, the observed-origin subset, and change errors on channels observed at both endpoints. Average seed-specific errors within shot, then bootstrap paired whole shots 10,000 times. Report 95% intervals, seed spread, sample counts and failures. A negative candidate-minus-reference error favors the candidate. Do not count seeds, pixels or windows as independent shots.
- The original campaign ledger stays frozen. The original-series pause does not apply to the separate M-1 plan. Keep cumulative accounting across restarts, 2 h/fit and 12 h/stage runner guards, and automatic release. Measure 100 synchronized updates after warmup, validation, peak memory and checkpoint I/O. Declare any reduced matched comparison **before** fitting, never by report score. For experiments 6–10 use a fixed five-seed development screen (17–21) unless a stricter resource gate is declared before the first fit. Do not mix five-seed and ten-seed arms in a contrast.

## 1. Match the capacity of local and Fourier models

**Question.** Does Fourier mixing still help when the stencil model has the same number of trainable weights and a wider receptive field?

| Stage | Frozen Fourier reference | New local and dilated controls | Parameter gap |
|---|---|---|---:|
| A, primary | Wide24, width 64, 808,210 parameters | width 91, 803,742 each | −0.55% |
| B, resource-gated | XL48, width 256, 25,441,810 parameters | width 512, 25,203,218 each | −0.94% |

Use the existing four-block operators: three-point stencils with dilations `(1,1,1,1)` or `(1,2,4,8)`, replicated boundaries and the same lift, control encoder, change head and rollout. Count weights programmatically. Check memory before Stage B. If microbatching is necessary, accumulate gradients with the full batch's valid-target denominators, clip once per optimizer update and verify one-step agreement. Parameter matching does not imply equal FLOPs.

**Decision.** Compare Fourier minus ordinary local and Fourier minus dilated at each size, including the observed-origin subset. A negative interval against both controls supports an advantage beyond parameter count and this increase in spatial reach. If the dilated control closes the gap, prioritize a receptive-field explanation. An interval crossing zero is inconclusive, not proof of equivalence. Report the capacity-matched results alongside the existing 103K/106K comparison.

**Stage B decision (13 December):** Both width-512 stencils fit in memory (40.41 and 40.54 GB peak allocated, decimal). Synchronized median updates took 1.960 and 1.990 s. Conservative projections for 50 epochs were 7.02 and 7.17 h per fit, or 141.96 h for all 20. Both caps fail; no Stage B training. Reducing the seed count cannot fix the per-fit overrun. The profile used 0.128 runner hours, separate from past-only training. XL48 has no matched-capacity stencil result.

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

## 5. Reconstruct the MAST energy balance

**First distinguish electron thermal energy, equilibrium diamagnetic energy and the global power balance.** A discrepancy between the first two is not a transport residual. A stored-energy derivative alone does not measure losses.

- Start with the first 100 training shots in the frozen manifest order flagged for all nine catalogue signals (1,248 candidates). Use 20 for implementation checks, then 80 for the time-aligned audit. No outcome-based replacements. Fetch selected auxiliary arrays into an independent cache. Never mutate the benchmark stores. Report all exclusions and units.
- Check time bases, pressure calibration against $e n_e T_e$ with temperature in eV, magnetic axis, last closed surface and flux mapping at known midplane radii. Derive volume elements by axisymmetric integration inside the boundary. Keep electron inventory estimates conditional on documented units, diagnostic location, radial coverage and time alignment. Evaluate sensitivity to branch choice, interpolation, edge coverage and geometry.
- Integrate powers over 50 ms intervals rather than differentiating noisy individual frames. Audit the meaning of the two loop voltages, plasma current, total injected beam power, radiation and ion temperature. Never equate injected with absorbed heat, carbon temperature with bulk ion energy, or either loop-voltage product with ohmic heat without accounting for inductive energy. Quantify constrained terms and missing contributions. Do not tune a free source or loss to close the balance.
- **Frozen after 20 development shots:** require explicit SI density, eV temperature and aligned 5 ms grids. Check the LCFS polygon, axis, 95th percentile boundary deviation and maximum absolute normalized-flux error at all six 90/95/100% midplane landmarks (both errors ≤0.02). Volume quadrature must agree with the polygon within 2%. For electron inventory require ≥12 positive outboard samples covering normalized flux 0.05 to 0.90 with gaps ≤0.125. Compare inboard only on measured overlap (reach ≥0.70). Test chord height, one-frame geometry lag, coarser mesh, nearest interpolation and zero-edge taper. Use medians within each discharge, then medians and a 10,000-resample shot bootstrap across discharges.
- **Gate for 9:** require ≥50/80 audit shots with a valid map and across-shot 90th percentile of median six-landmark errors ≤0.01 to proceed to a branch-preserving coordinate feasibility study. This checks internal consistency, not live availability or physical calibration. A full matched comparison also needs sufficient common support, small round-trip errors and an explicit equilibrium latency contract.
- **Decision:** publish inventory and uncertainty diagnostics where supported. Require independent energy, deposition and loss estimates to claim closure. Otherwise publish partial accounting and what remains unidentifiable. Feed only validated geometry into 9 and validated physical inputs into 11.

## 6. Decompose actuator information

Retrain Local, FNO12 and Wide24 with the same past inputs plus (i) future recorded beam power only, (ii) current and line-density targets only, or (iii) all except beam power. Compare with the same seeds from past-only and full replay. Mask excluded availability flags as well as values. Test invariance to perturbations and check that admitted samples still affect the features. Compare the incremental value of beam information both alone and conditional on other signals. Report paired profile errors, sustained peak/timing, misses and the change in Fourier minus Local. No causal or live-command claim.

[Development plan](configs/information.yaml): five matched seeds, nine new arms. Compare beam vs past, targets vs past, all except beam vs targets (increment from gas), and full vs all except beam. The same contrasts apply to each model and to Fourier-minus-Local. The two endpoints come from the original replay and Experiment 3, restricted to seeds 17–21.

**Result.** Both Fourier models beat Local on all five seeds under every information restriction. Adding the beam record to targets and gas reduced Wide24 peak error by 79.7 eV [62.9, 95.8] and arrival error by 2.87 ms [1.62, 4.13] on 45 common detections. No causal inference. [Scores](artifacts/next/06-scores.json) · [Curves](artifacts/next/06-curves.json).

## 7. Temporal memory versus spatial context

Compare one, three, six and ten consecutive released frames (5, 15, 30 and 50 ms input windows; oldest-to-newest spans 0, 10, 25 and 45 ms) for Local, dilated and FNO12. Use identical eligible windows across lengths, the same history encoder per channel, no future profiles or post-cut actuators, and fixed masks for unavailable history. Derive support without inspecting outcomes. Verify the newest input against the archived profile and perturb all future samples. Report completeness, missingness and the paired change in the Fourier–Local gap between one and ten frames. A shrinking gap suggests that spatial context substitutes for missing history; persistence of the gap does not prove nonlocal transport.

[Development plan](configs/information.yaml): five seeds and twelve new arms, including the one-frame control. Append nine older pairs of standardized values and binary masks to the pointwise lift (36 columns, 1,152 weights initialized to zero). Supply the same fixed context at each forecast step. Left-pad unavailable or withheld slots with zeros including both availability flags. Keep the 12,570 reporting windows for every arm. Repeat on 10,177 observed origins and 8,646 windows with both signals observed somewhere on every one of ten frames. Only 24 missing origins have any usable older history. Primary interaction: (FNO12 − Local) at ten frames minus the same gap at one; a positive change means the absolute Fourier advantage shrank if both gaps remain negative.

## 8. Spectral inductive bias

Match the small Fourier model against a cosine basis, learned low-rank mixing, fixed random orthogonal bases, wavelets and multiscale dilated stencils. Hold the input protocol, readout, rollout, boundary treatment where possible, and optimization fixed. Disclose real degrees of freedom, effective spatial rank, parameter counts and runtime. Contrast smooth ordered bases against random and learned bases; distinguish global reach from frequency ordering. Report boundary and lead-specific errors alongside shot scores.

[Frozen plan](configs/transfer.yaml): past-only, one input profile, seeds 17–21. Compare FNO12 against the first 23 DCT-II directions; compare that low-pass cosine model against (i) DC plus 22 randomly sampled nonzero DCT frequencies and (ii) DC plus a random orthonormal complement. The scattered-frequency comparison changes frequency selection, not the basis family, rank, optimizer or channel matrices at initialization. Reordering the same modes would not test low-frequency preference. Also evaluate a coarse Haar tree, learned analysis and synthesis directions, and multiscale dilation. Retain the Local and FNO12 checkpoints from 3 for precisely the five matched seeds.

The fixed real mixers have 102,290 weights, equal to FNO12 after excluding its 4,096 inactive imaginary DC weights. Each uses 23 spatial directions after reflection and cropping. The learned alternative has 18 directions to pay for trainable spatial factors; report it as a different rank. The stencil has a different boundary rule. For boundary sensitivity report the outer eight channels at each end together versus the central 104, using common target support for each model pair. No physical interpretation of mode order or diagnostic radius is assumed.

## 9. Magnetic flux coordinates

Audit equilibrium coverage and the diagnostic plane first. Use only equilibrium information available by the cut. Handle the two branches explicitly; a Thomson channel is not a flux shell. Check round-trip projection error, masking and sensitivity to equilibrium age. Retrain local and Fourier models on exactly the same shots and windows in both coordinate systems, always scoring native channels. If geometry fails validation, report the failure rather than substituting a channel index. Estimate the paired difference between architecture contrasts in the two representations.

**Projection gate, before the 80-shot analysis.** Reuse the 20 development and 80 audit shots from 05 and the same ten sampled training origins per shot. No validation or forecast labels. Compare a geometry snapshot one 5 ms frame before the input profile with snapshots at the profile and 10 ms earlier. These are timestamp lags, not verified delivery latencies. Split the diagnostic chord at its sampled flux minimum. Keep inboard and outboard values and masks separate; never average them. Reject disconnected chords, negative normalized flux below −0.02, folded or duplicate coordinates, and branches with fewer than 12 measured samples per variable. Clip small negative flux to zero before testing monotonicity. Resample each branch to 60 nodes in R or square-root normalized flux and back, applying the same masked linear interpolation rule. Score both reconstructions on common observed native channels, scaled by the training standard deviations. Average the two variable RMSEs per origin, take medians within each discharge, then summarize across discharges. Measure paired projection discrepancy as the absolute difference in the two errors per origin.

Require ≥50 audit shots and ≥50% of all 800 windows usable at the primary lag. Require median shot-level channel retention ≥85% of measured inputs, median normalized round-trip error ≤0.05 for each grid, and 90th percentile absolute paired discrepancy ≤0.02. Report one- and two-frame lag sensitivity and all exclusions. These engineering tolerances screen for substantial projection distortion; they cannot establish physical accuracy or prove that a smaller forecast difference is meaningful. A passed projection gate alone cannot establish what equilibrium was available when the forecast was made. Without as-of evidence, stop before training and document the distinction.

## 10. Regime generalization

Construct separate development splits within the original training shots for high heating power, high density, unusual current trajectories, magnetic shape and a held-out campaign. Freeze defining variables and thresholds before fitting. Split by shot, exclude proxies based on forecast error, recompute training-only normalizers per split, and reserve disjoint checkpoint-selection shots. Compare Local, Fourier and persistence on identical windows. Report coverage and covariate shifts. Skip unsupported regimes explicitly. These are development stress tests, not official test scores.

**Frozen split rules.** Use only the 5,641 training shots. For each scalar below hold out the top decile (linear 90th percentile, ties included) of finite eligible shot descriptors. Exclude shots with missing descriptors from that comparison, not from other comparisons. For campaign transfer hold out all M7 and train on M5/M6; exclude unknown campaign labels. Regimes can overlap across experiments.

- Beam: mean recorded injection power over the shot from the pinned statistics table. This is a high time-average, not a threshold on the peak.
- Density: median across sampled origins of mean measured Thomson density, requiring ≥3 origins with ≥12 finite channels. Use the released numerical scale, not a claim of absolute calibration.
- Current trajectory: largest absolute 50 ms change in the **current target** across sampled actuator windows. Require ≥2 complete intervals beginning at or after 0.1 s with both endpoints ≥200 kA. This tests program changes, not actual current ramp rates.
- Magnetic configuration: shot-mean equilibrium elongation from the pinned statistics table. This retrospective descriptor is never an input. No as-of reconstruction is assumed.

In the frozen shuffled manifest order, reserve 100 remaining shots for selection and the next 250 for an in-distribution comparison. Require ≥200 shifted and ≥2,000 fitting shots per task. Fit only on the rest. Recompute moments using finite input profiles and strictly pre-cut actuator values from that fit partition. Compare Local, FNO12 and persistence under past-only inputs with the original evaluator scales, keeping every sampled window. Estimate paired Fourier-minus-Local contrasts in each holdout and their difference with independent resampling of the two disjoint shot sets. Neither metadata nor post-cut actuator values used to assign a regime enter the model. This is a retrospective stress test, not a classifier of forecast-time regimes.

**Support check:** each row also reserves 100 selection and 250 in-distribution control shots. The shift groups are not independent. In particular 264 beam holdouts belong to M7, and no M5 shot meets the high-beam threshold. Interpret each stress test as a joint change in covariates, not an isolated intervention.

| Shift descriptor | Inclusive cut | Fitting shots | Shifted shots | Excluded |
|---|---:|---:|---:|---:|
| Mean beam power | 1.682 MW | 4,702 | 562 | 27 |
| Density, release scale | 2.852 × 10¹⁹ | 4,716 | 563 | 12 |
| 50 ms current-target change | 196.43 kA | 4,534 | 553 | 204 |
| Mean elongation | 1.88734 | 4,645 | 556 | 90 |
| Campaign | M7 | 2,924 | 2,140 | 227 |

## Conditional work

- **11 — Conservative neural transport.** Return to real-shot face-flow learning only if 5 and 9 validate geometry, sources, losses and uncertainties independently.
- **12 — Simulation transfer.** Consider bounded simulation pretraining only if real-data controls identify a specific generalization deficit and a validated mapping to observations. Compare against identical real-only fine-tuning. No bulk simulation download.
- **13 — Predict-first heating.** Seek equal-energy schedules with resolvable model disagreement only if the input contract supports proposed commands. Freeze the contrast and timing rules before viewing outcomes. Historical replay is not a prospective shot. No operation of experimental hardware.
