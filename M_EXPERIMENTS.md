# M · Maximal neural models for MAST

**M-1 complete · 13 December 2026.** The first comparison was **M-1C versus M-1D**: with temporal attention fixed, does a Fourier operator or spatial attention better predict the plasma? Keep **A** (stacked history) and **B** (GRU) as baselines. Only B is recurrent, and only while reading observations. All four forecast ten leads in parallel. This supersedes the [earlier recurrent proposal](https://github.com/spolu/tokamak/blob/5e5b552/M_EXPERIMENTS.md).

M-1 tested the architecture comparison under past-only actuators. The replay ablation did not fit the budget. The [M-0 pilot](artifacts/m/M-0-pilot.md) and [full training gate](artifacts/m/M-0-full-audit.md) passed. Joint support reached 41,279 of 55,410 nonpilot training origins. M-0 is complete. [All eight probes passed](artifacts/m/M-1-profile-admission.md); the aggregate budget admits **20 P-only fits, all four arms, seeds 17–21, at most 30 epochs**. [All 20 fits verified](artifacts/m/M-1-final-results.md). Four dedicated H100s released, 8.446 aggregate hours charged including acquisition. PF remains deferred. The original matrix below describes the design, not an instruction to start 40 fits. [Original follow-ups](NEXT_EXPERIMENTS.md) are paused; both hosts released. Later M stages are proposals, not automatic launches.

## M-1 · Decision

**Unresolved.** D minus C was +0.00102 [+0.00028, +0.00178] NRMSE. Fourier (C) had lower mean error; spatial attention (D) won three seeds. Neither reached four wins. B (GRU + Fourier) had the lowest mean, 0.41176, down 7.16% from past-only Wide24 with different inputs, losses and forecast design. D had the lowest evicted Thomson errors. No model reliably closed a predicted boundary at every labeled origin: B reached 80.3%, C 73.1%, D 68.1%. Ridge still had the lowest gradient error. These results do not justify assuming usable geometry on every shot.

[Full report](artifacts/m/M-1-final-results.md) · [Paired scores](artifacts/m/M-1-scores.json) · [Reconstruction](artifacts/m/M-1-reconstruction.json) · [Reproduction and accounting](artifacts/m/README.md). No M-2–M-4 training or test evaluation.

## Next focus: C2 and D2

**Keep both spatial mixers.** C had lower mean profile and equilibrium field errors. D had lower hidden Thomson errors and fewer missed heating arrivals. The M-1 decision does not justify dropping either. Keep A and B as frozen references; B's 0.41176 is the best M-1 mean, not a capacity-matched control for the larger models.

| Proposed scale-only pair | Shared backbone | Spatial mixer | Stored parameters |
|---|---|---|---:|
| C2 | 6 blocks, width 192, causal attention (6 heads × 32), SwiGLU 256 | Fourier, 6 groups × 12 modes | 3,030,480 |
| D2 | Same | Self-attention, 6 heads × 32 | 3,030,864 |

Counts use the [M-1 modules](scripts/m_model.py) with the proposed dimensions, unchanged input and output heads and no new physics parameters. Each spatial mixer has 4d² matrix weights per block before the common pointwise path. D2 has 384 extra Q/K normalization scales; C2 has 36,864 inactive imaginary DC weights. Recount each implementation and profile both before admission. Matching weights does not match cost.

### Paired physics experiments

First compare **scale alone** against the corresponding M-1 models. Then add one intervention at a time to **both** branches. Compare each step with its predecessor, not just with M-1.

| Step | Shared change to C2 and D2 | What to check |
|---|---|---|
| Scale only | Keep M-1 inputs, losses, direct decoder and past-only contract. | Does capacity alone improve forecasts? |
| Magnetic geometry | Add axis stationarity and axis-referenced flux consistency to equilibrium supervision. Derive the poloidal field from predicted flux. | Field and gradient errors, axis distance, contour failures and boundary distance on common successes. |
| Flux-surface context | From each model's causal prefix after block 2, estimate normalized flux along the chord. Give the last four blocks the same feature construction: predicted flux coordinate, branch and a gated summary of tokens on nearby surfaces. Retain the native radial path. | Do opposite-branch measurements help without forcing equal profiles? Use only predicted geometry to gate; bypass the added path on invalid predictions. |
| Thermodynamic state | Decode positive electron density and thermal energy density on supported units. Derive temperature and pressure; distinguish latent state from noisy observations. | Native profile errors and positivity, with explicit fallback coverage. |
| Conservative transport | Subject to geometry and unit checks, apply the M-3 shell decoder below to both. Keep global access when predicting shared face flows. | Exact manufactured balances, positive inventories, explicit source and edge terms, and all-window skill including fallback. |
| Transport prior | Optionally split energy flow into a nonnegative-diffusivity conductive term and a signed learned residual. | Compare with unrestricted flows; do not identify the residual as measured nonlocal heat transport. |

The basic geometry experiment does **not** give D alone a flux-distance attention bias. A D-specific bias or C-specific spectral remapping would be a separate ablation. Keep each historical prefix causal. True EFIT maps, label availability and convergence remain supervision only.

For each proposed pair, match seeds 17–21, window order, eviction panels, selection rule and epoch ceiling. Report D − C, each model's change from the prior step, and **(D − C) after − (D − C) before** on the same shots. A negative interaction means D benefited more relative to C. Use the M-1 paired-shot procedure and report seed spread, throughput, memory, heating and reconstruction separately. These comparisons are exploratory. This is a design, not a new allocation or permission to spend the unused M-1 budget.

## M-1 · Four architectures, two information contracts

| Arm | How each radius reads its history | How radii communicate | What it tests |
|---|---|---|---|
| **A** | Stack the ten ordered slots; feed-forward projection | Fourier | Is a fixed history enough? |
| **B** | Shared forward GRU over the ten slots | Fourier | Is gated memory better than a fixed history? |
| **C** | Causal temporal self-attention | Fourier | Does learned temporal weighting improve on A and B? |
| **D** | Same causal temporal self-attention | Spatial self-attention | Does spatial attention improve on Fourier at fixed temporal architecture? |

Run every row separately under both contracts from [Experiment 03](artifacts/followup/03-past-only.md):

- **P (primary):** only pre-cut values and availability of the four task actuators (current and line-density targets, beam power and gas injection), up to 20 samples per trace.
- **PF (replay):** the same past plus the 200 recorded samples at or after the cut. For lead k expose only the first k 20-sample blocks, never later ones. This is conditional on the realized trace, not a proposed command.

No future profiles or magnetic observations in either contract. Supply actuators to the forecast head only, never the history or reconstruction heads. Historical measured plasma and coil currents are sensors, not the current target. P follows the archived cutoff for comparability; 3,897 of 12,570 first targets precede that cutoff, so P is not a real-time guarantee. Report these windows separately.

**4 arms × 2 contracts × 5 seeds (17–21) = 40 fits.** PF − P isolates access to future records given the past. It does not isolate the value of the past itself. No-actuator and future-only contracts are deferred; 06 separately tests individual actuator groups. No GRU inside C or D, no recurrent forecast, and no separate hidden-state rollout.

### Comparisons fixed before fitting

| Priority | Candidate minus reference, lower is better | Interpretation |
|---|---|---|
| Primary | D − C under P | Spatial attention versus Fourier, without future traces |
| Secondary | C − A, C − B, B − A under P | Attention, gated memory and fixed history with the same spatial operator |
| Replay | Repeat those four contrasts under PF | Do conclusions depend on the input contract? |
| Information | PF − P for each arm; (D − C) under PF minus (D − C) under P | Does access to future actuators change the spatial ranking? |
| Historical | Each M arm versus Wide24 under the same contract; versus XL48 under PF | End-to-end improvement, **not** an isolated architecture effect |

A 95% paired interval wholly below zero and D winning ≥4/5 seeds favors D; the symmetric result favors C. Otherwise call the comparison unresolved. Report cost and throughput even if scores tie. No best-seed selection. Secondary intervals are exploratory. This is not a full factorial of all temporal and spatial mixers: only C versus D isolates the spatial choice.

## What to beat

Mean validation NRMSE ↓, **seeds 17–21 only**, 1,257 report shots and 12,570 windows. These are averages of the archived individual fits, not the ten-seed means in the paper. These are pre-M-1 references.

| Frozen model | Parameters | Past-only | Replay |
|---|---:|---:|---:|
| Local | 103,058 | 0.45957 | 0.44462 |
| FNO12 | 106,386 | 0.44820 | 0.43446 |
| Wide24 | 808,210 | **0.44352** | **0.42973** |
| XL48 | 25,441,810 | not run | **0.42654** |

[Past-only results](artifacts/followup/03-past-only.md) · [Original campaign](report/mast-forecasting.pdf). XL48's ten-seed replay mean was 0.42617. Beating the five-seed XL48 score with a smaller model would be interesting, but extra history, magnetic sensors and supervision all change the problem. The architecture comparison below uses an **equal-information** control. No comparison of past-only M against replay XL48 will be called a matched win.

[75 more lines in file. Use offset=17 to continue.]

## Shared model and training task

### Observations and reconstruction targets

- Use ten released Thomson frames at −45,…,0 ms relative to the archived input profile. Retain all 120 native radii, both signals, masks, age of each last retained measurement and coordinate. Left-pad unavailable slots. Never discard an origin. Only 8,646 report windows have both signals somewhere in every frame; 10,177 have an observed origin. [History audit](artifacts/next/07-history.json).
- For each frame, take trailing 5 ms summaries of flux loops, three poloidal probe groups, saddle voltages, coil currents, solenoid current and measured plasma current. Take one causal mean per sensor and its validity mask. No interpolation from later samples. Use the [pinned TokaMark 1-3 fields](https://github.com/UKAEA-IBM-STFC-Fusion-FMs/tokamark/blob/807b6be7733d3a1653bfb76a3b592f7c8372ab15/src/tokamark/tasks_configs/group_1_reconstruction/task_1-3.yaml) but retain task 3-1 membership. Missing sensors stay masked; never substitute later values.
- At each historical prefix reconstruct the axis-referenced poloidal flux field ψ(R,Z), magnetic axis and signed axis-to-boundary flux span. Compare the planned 16×16 cosine expansion to a 256-vector basis learned only from the first 20 training shots. Keep the 65×65 grid. Derive the last closed flux surface (LCFS) as a closed contour enclosing the axis. In the Wb/rad convention, derive B_R = −(∂ψ/∂Z)/R and B_Z = (∂ψ/∂R)/R from the same scalar. This constrains poloidal-field divergence; it is not full magnetic-field reconstruction.
- **EFIT is supervision only.** True maps, convergence, label availability and geometry never enter features, routing or example selection. Apply magnetic losses only where valid. The [09 audit](artifacts/next/09-flux-coordinates.md) established projection feasibility, not timely delivery of EFIT. Reconstructing the present from measured diagnostics avoids assuming such delivery.

### The same direct forecast head

Lift observations to **[10 times × 120 positions × 120 features]**. Interpolate values and masks to the uniform radial grid without using withheld values. Broadcast an encoding of the magnetic summaries, add time embeddings, then apply four residual blocks. Each block contains a temporal mixer at each position, a spatial mixer at each time, and a pointwise feed-forward layer. Use pre-RMSNorm, bias-free projections, two-branch SwiGLU (160 hidden units), per-head query/key RMS normalization before RoPE, and PyTorch scaled dot-product attention. Apply rotary phases separately in 5 ms time steps and uniform radial cells, not on a flattened spacetime index. Use sigmoid output gates (five gates per token from the normalized input) on **all** temporal and spatial mixer branches, including the baselines. This is a headwise adaptation, not a copy of the full elementwise Qwen3.5 gate. Keep the pointwise spatial path outside the gate. No learned gate can expose later observations. No grouped-query cache, MoE or recurrent linear attention: our sequences are 10 and 120 tokens, not long language contexts.

Design references, pinned implementations: [Qwen3.5 full attention and gated MLP](https://github.com/huggingface/transformers/blob/70d0fc7446415764ff5161cdc45bfe3d8a7995a2/src/transformers/models/qwen3_5/modeling_qwen3_5.py#L845-L909) and [OLMo 3 normalization and attention](https://github.com/huggingface/transformers/blob/70d0fc7446415764ff5161cdc45bfe3d8a7995a2/src/transformers/models/olmo3/modeling_olmo3.py#L158-L234). These choices are hypotheses at MAST scale, not evidence from a plasma benchmark.

The final history slice feeds ten **parallel** lead queries. Each combines the local representation, a learned lead embedding, an encoding of the pre-cut actuator block and the mean of encoded admitted replay blocks through that lead (zero for P). A shared pointwise head predicts changes from the last retained measurement, falling back to training means where absent. Decode to native channels. No forecast reads an earlier prediction or its target. A separate prefix readout reconstructs the evicted profiles; pool over radius to reconstruct magnetic sensors and equilibrium.

### Capacity match

Aim within 5% of Wide24's 808,210 stored parameters. [Implemented models](scripts/m_model.py) · [CPU checks](tests/test_m_model.py). The shared pointwise path sits outside the gate. Five sigmoid gates modulate attention heads before output projection; other branches gate five equal feature groups.

| Component | Proposed implementation at width d = 120 | Matrix weights per block |
|---|---|---:|
| Temporal A | Right-mask later slots for each prefix; flatten 10d → 44 → d | 58,080 |
| Temporal B | GRU input 120, hidden 80, projected to 120; reset each window | 57,600 |
| Temporal C/D | Five attention heads × 24 features; causal mask | 57,600 |
| Spatial A/B/C | Six channel groups, 12 complex Fourier modes, eight reflected cells per end; dense pointwise path | 72,000 |
| Spatial D | Five-head attention over the 120 positions plus the same dense pointwise path | 72,000 |
| Shared feed-forward | Two d → 160 projections, SiLU product, 160 → d | 57,600 |

Grouping makes the spectral weights 2 × 12 × d²/6 = 4d², matching attention's query, key, value and output projections without narrowing D. The grouped operator is not identical to the archived dense FNO. Imaginary DC contributes 9,600 inactive parameters across four spectral blocks. Report that difference. Both space mixers see radial position; D has no periodic wrap. Masking must give finite outputs even for entirely missing frames.

With bias-free matrices, 13 RMSNorm scales, shared gate design, Q/K scales for attention, 10 time embeddings, 7 profile features, 115 sensor means and masks, 2 profile outputs, 115 sensor outputs and 259 equilibrium outputs, the verified stored counts are **844,848 (A), 842,928 (B), 843,120 (C), 843,312 (D)**. This budgets a shared 160→16 actuator encoder, eight-dimensional lead embeddings and a 160→64→2 forecast head. The shared weights match across A–D for a given seed; the temporal weights match between C and D and the spectral weights match across A–C. In the spectral arms the inactive imaginary DC weights have exactly zero gradients. P also masks the 16 replay-context features; its first head layer has 1,024 zero-input weights in every arm. CPU tests check causal isolation of profile, sensor and field reconstructions, no future actuator use in P, no later replay blocks in earlier PF leads, finite all-missing behavior and full backward gradients.

### Two objectives for every arm

1. **Forecast:** predict ten pairs of native Tₑ and nₑ profiles at 5, 10,…,50 ms. Average training-standardized masked squared errors equally across variables and leads.
2. **Reconstruct:** recover withheld historical measurements and the contemporaneous magnetic equilibrium. Each prefix can use only its retained present and past. A masks later stack slots, B runs forward, and C/D use causal attention.

Start with **L = L_forecast + 0.25 L_evicted + 0.25 L_equilibrium**. Normalize each term on its own observed support. Equalize temperature, density and magnetic sensor families in the evicted loss. For equilibrium use 50% flux-map error, 25% spatial-gradient error and 25% axis/span/boundary error, standardized with training statistics. Use true LCFS landmarks only inside the loss. Missing labels omit the corresponding term, not the example. Choose checkpoints by clean profile NRMSE.

**Random eviction:** leave half the training windows clean. In the other half, draw uniformly among (i) hiding 25% of observed points, pairing Thomson signals, (ii) removing a 12–24-channel band or a magnetic sensor family, and (iii) hiding an entire history frame, including possible loss of the newest. Hide values and availability *before* imputation, age features, interpolation, pooling and skip connections. Never treat naturally missing values as known. Redraw deterministically by seed, epoch and window, sharing masks across arms. Evaluate clean forecasts and an independent frozen corruption panel. Do not mask forecast labels.

## M-0 gate fixed before the 80-shot audit

[Plan](configs/m1.yaml). Use the first 20 training shots in manifest order for development, the next 80 for an engineering audit, without replacement. The 16×16 cosine approximation lost about 32% of gradient norm in relative L2 on the development frames despite only 2.3% median field error. Freeze a rank-256 uncentered SVD basis on **development only**, compare both on the next 80, and require a median within-shot relative error (then median across shots) ≤5% for field and ≤10% for gradients with physical grid spacing. These are projection floors, not predictive accuracy.

On the archived ten origins per shot require ≥40% of origins and ≥70% of shots with at least one jointly usable origin: valid Experiment 05 flux map including the six landmarks, plus ≥80 of the canonical 115 sensor means. Require ≥50% finite nominal samples per sensor in each trailing (t−5 ms,t] bin, using nanosecond ticks. Align by channel names, not array index. Preserve all forecast windows even when auxiliary labels are absent. Repeat the support and representation gates on the remaining training shots before validating. No use of official test stores.

## Validation and release gates

1. **M-0, input audit.** The pinned availability catalogue flags all eight input fields plus ψ on 5,342/5,641 training and 1,286/1,357 validation shots. Flags are not usable-window counts. First inspect training-only samples for sensor identity, units, cadence, finite values, flux sign, axis and boundary validity. Quantify the finite-basis reconstruction floor. Freeze preprocessing before validation. Acquire only required signals. Audit absence by campaign and report joint support. If magnetic reconstruction is infeasible, report the failure before changing the comparison.
2. **Leakage and parity.** Reproduce the archived partition, persistence and reference scores. Alter withheld values and masks, future diagnostics, all EFIT targets and forbidden actuators; permitted forecasts must stay unchanged. Perturb later history and verify earlier reconstructions are invariant. Under PF, change later actuator blocks and verify earlier leads are unchanged. Test all-missing inputs, gradients, direct output layout and checkpoint restart.
3. **Hardware.** Use up to four dedicated M nodes, not the original two. First profile all eight configurations on one H100: five warmups, 100 synchronized updates, validation, initialized checkpoint write/read and peak memory. Require effective batch 256; if necessary verify gradient accumulation before admission. Preserve 2 h/fit and **12 aggregate runner hours for M-1 across nodes**, including setup and profiling, not 12 hours per node. If 40 fits exceed the limit, first consider the complete 20-fit P comparison and record the revised plan before training. Do not trim by scores. Shard unique arm–contract–seed keys, rotate assignments across hosts, reserve budgets centrally, verify all artifacts and release idle nodes.
4. **Matched optimization.** Keep 5,641 training shots, 100 selection shots and 1,257 report shots, ten windows each. Fit transforms on training observations only. AdamW, learning rate 0.001, gradient norm cap 1, float32, up to 50 epochs, patience eight. Share window order and masks. Record actual updates, elapsed time, memory, latency and failures. The 2,004 temporal test shots stay sealed.
5. **Scoring.** Use benchmark NRMSE with pinned evaluator scales. Average seed-specific errors within shot, then perform 10,000 paired whole-shot resamples. Report 95% intervals, seed SD, wins, sample counts, observed-origin and full-history sensitivities, lead errors and jointly observed changes. Score the same 72 sustained starts for peak MAE, misses, false alarms and joint arrival timing (≥10 common detections across all compared seeds). Keep isolated events separate.
6. **Reconstruction.** Compare against last-observed and spatial interpolation for evicted samples; training-mean and regularized linear sensor-to-field estimates for magnetics. Report flux and gradient errors, axis and LCFS distances in cm and closed-contour success rate. Count failed contours explicitly. Improved agreement with EFIT is not independent validation of physical truth.

### Auxiliary evaluation details (fixed before reconstruction scoring)

- Score all finite evicted readings across the ten prefixes, using saved epoch-zero masks matched across arms within seed. For each family, compute RMSE on training-standardized errors within shot, then average over shots with support. Report each panel's sample counts. Last-retained uses earlier values of the same channel, else the training mean. For Thomson only, interpolate linearly over retained radii in that frame with nearest endpoint extension and last-retained fallback on empty frames. Magnetic sensor index is not a spatial coordinate.
- Score clean equilibrium outputs at every **labeled origin** (9,438 report windows), without imposing extra sensor eligibility. For the two references use the 42,002 labeled training origins. Predict 256 physical basis coefficients plus axis and signed span by their mean or ridge regression on standardized current-bin readings and masks. Minimize mean squared residual plus 0.0001 times squared slopes, with an unpenalized intercept. No validation tuning. Full historical inputs are available to the neural models, not the references.
- Use relative L2 errors on the full map and physical-spacing gradient, and Euclidean axis error. Select the outermost closed contour at predicted signed span enclosing the predicted axis, never using target geometry for extraction. Report symmetric mean nearest-segment distance between predicted and target boundary polygons in cm, plus failures separately. Compare distances only on common successes. Take medians within discharge, average seed statistics within discharge, then take the median over discharges. These diagnostics are descriptive, not selection criteria.

### Timing-only admission rule (before any M-1 GPU probe)

Charge the controller's actual elapsed time for every dedicated allocation, including acquisition, setup, profiling and teardown. Do not double-count the nested worker ledgers. Reserve future allocations centrally before requesting GPUs. Budget at least 600 s per planned training node outside fit projections for provisioning, data transfer, preflight and release, and retain any additional launch margin when assigning shards. Reject a plan that cannot be scheduled inside the remaining 43,200 s or that projects more than 7,200 s for any fit.

The [probe](scripts/m_profile.py) discards all disposable models. For each configuration, measure 5 warmups and 100 timed, synchronized AdamW updates at batch 256. On out-of-memory only, restart the probe with microbatches 128, 64, 32, then 16, retaining the effective loss denominators. Record p95 time, one selection pass, the epoch mask/permutation cost, optimizer checkpoint write and read, exact post-reload prediction agreement and peak allocation. Project each epoch as 1.15 × (221 × p95 + selection + sampling + max(1 s, twice checkpoint write)). Add 60 s, read time and two report-sized inference passes per fit. Do not rank probe scores.

[Admission order](scripts/m_budget.py): 40 fits × 50 epochs, then 20 P-only fits × 50. If even the complete 20-fit P comparison would exceed the caps, use the largest feasible common P-only epoch ceiling in **40, 30, 20, 15, 10, 5**, with unchanged patience and all five seeds per arm. Otherwise stop. Any reduced ceiling is a budget-limited screen, not a 50-epoch comparison. Freeze and report the decision before fitting. Do not add fits selected from observed results.

## Conditional studies, separate from the completed M-1 fits

- **M-2 · Which supervision helped?** Under P, run the same ablation within C and within D at original size. Compare forecast only, forecast with eviction only, plus evicted-value reconstruction, then plus equilibrium supervision (reuse M-1C and M-1D). This separates augmentation from learning to reconstruct. M-1 alone cannot attribute a gain to either loss.
- **M-3 · Conservative shell decoder.** Only after useful magnetic reconstruction. Compare to the direct head using the same inputs. Map the model's origin flux to 64 cells in square-root normalized flux, freeze geometry over 50 ms, share the shell state across branches but keep branch-specific observation residuals ([19.6% pressure disagreement](artifacts/next/05-energy-balance.md)). Compute positive volumes with 2πR dR dZ. Predict all interval rates in parallel and cumulatively sum shared face differences plus explicit sources for count N and electron energy E. Impose zero axis flux, open edge, conservative positivity and exact internal cancellation. Recover nₑ=N/V and Tₑ=2E/(3eN). Never equate injected beam power to absorbed heat. Use direct fallback outside supported geometry or units, reporting coverage. Check manufactured balances before real data. Effective rates are not identified physical transport.
- **M-4 · Scaling.** Beyond the proposed C2/D2 pair, a wider sweep could compare both families with fixed objectives at **0.106, 0.32, 0.81, 3.2, 12.8 and 25.44 million** parameters. Count actual weights, reuse the matched M-1 point, and plot error versus both size and H100 time. Use PF for the XL48 replay comparison. There is no archived past-only XL48. Each size remains subject to resource admission; do not assume a 25M attention model costs the same as XL48.
