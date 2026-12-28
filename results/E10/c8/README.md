# E10-C8 · How does FAFT forecast without evolving the full distribution?

[Explanation notes · moving waves and a candidate equation](EXPLANATION_NOTES.md) · [Campaign in the protocol](../../../PROTOCOL.md#e10--extract-a-rule) · [Temporal heads](heads/README.md) · [Two-token rule](stencil/README.md) · [E10-C8-V · What the values encode](values/README.md) · [E10-C8-P · Phase dynamics](phase/README.md) · [E10-C8-D · Diamagnetic drift](diamagnetic/README.md) · [E10-C8-T · Theory](theory/README.md) · [E10-C8-I · Identification](identification/README.md) · [E10-C8-R · 220-run replication](replication/README.md) · [E10-C8-B · Boundary control](boundary/README.md) · [E10-C8-X0 · Kinetic inputs](x0/README.md) · [E10-C8-X1 · Signed response test](x1/README.md)

**The frozen XL uses potential differences to move density fluctuations in the direction of electric drift. It also distinguishes electron–ion density imbalance from a common density change, and uses older observations to correct the next step.** These are measured properties of this network. They are consistent with a reduced model with memory, not proof that the nine fields close the gyrokinetic equations.

**[Pressure-rule replication](replication/README.md).** Adding half the electron pressure drift to mean E×B reduced density phase error in all 212 non-calibration simulations on the whole grid. The gain comes from closed surfaces. Outside, ½ is too large; a smaller coefficient (0.2) led the descriptive sweep. For changes in rotation inside, the signed ion proxy beats the electron proxy in 193/212. [Theory](theory/README.md) · [Identification](identification/README.md) · [Figure](replication/replication.png).

**[Controlled pressure response](x1/README.md).** The [half-period boundary change](boundary/README.md) weakened the half-electron rule, especially at mode 5. With the original connection, we evolved [eight kinetic inputs](x0/README.md) with ±5% electron or ion pressure-gradient changes. At +2 µs, predicting no separation between opposite perturbations beat the corresponding pressure rule in all four pairs. The electron response passed the pooled direction test on both shapes, but its projection was just 3.5–3.8% of the prediction. [Figure](x1/response.png).

**[C8 paused · X2 partial results](x2/README.md).** The pressure correction never improved the same interval on both shapes through +14 µs. We stopped before the late test. The scan supports a statistical predictor of established turbulence, not a causal pressure law. The training data lack paired interventions from identical turbulent states.

[Weight matrices](weights.png) · [Interventions](mechanism.png) · [Aggregate measurements](summary.json) · [Probe plan](PLAN.md) · [Code](../../../e10/c8.py) · [Reproduction](#reproduction)

**Which model?** [XL C8 B8, startup reweighted](https://github.com/spolu/tokamak/tree/e90827bc363e95dc290902b6c59c458b1f17794e/results/E5/startup/c8), 3.2M examples, 400,000 AdamW updates, seed 17. This is not the earlier four-frame B8 fit. The objective was per-field relative L2. Reweighting changed the **sampling**: after choosing a run, draw from all targets 85% of the time, the first 100 targets 10%, and the first 20 targets 5%. The physics diagnostics below were not loss terms.

**Why look inside this one?** From frame zero, it sustained at least half the archived outward separatrix turbulent particle flux in 16/16 cases at 800–998 µs. Only 11/16 still did so at the end. No cold trajectory passed the whole-grid physical checks. The [training comparison](https://github.com/spolu/tokamak/tree/e90827bc363e95dc290902b6c59c458b1f17794e/results/E5/startup) also found a weak ion-temperature response to heating. A convincing short-step mechanism need not give reliable long-run physics.

**[Follow-up: inside all 34 temporal heads of blocks 2 and 3](heads/README.md).** One head had the largest effect on seven of nine fields. Removing its density-change directions hurt electron density forecasts more than typical equal-size control edits in all 12 follow-up cases. Evidence for reconstructing hidden third moments was weaker and depended on geometry. [Head map](heads/heads.png) · [Readout plots](heads/signals.png)

## What the simulator skips

Gkeyll advances electron and ion distributions in three spatial and two velocity coordinates. Velocity integrals give moments; the field solve couples charge to electrostatic potential. Different velocity distributions can share the same observed moments but evolve differently.

FAFT instead learns a **2 µs map** from the last eight observed states (14 µs from oldest to newest), geometry and controls to one new state. Each state holds four moments per species plus potential. There is no velocity grid, kinetic substepping or explicit field solve in the network. Six blocks mix radial and parallel locations, binormal Fourier coefficients and past observations. In free runs the prediction replaces the oldest frame. Recent changes can carry information absent from any single snapshot. They cannot in general identify the missing distribution uniquely.

![Weight interventions, signed density response to a potential perturbation, and effects of shortening or disrupting history](mechanism.png)

## 1. The input weights separate two kinds of density change

A patch has 72 standardized inputs: nine fields × eight cells. We decomposed the encoder’s **544 × 72** weight matrix into singular directions. For each of its four strongest input directions, we measured how much of its squared length lies in simple patch patterns, then averaged the four shares.

| Input patterns, constant along the two parallel cells | Projection share |
|---|---:|
| Ion minus electron density, standardized separately | **53.72%** |
| Potential | **41.24%** |
| Ion plus electron density, standardized separately | 0.86% |
| Everything else | 4.18% |

Each named row spans four orthonormal patterns: patch mean, radial difference, binormal difference and a mixed checkerboard. Together the first two rows occupy only **8 of 72 coordinates**, yet account for **94.96%** of the leading four directions. The choice of patterns followed inspection of the weights. Those four directions carry **26.68% of the encoder’s squared weight norm**. This is not 95% of the model, information or forecast accuracy. The two species have different scales, so the first row is a charge-like direction, not exactly physical charge.

At the other end, **96.22%** of the top four output directions of the linear decoder lies in electron M1, the parallel particle flux moment. This is a geometric property of the readout, not a fraction of loss, physical energy or realized output variance.

![Per-field patch gains and projection of the leading four encoder and decoder directions](weights.png)

**Does the distinction survive the nonlinear network?** On the latest frame, let D be half the physical density difference nᵢ − nₑ with its binormal mean removed. Compare two edits: add 0.1D to ions and subtract it from electrons, or add 0.1D to both. The first changes charge but not the density sum; the second changes the sum but not charge. The pointwise input changes have identical magnitudes. Use half the difference between positive and negative edits, leaving all other channels unchanged.

The next potential’s RMS response was **1.93× larger** for opposing changes, range **1.71–2.39×**, larger in **16/16** runs. At the middle origin a half-size probe gave a median ratio of 1.93×; doubling the perturbation doubled each potential response to within 0.07%. Electron M1 responded **2.33×** as strongly to the opposing edit at the original amplitude. These are sensitivities of the network, not predictions of a realizable kinetic perturbation.

## 2. A two-direction weight edit disrupts electric drift

Remove the encoder’s response to the pure radial and binormal potential differences only. If Q contains the two orthonormal patch directions, replace W by **W − WQQᵀ**. Keep the potential mean, mixed contrasts, all other weights, inputs and targets. This is a rank-two edit, not deletion of the entire potential field.

Across three histories per case, median standardized nine-field MSE rose **33.44×**. It rose in all 16 cases (5.28–71.72×). For electron density alone it rose **81.10×**. Such an edit could also harm a network simply by changing the size of its hidden activations.

**Matched control, added after the pilot.** At the middle origin only, subtract eight random rotations of the same encoded signal into directions orthogonal to its original span. Each edit moves **each patch** by the same norm as deletion but leaves the original signal in place. At this origin deletion gave **28.68×** the intact MSE versus **1.33×** for the typical rotation. Deletion was worse than every rotation in every case. The controls match displacement, not the norm of the resulting activation. [Control code](../../../e10/c8_control.py)

### Does the density response point in the physical direction?

Apply a smooth ±1.5 V peak change to potential only, identically in all eight frames. A radial half-wave should drive binormal motion; a periodic binormal wave should drive radial motion with the opposite sign. The [earlier E10 probe](../README.md) defines the transverse drift template. With the local geometry factors, its two components are

$$
(\Delta v^x,\Delta v^y)=\frac{b_z}{J B}(-\partial_y\Delta\phi,\partial_x\Delta\phi),\qquad
T=-2\,\mu\mathrm{s}\,\Delta\mathbf v\cdot\nabla\widehat n_e.
$$

Use the unperturbed **predicted** density, not the next Gkeyll field. Remove the binormal mean from both template and signed response R. Cosine measures direction; gain is ⟨R,T⟩/⟨T,T⟩. The same-axis control substitutes the density derivative along the imposed gradient instead of across it. Each entry below is a median across simulations. The edited model is compared with the same intact template.

| Region · imposed gradient | Intact cosine | Same-axis cosine | After weight edit | Intact gain | Latest-only gain |
|---|---:|---:|---:|---:|---:|
| Closed · radial | **0.912** | 0.124 | 0.508 | 0.824 | 1.163 |
| Closed · binormal | **0.686** | 0.103 | 0.495 | 0.208 | 0.232 |
| SOL · radial | **0.781** | 0.257 | 0.432 | 0.900 | 1.013 |
| SOL · binormal | **0.814** | 0.100 | 0.254 | 0.586 | 0.714 |

All four intact responses had positive projection in all 16 cases. **The direction is more convincing than the magnitude.** In particular, the projected radial displacement in the closed region was only 21% of the simple template. The latest-only column edits the potential of just the newest frame, keeping the seven earlier observations unchanged. This is not the one-frame model intervention below.

## 3. Eight frames act as memory

Give the same weights only the last 1, 2, 4 or 8 real observations. Shorten every causal attention sequence; do not zero-pad or retrain. All comparisons predict the identical next Gkeyll frame. Ratios divide each run’s mean error by its own intact error, then take the median. The MSE column instead averages over runs.

| Input | Mean MSE | Median ratio | Electron density | Electron M1 | Potential |
|---|---:|---:|---:|---:|---:|
| Eight frames | 0.002870 | 1.00× | 1.00× | 1.00× | 1.00× |
| Four frames | 0.004157 | 1.47× | 2.32× | 1.48× | 1.12× |
| Two frames | 0.005554 | 1.94× | 3.60× | 2.09× | 1.41× |
| Latest frame | 0.018866 | 5.63× | 12.67× | 7.08× | 2.65× |
| Copy latest frame | 0.152799 | 64.22× | 319.62× | 86.83× | 16.13× |

**All three truncations increased error in every run.** This does not show that a model trained specifically on four frames would lose 47%. It shows the trained C8 weights use information in the older half of this history.

**Where does memory enter?** Keep the sequence intact. In one block replace the latest query’s weighted sum by the current value in each of its 17 temporal heads, before their output projection. Other layers can still use history. Median MSE rose by **21%, 67%, 71%, 29%, 19%, 26%** in blocks 1–6 respectively. Each edit increased error in 16/16. Blocking all six at once reproduced the latest-frame-only computation within 2.94 × 10⁻⁷ standardized RMS. The effects are not additive.

A useful interpretation is a history-dependent correction to a spatial forecast. The strongest direct memory effects here are in blocks 2 and 3. The experiment does not distinguish velocity-space information from simpler cues like eddy motion, temporal smoothing or other correlations in the training data.

## 4. A field relation survives 100 autonomous steps

Gkeyll solves a polarization equation linking potential to gyrocenter charge ([Hoffmann et al., Eq. 2](https://arxiv.org/pdf/2605.01117v3#page=3)). FAFT predicts both quantities. Do its fields exhibit the same relationship without an explicit solve?

Compare the physical density difference nᵢ − nₑ with a parameter-free [finite-difference proxy](../../../e10/c8_polarization.py) for −∇·(εₚₒₗ ∇⊥φ)/e. Use the scan’s fixed polarization coefficient, the contravariant x,y metric and Jacobian, and face-centered differences on the cell averages. Center each quantity over y. The same stencil on Gkeyll measures how much of the relation this coarse diagnostic can see. The control rolls the proxy by six of 24 binormal cells. Increments compare consecutive frames, starting from the shared last observation.

| Cosine across cells and 100 frames · median over runs | Gkeyll | FAFT | FAFT shifted control |
|---|---:|---:|---:|
| Closed · levels | 0.675 | 0.684 | 0.033 |
| Closed · increments | 0.679 | 0.686 | 0.072 |
| SOL · levels | 0.902 | 0.910 | −0.112 |
| SOL · increments | 0.810 | 0.823 | 0.029 |

The relation also appears in **changes**, not only in the inherited initial state. But the proxy is not Gkeyll’s discontinuous Galerkin field operator. Its RMS relative to the measured density difference is only 0.49 in the closed region and 0.75 in the SOL on Gkeyll itself (0.52 and 0.78 on FAFT). A similar cosine does not imply an exact field solve or the right trajectory.

## What would distinguish a learned closure from a useful shortcut?

The strongest evidence is causal **inside the network**: specific potential differences and access to history matter. To test a physical explanation, compare Gkeyll restarts whose observed moments initially match but whose hidden distributions differ. Measure which later discrepancies become predictable as more consecutive observations become available. Separately test a self-consistent perturbation whose predicted early drift and timing are fixed before the solver run. The current off-manifold edits cannot settle those questions.

## Support and verification

- [Plan frozen before validation responses](https://github.com/spolu/tokamak/commit/c271a8d67385c4f3e190f6f77b111323f1313831). The weight inspection itself was exploratory. The equal-displacement rotation control was added afterward. No test cases, retraining or new solver work.
- Eight training pilot runs, one history each, then all 16 validation simulations, three fixed histories each: origin indices 49, 99 and 149 in each final 200-frame tail. The middle index is the warm origin. The [full scorecard](https://github.com/spolu/tokamak/tree/e90827bc363e95dc290902b6c59c458b1f17794e/results/E5/startup) spans 12,144 reset origins, not this 48-history diagnostic. The same two validation geometry groups have informed model development. One seed.
- Errors use all nine standardized fields and every grid cell. For the drift and polarization stencils use radial indices 1–11 and 12–34, all 24 binormal and 16 parallel cells. Pool inner products across a run's three probes before calculating its gain and cosine. No clipping, low-density masking or case exclusions. Polarization uses the 1,600 saved warm predictions, not cold trajectories.
- Checked the [deployment](https://github.com/spolu/tokamak/commit/5507d3e42705330446df91607d824f517169da50), immutable terminal ledger, selected checkpoint SHA-256, strict state restoration, train220 scales, validation markers, clocks, reference slices and warm payloads. The maximum first-step discrepancy versus the archived H100 replay was 7.65 × 10⁻⁷ standardized RMS across 16 runs. A CPU check of the first validation case at the warm origin reproduced the recorded MPS intervention statistics to within 1.4 × 10⁻⁵ relative array norm. A fresh local seed-17 initialization did not match the original initialization digest; no trained-minus-initial weight differences are used.

## Reproduction

Use the E1 environment from the repository root, an authenticated private input cache and a **new** private output directory. `ROOT` contains `h1/receipts`, `inputs` (pilot), `fig11` and `xls5/post` (terminal manifest, selection, training scales and warm forecasts). `WEIGHTS` is the [pinned checkpoint](PLAN.md). These commands neither provision compute nor access the network. CPU is supported in place of `mps`. The plot uses only the public summary.

```sh
umask 077
export PYTHONPATH="$PWD/e1:$PWD" OMP_NUM_THREADS=3
PY=e1/.venv/bin/python
mkdir "$OUT"
for group in pilot validation; do
  "$PY" -B -m e10.c8 "$ROOT" "$WEIGHTS" "$OUT/$group" --group "$group" --device mps
done
"$PY" -B -m e10.c8_control "$ROOT" "$WEIGHTS" "$OUT/control.json" --device mps
"$PY" -B -m e10.c8_polarization "$ROOT" "$OUT/field.json"
"$PY" -B -m e10.c8_report "$OUT" "$OUT/summary.json"
(cd e1 && uv run --locked --with matplotlib==3.11.2 python ../results/E10/c8/plot.py)
```

[Weight and intervention code](../../../e10/c8.py) · [Reduction](../../../e10/c8_report.py) · [Tests](../../../e10/test_c8.py) · [Earlier ion heat study](../xl/README.md) · [TCV scan](https://doi.org/10.5281/zenodo.20146930) · [Hoffmann et al.](https://doi.org/10.1088/1741-4326/ae4eff). Scientific review only.
