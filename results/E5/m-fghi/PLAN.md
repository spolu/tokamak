# E5 · Four one-step losses on M222 · 1 January 2027

**Question.** Can a different one-frame loss improve warm physical stability, turbulence power or cold transport without sacrificing the short forecast? [Motivation](../m-overlap/physics/stability.md) · [Earlier proposals](../m-real/objectives.md)

Four independent fresh fits on one 8×H100 node. No combined treatments. No realizability term, gradient through an autoregressive rollout, extra seeds, forecast correction or sealed-test access.

| Fit | GPUs | Only training objective |
|---|---|---|
| A · `m222` | Historical, four ranks | Standardized MSE |
| F · `mf-f` | 0–1 | Per-example, per-field relative L2 |
| G · `mf-g` | 2–3 | Radially weighted MSE |
| H · `mf-h` | 4–5 | MSE + log temperature-variance discrepancy |
| I · `mf-i` | 6–7 | MSE + signed ion heat-flux discrepancy |

## Fixed controls

The [four-rank A](../m-patch/README.md) is not retrained. Match M222 (3,615,240 parameters; width 192, six FAFT-zero blocks, fixed 2×2×2 patches), C4, H1, B8, seed 17, identical initial weights and ordered draws. Each new fit uses contiguous physical batches of four per rank, not gradient accumulation. Rank count and reduction order differ from A. All four new fits use the same layout. Use train220 only for scales and draws. Keep frame 1 eligible, standardized zero padding before G₀, and the 85/10/5 sampler. Original AdamW schedule: 8,000 warmup updates, peak 0.0004242640687119285, cosine to 10%, weight decay .01, 400,000 updates / 3.2M targets maximum with the original E5 early stop.

BF16 autocast, FP32 parameters and losses, deterministic algorithms. Preflight checks the actual criterion against FP32, exact restart, a synchronized 100-update benchmark after eight warmups, GPU memory, measured time remaining and output scope. No production if the checks fail. No compiler, custom kernels, graphs or activation recomputation. [Panel](../../../e1/m_fghi.py) · [Objectives](../../../e1/forecast/fghi.py) · [Physical operators](../../../e1/forecast/fghi_physics.py)

## Losses

Write $z$ for the standardized target frame and $e=\hat z-z$. The reference loss $L_0$ averages $e^2$ over examples, fields and cells.

- **F.** Average $\|e_q\|_2/(\|z_q\|_2+10^{-6})$ over examples and fields. Each norm spans the whole 3D grid. No additional MSE.
- **G.** Average $w_{qx} e_q^2$ with $w_{qx}\propto 1/(\operatorname{Var}_{t,y,z}(z_q|x)+0.05^2)$, normalized to mean one over all nine fields × 36 radii. Use every training frame and retain global model input and output transforms.
- **H.** Add $\lambda_H$ times the mean squared difference of $\log(V+0.05\langle V\rangle_{train})$, where $V$ is the instantaneous binormal variance of electron or ion temperature. Average over examples, both species and 34 interior radii. Calculate the floor separately for each species and radius.
- **I.** Add $\lambda_I$ times the mean of $(\hat Q_i-Q_i)^2/(S_x^2+0.05^2 S_{global}^2)$. Here $Q_i=1.5e_{\rm J/eV}\operatorname{Cov}_y(T_i,\Gamma_i)$, with $\Gamma_i=n_i(v_{E\times B}+T_{\perp i}v_{\nabla B}^{\rm per\ eV})$. Keep the sign before differencing. $S_x$ and $S_{global}$ are training RMS instantaneous heat at each radius and pooled across radii. Each frame uses its own potential and moments.

H and I use Jacobian-weighted trapezoidal binormal averages at z=8, x=1…34 and the native E0 drift stencils. For density divisions in **both predicted and target training diagnostics only**, substitute $n/(n^2+\epsilon_{sx}^2)$ for $1/n$, with $\epsilon_{sx}$ equal to 5% of the training RMS density of that species at that radius. This is a regularized proxy, not a positivity guarantee. No masks or clipping. Evaluation uses the original unregularized physical estimators and density validity checks. Instantaneous spatial statistics cannot capture the time covariance of a 100-frame window.

## Freeze calibration before fitting

Use the same verified train220 cache. Compute radial population statistics across 181,003 frames in FP64. For variance and heat scales, use 32 rounded evenly spaced training targets from frame 1 through the last frame in each run, 7,040 frames in all. Never use validation data to choose coefficients.

For each auxiliary $L_j$ alone, measure $g_j$, the mean per-example L2 norm of its gradient **with respect to the standardized output**, not parameters. Use the same FP32 seed-17 initialization and first eight training batches (64 examples), with no optimizer updates. Set $\lambda_j=0.1g_0/g_j$ for H and I, then freeze. The 10% ratio applies only at calibration, not during subsequent optimization. An isolated process leaves both training and probe random streams unchanged. Record the calibration digest and actual coefficient with the probe and fit identities.

## Readout

Compare all ten pairs at shared exposure and report optimizer H100-hours separately. Fixed monitors every 10k updates; full validation every 50k (12,144 reset and 12,096 four-step origins across 16 runs). Score using unpenalized standardized MSE. Report best reset and actual terminal checkpoint separately.

For each terminal fit, run all 16 cold and 16 warm validation trajectories in FP32. Keep all failures and support gaps. Report grid and midplane validity, stable count, 21 power checks, warm eligibility, complete profiles, signed particle and heat flux, heating response and cold/warm edge, separatrix and SOL errors with available and matched counts. Common-age cold diagnostics remain separate. Compare F/G stability, H temperature fluctuation power and I signed ion heat errors without changing the gates. One seed per fit; no claim of independent replication.

Gkeyll TCV Miller scan, Hoffmann et al. [Dataset](https://doi.org/10.5281/zenodo.20146930) · [Paper](https://doi.org/10.1088/1741-4326/ae4eff). Large artifacts remain private.
