# E10 · What FAFT learned about opposing ion heat flows

**At the separatrix, a slow temperature profile and a fast turbulent particle flux describe most of the opposition between two ion heat contributions.** A coefficient extracted from FAFT’s weights gave **13.3%** error on Gkeyll data in new geometries. A simpler radial displacement model gave **9.2%**. The weight-derived coefficient did **not** predict net ion heat or beat persistence 20 µs ahead.

[**Joint E10 + E9 review (PDF)**](../report/TCV-ion-transport.pdf) · [Weight interventions](mechanism.png) · [Physical checks](law.png) · [Frozen transfer plan](PLAN.md) · [Reproduce](../../../e10/README.md#faft-xl-400k--ion-heat) · [Earlier Axial-T pilot](../README.md)

We used the original [FAFT zero-shift XL 400k](../../E2d/double/README.md), **not** the startup-trained model or the 1M run. One seed, 28,049,704 parameters, four observed frames. No new fits or solver simulations. We used eight training runs for discovery, then [froze the coefficients](https://github.com/spolu/tokamak/commit/25006ec19792f76945441076bf6a24fe9ca2b328) before measuring transfer on 16 validation simulations. These two validation geometry groups are familiar from model development, not blind tests. The locked test set stayed sealed.

## What the rule describes

[Hoffmann et al., Eqs. 12–13](https://arxiv.org/pdf/2605.01117v3#page=11) already found opposing contributions to the **radial conductive ion heat flux**. We ask how large they are and whether they can be estimated without the full temperature–flux covariance. The labels parallel and perpendicular refer to the temperatures, not the direction of transport. Let $a=T_{i,\parallel}$ and $b=T_{i,\perp}$ in eV. Let $\Gamma_i$ be the local ion particle flux from E×B and grad-B drifts and $e$ the elementary charge. With radial flux positive outward,

$$
A=\tfrac{e}{2}\operatorname{cov}(a,\Gamma_i),\qquad
B=e\operatorname{cov}(b,\Gamma_i),\qquad Q_i=A+B.
$$

In the validation data, $A$ averaged **+4.06** and $B$ **−5.42 kW/m²**. The net averaged **−1.35 kW/m²**. To separate the large opposition from the small residual, define

$$
P=\tfrac{2A-B}{3}=-\tfrac{e}{3}\operatorname{cov}(b-a,\Gamma_i).
$$

This is an identity: $A=P+Q_i/3$ and $B=-P+2Q_i/3$. The choice of P isolates the anisotropy contribution, which enters the two terms with equal magnitude and opposite signs. It is not a separate energy flux.

**The empirical claim** is that a different measurement approximates P. Let $D=\overline{b-a}$ and $G=\operatorname{cov}(n_i,v_E^x)$, the turbulent E×B **ion** particle flux. Unlike $\Gamma_i$, G excludes the mean-flow and grad-B contributions.

$$
\boxed{P \simeq 0.5691\, e\, D\, G}
$$

All averages and covariances use the same outboard midplane cell, binormal weights and time window. The relation replaces a covariance of temperature with flux by the product of a mean temperature difference and a turbulent particle flux. **It does not follow algebraically from the definition of P.** It also does not determine the sign of $Q_i$.

![Calibration on Gkeyll, same-block versus next-block error and the stale-profile check](law.png)

## 1 · How the weights suggested the coefficient

We probed the response of the **next predicted frame** to changes in the learned binormal Fourier maps. Each gate scales one block and bin along its update from seed-17 initialization. There are six blocks and seven bins on the patch grid. For each of four histories per pilot run, we differentiated P and $X=eDG$ with respect to the gates. We pooled the 36 nonzero-bin gates across histories within each run, then took the median of the eight run slopes:

$$
C_r = \frac{\sum_j (\partial_j X)(\partial_j P)}{\sum_j (\partial_j X)^2},\qquad C=\operatorname{median}_r C_r.
$$

**No Gkeyll heat label enters this slope.** We did inspect pilot physics and several probe families before choosing the rule. The transfer from a derivative to a finite physical relationship is a conjecture tested below, not guaranteed by the derivative.

| Directions in the model | Pilot slope | Validation slope | Validation cosine |
|---|---:|---:|---:|
| Nonzero Fourier bins | 0.569 | **0.533** | **0.921** |
| Same bins, E×B drift held fixed in both readouts | 0.571 | 0.534 | 0.880 |
| Zero bin (DC) | 0.351 | 0.328 | 0.966 |
| Temporal head gates | 0.499 | 0.482 | 0.825 |
| Nonzero bins, net heat instead of P | +0.070 | **−0.088** | **−0.133** |

Median within-run slope and cosine. All 16 validation nonzero-bin P slopes were positive (0.479–0.663). The corresponding median slope measured directly from the 20 µs Gkeyll blocks was **0.544** (0.458–0.663). The DC and nonzero slopes differ: there is no single response coefficient for every weight edit.

![Weight movement, squared sensitivity, matched rotations and single-head cuts](mechanism.png)

**Weight magnitude misleads.** The first nonzero bin changed most relative to initialization in all six blocks. Yet the first block's DC map, with the smallest relative change, accounted for **85.6%** of squared P sensitivity across the 42 gates on discovery and **87.2%** on validation. That fraction depends on the gate parameterization and hidden activation magnitudes. DC is the mean of a learned representation on 12 binormal patches, not an isolated physical zonal mode.

**A shared velocity explains part of the alignment.** We rotated each learned change by 16 signed output-channel permutations, preserving the norm of the change for *every* input to that map. The nonzero-bin P–X cosine was 0.921 versus 0.566–0.811 for the controls. Holding the forecast E×B drift fixed in both derivatives still gave **0.880** versus **0.370–0.716**. Through velocity alone, 0.977 was indistinguishable from rotations (0.972–0.985). The common drift is not evidence for a specialized circuit. The remaining alignment is more informative.

**One temporal head stands out.** Block 2, head 9 ranked first among 102 heads for P sensitivity on both panels. Replacing its newest write with its own current value changed P by 0.344 kW/m² RMS; the largest change from any of its 16 block peers was 0.093. The change followed X with slope **0.544**, cosine **0.982** and matching signs on 15/16 cases. P error against the true next frame rose from 0.476 to 0.618 kW/m² MAE (12/16 worse); full nine-field MSE rose only 2.3%. This is a route for the signal, not proof the head encodes a single physical variable. [Measurements](atlas.json)

## 2 · Test on unmodified Gkeyll trajectories

We split each final 400 µs into twenty non-overlapping 20 µs blocks. For each run, divide mean absolute error by mean absolute target P, then average the 16 ratios equally. The next-block column uses only the preceding 20 µs, never the target. Adjacent pairs share a block. Run-level scores, not 320 independent realizations, are the appropriate comparisons.

| Estimate for P, cell 12 | Same block (320) | Next block (304) |
|---|---:|---:|
| Frozen nonzero-bin rule | **13.3%** | 35.0% |
| Local gradient approximation | **9.2%** | 32.2% |
| Scalar ion temperature replacing D, separate coefficient | 18.0% | 38.4% |
| Full signed mean particle flux replacing G | 38.2% | 51.4% |
| DC coefficient replacing 0.5691 | 34.9% | 41.4% |
| Persist the preceding P | — | **32.0%** |

The local gradient approximation beat the weight-derived rule on 14/16 runs in the same block. For the weight rule, MAE was nearly identical on negative and positive triangularity (0.582 and 0.579 kW/m²). This tests a relationship within observed turbulence, not the ability to [sustain that turbulence from startup](../../E4b/README.md). Gradient MAE was 0.394 and 0.428 kW/m² in the two geometry groups, versus 0.692 and 0.469 for the weight rule. The weight rule beat scalar temperature in only 9/16 cases. Persistence beat the weight rule in 12/16 runs one block ahead. [Scores, including all controls and per-run errors](law.json)

**Not just a between-run trend.** Remove each run’s mean from both the estimate and target and compute one minus the squared error divided by target variation. The average within-run score was 0.82 for the weight rule and 0.91 for local gradients in the same block. Both scores were negative one block ahead. The means here are retrospective diagnostics, not predictor inputs.

**Where it fails.** Applying 0.5691 unchanged at the edge and outer SOL gave 222% and 200% error. Even at the separatrix, the independently frozen net-heat coefficient predicted the correct sign in just 69/320 blocks, and MAE was **2.08** versus **1.66 kW/m²** for predicting zero. In 320/320 validation blocks the parallel contribution was positive and perpendicular negative; a constant sign guess would get that right. The useful result is the **magnitude**, not the sign count.

An independent reduction from E0’s native moment cuts and stored drift stencils reproduced the separatrix comparisons. On the other 24 training simulations, not used to extract C, the same-block error was 16.4% and next-block error 37.4%. These runs were in the network’s training set. [Cross-check](crosscheck.json)

## 3 · A simpler physical interpretation

Suppose a common radial displacement moves both density and the temperature difference, so that their fluctuations approximately follow the ratio of their mean gradients. Keep the leading $\bar n_i\delta v_E^x$ term of the particle-flux fluctuation. This gives a **coefficient-free** approximation:

$$
\boxed{P \simeq -\frac{e}{3}\bar n_i\frac{\partial_x D}{\partial_x \bar n_i}\, G}.
$$

We used fixed radial cells 11 and 13 around cell 12. This is the gradient row above, specified before transfer. It is consistent with the two directional temperatures responding differently to the same displacement. It does not show that fluid elements conserve their anisotropy, or identify trapped particles as the cause. The gradient ratio can become singular in flat-density regions and performed poorly outside the separatrix.

**Post-hoc check: what has to be current?** Estimate the profile factor once from the first 200 µs (A). Use the same factor throughout the next ten 20 µs blocks (B). On these 160 validation blocks, the 10th, 50th and 90th percentiles of the instantaneous gradient coefficient $-\bar n_i D'/(3D\bar n_i')$ were 0.418, 0.494 and 0.623. The weight-derived 0.5691 lies inside this range, not at a universal constant.

| Gradient estimate | G from target block | G from previous 200 µs |
|---|---:|---:|
| Profile from target block | 9.5% | 28.9% |
| Profile from previous 200 µs | **8.6%** | 29.3% |

Holding the slowly varying profile fixed costs little here. Holding the turbulent flux fixed loses most of the skill. Using G alone times a constant calibrated on pilots gave 27.4%. In the exact decomposition of P on these blocks, the leading term averaged +4.668 kW/m², the mean-velocity term −0.027, the triple fluctuation +0.008 and grad-B −0.072, summing to +4.577. The triple fluctuation averaged **0.333 in absolute value**; cancellation in its mean does not make it negligible in each block. [Diagnostic](diagnosis.json)

**Try to break it.** At the newest frame and midplane ring, raise the perpendicular temperature by 1 eV and lower the parallel temperature by 2 eV, then reverse both edits. This keeps local density, flow and total ion thermal energy fixed. It changes D at cell 12 but not its centered input gradient. The measured odd P response had RMS **0.0056 kW/m²**, versus **0.0302** from applying the weight rule to the corresponding change in X. The observed response slope was **0.069**, not 0.569. Four matched binormal sign patterns gave 0.016–0.020 kW/m². A uniform change in anisotropy is not equivalent to changing how it fluctuates with the flow. This is a neural intervention, not a quasineutral kinetic restart.

## 4 · Can we use it without knowing the future?

We reused the [existing E3 warm forecasts](../../E3/free-runs.md) from the same checkpoint. Use only FAFT’s **predicted** G with an observed A profile. Each horizon has one comparison per run. Results are exploratory, not the pre-specified rolling-block benchmark. MAE in kW/m²:

| Source of P | First 20 µs | Full 200 µs |
|---|---:|---:|
| Repeat last equal-duration window | 1.879 | **0.750** |
| Repeat 200 µs A mean | 1.301 | **0.750** |
| Full FAFT fields | 1.278 | 1.118 |
| A temperature gap × FAFT G × 0.5691 e | **1.270** | 1.125 |
| A gradient factor × FAFT G | 1.520 | 1.303 |

The gap rule matched full FAFT closely in aggregate but beat it in only 7/16 cases at 20 µs. A 200 µs historical mean was almost as good there and better at 200 µs. This is not a demonstrated forecasting gain. The hybrid needs more observed history than FAFT and still uses the full network to produce G. [Paired errors](transfer.json)

**Next falsification:** vary the anisotropy gradient at fixed central gap, then the gap at fixed gradient, in matched kinetic restarts. Measure both P and net heat. Test the same probes on another seed and architecture. The most useful reduced-model target suggested here is **the turbulent particle flux**; the profile factor was comparatively stable. Neither rule yet closes the gyrokinetic system or establishes nonlocality.

[Probe details and commands](../../../e10/README.md#faft-xl-400k--ion-heat) · [Figures](plot.py) · [E10 protocol](../../../PROTOCOL.md#e10--extract-a-rule). Data: Hoffmann et al., [TCV Miller Geometry Parameter Scan](https://doi.org/10.5281/zenodo.20146930) · [Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff). Scientific review only; publication and co-authorship approval outstanding.
