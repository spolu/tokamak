# E0 · Is the restart gap an electrostatic ω_H mode?

18 December 2026 · [Original experiment](draft/report.md) · [Clock audit](../../e0/noise_clock.py) · [Cold-electron calculation](../../e0/omega.py) · [Tests](../../tests/test_noise_clock.py)

**A fast electrostatic response is a strong candidate. Adaptive integration is a plausible contributor. Step count alone does not explain the gap.** The potential and current differences have the spatial signature expected for this mode, and the input deck effectively disables Gkeyll’s dedicated ω_H timestep constraint. We cannot tell from two endpoints whether the amplitude or phase converges with timestep. No new solver run was made.

**Consequence:** treat the original comparison as sensitivity of the *implemented restart*, not a measurement of hidden kinetic information alone. Keep the restart warnings. Do not remove the binormal mean, change the validation targets or subtract a noise floor from model loss.

![Frame 550 clock drift and RK3 amplification; restart shape overlap and archive projection](clock.png)

## 1. Equal step counts, different clocks

Run `00193`, frame 550. Same checkpoint time, executable, physical GPU and final timestamp. A is unchanged, B has a tiny parallel-velocity perturbation, and C changes a hidden velocity moment while matching all nine starting fields at float32 precision. The [driver](../../e0/noise_run.py) printed the first accepted step and every 25th, not every step or attempted stage.

| Branch | Accepted steps | Mean accepted Δt | Stage-2-only retries | Stage-3 retries | RHS calls |
|---|---:|---:|---:|---:|---:|
| A | 710 | 2.817 ns | 477 | 46 | 3,222 |
| B | 712 | 2.809 ns | 504 | 53 | 3,303 |
| C | 710 | 2.817 ns | 466 | 33 | 3,161 |

**None of the 29 logged A/C step sizes matched exactly.** Their RMS difference was 0.551 ns; the largest was 1.449 ns. Their accumulated times at the same sampled step index differed by up to 2.489 ns, versus 8.693 ns for A/B. The final times agree by construction. A/C stayed closer in cumulative time, but the two paths did not take the same steps.

The [pinned SSP-RK3 code](https://github.com/gkeyllorg/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/gyrokinetic/apps/gyrokinetic_update_ssp_rk3.c#L144-L237) restarts from stage 1 if a later stage needs a smaller step. A stage-3 retry increments **both** counters. Subtracting these from the printed stage-2 count gives the exclusive counts above. Across all nine logs, `3 × accepted + 2 × stage-2-only + 3 × stage-3` reproduces the forward-Euler call count exactly. A retry is not itself a numerical instability.

| Start | A / B / C steps | A/B MSE | A/C MSE | B/C MSE |
|---|---|---:|---:|---:|
| 25 | 836 / 835 / 834 | 0.000951 | 0.001620 | 0.004760 |
| 125 | 736 / 737 / 738 | 0.003073 | 0.002465 | 0.0000567 |
| 550 | 710 / 712 / 710 | 0.004319 | 0.00001735 | 0.004473 |

These are [train32-standardized](../E0/train32.md#existing-kinetic-restart-comparisons) nine-field errors. The original provisional **286×** A/B-to-A/C ratio at 550 becomes **249×** with the frozen scales. At 125, A/B and B/C both differ by **one step**, yet their MSEs differ **54×**. At 25, A and C even have the same number of RHS calls but different accepted counts. Neither perturbation size nor step count is a reliable ordering variable. The state determines the timestep and the timestep changes the state. These are three dependent triples, not an intervention on the clock.

## 2. Why ω_H is credible

Kinetic electrons accelerate rapidly along the field. A parallel current divergence changes charge density, and the electrostatic polarization solve changes φ in response. For small perpendicular wavenumber, weak polarization gives a large potential response. In the high-frequency, long-perpendicular-wavelength approximation,

\[
|\omega_H|\simeq \frac{|k_\parallel|v_{te}}{|k_\perp|\rho_s}\sqrt{n_e/n_{\rm pol}}.
\]

This is the high-frequency electrostatic limit of a shear Alfvén response. It can be a genuine solution of the electrostatic model yet have a poorly resolved numerical phase. Electromagnetic physics changes the dispersion. A binormal mean (`k_y = 0`) can still vary radially and along the field. It is not necessarily a constant offset or a zonal flow. See [Shi et al., Eqs. 7–8](https://arxiv.org/abs/1409.2520), [Francisquez et al., Eqs. 83–85](https://arxiv.org/abs/2009.06660) and [Mandell et al., Appendix C](https://arxiv.org/abs/1908.05653).

**Source check.** The [TCV input](https://github.com/gkeyllorg/gkyl-paper-inp/blob/bcb47342f9c05f0fdf09491f557de6f181ff9c73/2026_PRL_tcv_miller_scan/tcv_miller_scan_input.c#L559-L609) used to generate our bounded driver sets `cfl_frac_omegaH = 1.0e9` and `cfl_frac = 1.0`. In both pinned revisions the [default ω_H factor](https://github.com/gkeyllorg/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/gyrokinetic/apps/gyrokinetic.c#L172-L178) is 1.7. The [species timestep calculation](https://github.com/gkeyllorg/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/gyrokinetic/apps/gk_species.c#L40-L71) divides that factor by its estimated frequency and takes the minimum with the ordinary CFL timestep. **A larger factor loosens this constraint.** Other CFL controls and retries remain active. The solver’s [geometric estimate](https://github.com/gkeyllorg/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/gyrokinetic/apps/gyrokinetic.c#L580-L631) uses a nonzero minimum y wavenumber in 3D; it is not the `k_y = 0` calculation below. We verified the restart deck, not the original authors’ runtime binary or internal timestep sequence.

### Spatial test, independent of the endpoint perturbations

At each start we used the archived electron density averaged over y, the verified geometry and the [deck’s polarization weight](https://github.com/gkeyllorg/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/gyrokinetic/apps/gk_field_2x3x.c#L205-L219). We computed the highest-frequency spatial modes of a **simplified cold-electron problem**, without fitting A/B/C endpoints:

\[
\omega^2[\psi]=\frac{(e^2/m_e)\int J n_e (b^z\partial_z\psi)^2\,dx\,dz}
{[n_0(m_i+m_e)/B_{\rm ref}^2]\int J g^{xx}(\partial_x\psi)^2\,dx\,dz}.
\]

Here `n₀ = 2 × 10¹⁹ m⁻³`, `B_ref = 1.129 T`, and `bᶻ ≈ cmag / (J B)`. We used continuous bilinear elements on the 36 × 16 grid, cell-mean coefficients, zero potential on radial boundaries and at the two LCFS target corners, and periodic closed lines for the y mean. Open ends have a natural boundary in this proxy. Pinning them instead changes the leading frequency by less than 0.0004% and the overlaps below by less than 0.003 percentage point. Neither boundary implements the actual kinetic sheath. This is **not** the full Gkeyll Jacobian: it omits pressure, collisions, nonlinear advection, kinetic damping and the solver’s exact discrete operators.

The first two modes are close in frequency and separated from the third. We used their span, not the more favorable individual mode. The table shows the share of the y-mean potential difference’s **radial polarization energy** in that span, computed from the full native P1 slopes. It is not a fraction of total model error.

| Start | Three leading ω, 10⁶ rad/s | A/B | A/C | A/archive | A/B signed current–gradient cosine |
|---|---|---:|---:|---:|---:|
| 25 | 548 / 540 / 395 | 88.86% | 88.80% | 89.02% | +0.9997 |
| 125 | 507 / 503 / 367 | 88.83% | 88.86% | 88.42% | +0.9998 |
| 550 | 510 / 507 / 369 | 87.54% | 88.46% | 88.36% | −0.9732 |

The cosine compares the y mean of `Δj∥ = e(ΔM1_i − ΔM1_e)` with `n_e bᶻ ∂z Δφ` in cell space. The sign can change with phase. Absolute cosines are at least 0.973 across the nine A/B, A/C and A/archive contrasts. The frequency scale obtained by putting the measured 550 A/B potential difference into the quotient is 487 × 10⁶ rad/s. A separate corner-based gradient integration reproduced the modal calculation. This is strong spatial evidence for a fast coupled response, not a temporal identification.

### Stability is not convergence

For an undamped oscillator, SSP-RK3 has `R(iu) = 1 + iu − u²/2 − iu³/6`, so `|R|² = 1 + u⁴(u² − 3)/36`, with `u = ω Δt`. The imaginary-axis stability boundary is √3. At 550 the leading proxy frequency gives a **12.31 ns period** and **3.39 ns boundary**. At the mean accepted A step, `u = 1.44`, below √3. Among the 29 logged A steps, `u` spans 0.98–1.91; **one** exceeds √3, versus three in B and five in C. C has more such samples than B yet ends much closer to A. These are sparse samples and an approximate frequency, not detected solver instabilities.

The output cadence of 2 µs spans about 162 proxy periods. It cannot resolve their phase. Even a stable fixed step can erase the signal: over this interval, an isolated oscillator at that frequency would retain about **0.8%, 52% and 92%** of its amplitude at 2,048, 4,096 and 8,192 uniform RK3 steps respectively. Those are illustrative amplification factors, **not** predictions of Gkeyll’s nonlinear amplitudes. A gap shrinking at one fixed step would not prove convergence.

## 3. Does this matter outside the restarts?

We froze the frame-550 proxy pair and projected ordinary archive increments from the same training run onto their potential shapes and associated `n_e bᶻ ∂z ψ` current shapes. We used cell means and the E1 uniform cell norm here, not the gradient norm above. Excluding the three selected increments leaves 634 eligible transitions. This is an exploratory within-run check, not independent validation.

| Field | Mean-y share of full increment MSE | Two-mode share within mean | Two-mode share of full MSE |
|---|---:|---:|---:|
| φ | 39.66% | 84.09% | **33.35%** |
| Electron M1 | 2.01% | 71.76% | **1.44%** |

The pattern is visible in the original archive, particularly in φ. Projection measures resemblance, **not a numerical contamination fraction**. On the separate [16-run validation panel](../E0/m1.md), the *entire* binormal means of electron M1 and φ together account for only **2.07% of nine-field persistence loss**. This does not bound nonlinear coupling to other modes or the fraction of a trained model’s residual. It does rule out attributing the large direct electron M1 copy error to its y mean.

## 4. Implications for the operator experiments

1. **SOL weighting: yes.** Electron M1 contributes 78.50% of validation persistence loss. The 24 of 36 radial cells outside the LCFS contribute only **4.16% of total loss**, all fields combined. The outermost 12 cells contribute 0.077% of electron M1’s own loss. Global standardization weights cells equally, not regions equally in realized error. Preserve the baseline. Add inside/near-SOL/far-SOL error, signal RMS and signed transport by radius. Test a separate region-balanced objective with training-only scales and floors; do not divide by tiny local densities or retune on validation.
2. **Fourier boundaries: yes.** Only y wraps directly. Both radial species boundaries absorb and φ is fixed there. Along z, closed lines use [twist-and-shift](https://github.com/gkeyllorg/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/gyrokinetic/apps/gk_species.c#L837-L861); open lines terminate at sheaths. A bare 3D FFT mixer gives the wrong circular connectivity. Retain it as a clearly labelled control, not a faithful boundary model. Compare a y-only spectral mixer with nonwrapping radial mixing, geometry-dependent y shifts at closed-line z seams, and distinct open-line end features. Do not impose zero moment values just because φ is Dirichlet.
3. **Long deterministic MSE: a real risk, not a theorem about H=64.** With unresolved futures, the squared-error optimum is the conditional mean. H=64 spans 128 µs; equal lead weights can reward damping at long leads. The [H=1 result](../E1/h1.md) already shows electron M1 fluctuation correlation 0.849 with 84.5% RMS retained. [H=1 → H=4](../E1/h4.md) improved +8 µs MSE while retaining 81.7% RMS at +2 µs; direct H=4 retained 22.1% at that budget. That is not a controlled H=64 result. Preserve matched MSE comparisons, but gate advancement on lead-wise fluctuation power, correlation, spectral bands and signed transport. Compare short-lead MSE plus late-window statistics before making long pointwise MSE the sole objective.

## 5. Next discriminating experiment · not run

- **Repeat 550-A twice** on one physical GPU with the same executable, input bytes and settings. Record every attempted and accepted Δt, stage retries and limiting mechanism, plus the two mode amplitudes for φ and current at every accepted step. Equal A repeats test repeatability, not convergence.
- **Isolate timestep sensitivity at fixed initial state.** Replay saved schedules on A where admissible, including a different admissible schedule. Check actual accepted times, not just requested caps. If the solver shortens a step, flag a schedule mismatch rather than calling it fixed-step. Never bypass a safety limiter.
- **Hold the schedule common across A/B/C and refine it.** Start with a 64 ns probe (about five periods) at 1, 0.5 and 0.25 ns. Compare mode phase, amplitude, retry history and nonzero-y residuals at matched physical times. Then extend converging cases to the exact original +2 µs endpoint using integer subdivisions. A short probe cannot settle the full endpoint gap.
- If changing only the clock reproduces the separation, timing matters. If an A/C gap persists under refinement and exceeds A/A scatter, that supports sensitivity to hidden kinetic state in this solver. Either outcome can coexist with a fast physical mode. Keep 125-A and 550-A flagged throughout.

### Reproducibility

[Clock and endpoint checks](../../e0/noise_clock.py) · [Generalized eigenproblem](../../e0/omega.py) · [Figure](clock_figure.py) · [Tests](../../tests/test_noise_clock.py). The audit used all nine verified private output mirrors and the [verified 00193 export](../E0/exports.md). It checked native times, binary equality within each triple, input and output hashes and the exact six archive snapshots against `moment9`. No test data, new solver jobs or E1 changes.

```sh
uv run --locked python -m e0.noise_clock PRIVATE_ROOT geometry.npz _verified.json \
  --arrays PRIVATE_ARRAYS --indices PRIVATE_INDICES > PRIVATE_AUDIT.json
uv run --locked python results/E0-noise-floor/clock_figure.py PRIVATE_AUDIT.json
```

The private directories contain `inputs/plan.json`, `stage/native/`, `rtx/results/<start>-<branch>/`, `core.npy`, `extended.npy` and matching `core-index.json`, `extended-index.json`. Keep the detailed clocks and per-run receipts out of Git.

[Hoffmann et al. · source](https://doi.org/10.5281/zenodo.20146930) · [Simulation study](https://doi.org/10.1088/1741-4326/ae4eff) · [Use and co-authorship](../E0/README.md)
