# M · Physics-informed neural models for MAST

**[C2/D2 complete · 14 December 2026](artifacts/m/CD2-final-results.md).** D2.2 had the lowest mean error (0.41003), 1.72% below matched M-1D on average, with three seed wins. The best Fourier variant, C2.3, scored 0.41061. Early magnetic prediction helped D on two seeds. Explicit surface connections, thermodynamics, shell balance and conduction did not consistently improve the forecast.

All 36 fits and 240 paired intervals verified. Four H100s released after 34.68 aggregate hours. [Scores](artifacts/m/CD2-scores.json) · [Reconstruction](artifacts/m/CD2-reconstruction.json) · [Paper](report/mast-forecasting.pdf#page=4). No expansion or official test evaluation.

Focus on **D2** (temporal and spatial attention). Keep **C2** (temporal attention and Fourier mixing) as the matched control. Encode physical identities in the model, test approximate physics as soft biases, and leave the transport law learnable. **[Protocol frozen](artifacts/m/CD2-protocol.md).** All twelve arms passed the [training-only pilot](artifacts/m/CD2-smoke.json). [Three-seed amendment](artifacts/m/CD2-resume-timing.md) · 36 fits on four M nodes, seeds 17–19. The [original admission](artifacts/m/CD2-launch-status.md) was reduced at the user's request before any fit finished. The amendment preserved the 26-epoch ceiling and all completed epochs. No replay, D-only ablation or official test evaluation.

**[Conduction · seeds 17–19](artifacts/m/CD2-conduction-results.md).** C2.5 0.44896 vs D2.5 0.45238. Error rose 0.27% and 0.52% vs .4, respectively. Both intervals include zero. Conductive and residual flows are not separately identifiable.

**[Conservative shells · seeds 17–19](artifacts/m/CD2-shells-results.md).** C2.4 0.44776 vs D2.4 0.45004. The .4 decoder did not recover the .1 loss. D worsened on all seeds; C showed no clear change. Shells ran in about 34% of windows. Numerical balance does not validate the learned flows.

**[Thermodynamics · seeds 17–19](artifacts/m/CD2-thermo-results.md).** C2.1 0.44625 vs D2.1 0.44167. Error rose 8.68% and 7.29% vs .3, respectively. All seeds worsened, both on the 765 shots with verified SI density and on the 492 direct-fallback shots. The comparison tests the full decoder, not positivity alone.

**[Flux-surface context · seeds 17–19](artifacts/m/CD2-flux-results.md).** C2.3 0.41061 vs D2.3 0.41166. C won all three head-to-head comparisons, but each family improved on only one seed vs its own .2 baseline. Closed contours increased for both.

**[Magnetic geometry · seeds 17–19](artifacts/m/CD2-geometry-results.md).** D2.2 0.41003 vs C2.2 0.41155. D cut error by 0.68% vs scale and 1.72% vs M-1D. C showed no clear gain vs scale. Both improved magnetic gradients but closed fewer contours (63.4% each).

**[Scale · seeds 17–19](artifacts/m/CD2-scale-results.md).** C2.0 0.41125 vs M-1C 0.41355; D2.0 0.41284 vs M-1D 0.41721. Both scaled models beat their baselines on 2/3 seeds. C2.0 led by 0.39%; D2.0 improved contour closure from 68.0% to 77.8%. Scale alone, before physics interventions.

## C2 and D2: experiment design

### Scale first

| Component | D1 (M-1D) | D2.0 |
|---|---:|---:|
| Stored parameters | 843,312 | 3,030,864 |
| Transformer blocks | 4 | 6 |
| Width | 120 | 192 |
| Attention heads × head dimension | 5 × 24 | 6 × 32 |
| SwiGLU hidden width | 160 | 256 |
| History / forecast frames | 10 / 10 | 10 / 10 |

Keep pre-RMSNorm, Q/K normalization, separate temporal and radial RoPE, sigmoid mixer gates and bias-free projections. Each block mixes time causally at each radius, space at each time, then features pointwise. Predict all ten leads in parallel.

**C2.0** uses the same dimensions, except the spatial mixer uses six Fourier groups and 12 modes. With unchanged [M-1 heads](scripts/m_model.py), C2.0 has 3,030,480 stored parameters, including 36,864 inactive imaginary DC weights. D2.0 has 384 extra Q/K normalization scales. These counts exclude new physics modules. Recount and profile each variant; equal size does not mean equal cost.

### Target architecture

~~~text
Thomson history + trailing magnetic measurements
                      │
              Observation encoder
                      │
              Causal blocks 1–2 ─────► Predicted equilibrium at each prefix
                      │                  ψ, axis, signed span, closed boundary
                      │                              │
                      ▼                              ▼
                Blocks 3–6 ◄──────────── Flux coordinate, branch, confidence
                      │
                      ├───────────────► Recover evicted measurements
                      │
                      ▼
       Origin state + past-only actuator context
                      │
              Ten parallel lead queries
                      │
        ┌─────────────┴────────────────────┐
        ▼                                  ▼
  Particle and energy flows          Direct profile head
  + sources and edge terms           (baseline / fallback)
        │                                  │
  Conservative shell update                │
        └─────────────┬────────────────────┘
                      ▼
       Observation decoder → Tₑ, nₑ at 120 native radii
~~~

The diagram shows the full proposal. D2.0 and C2.0 retain the original direct decoder. Add each change separately so its effect can be measured.

### Experiment order

The suffix identifies the intervention, not the execution order. Each row builds on the previous paired row.

| Stage | Shared change to D2 and C2 | Question |
|---|---|---|
| D2.0 / C2.0 | Scale only; keep M-1 inputs, losses and decoder | Does capacity alone improve forecasts? |
| D2.2 / C2.2 | Constrain the predicted magnetic geometry | Do field, axis and boundary estimates improve? |
| D2.3 / C2.3 | Add predicted flux-surface context | Does magnetic connectivity help beyond radial distance? |
| D2.1 / C2.1 | Decode a positive thermodynamic state | Does coupling temperature and density improve native forecasts? |
| D2.4 / C2.4 | Replace direct changes with conservative shell updates where supported | Do balance constraints help across **all** windows, including fallback? |
| D2.5 / C2.5 | Add a conductive component and a signed residual | Does a diffusion prior improve on unrestricted flows? |

Test the **D2-specific attention bias** separately against D2.3 with the same geometry features and no logit bias. Do not mix this change into the paired C2/D2 comparison.

## Physical rules and how to encode them

### A. Thermodynamics — hard identities on the latent state

Predict electron density $n_e$ and electron thermal energy density $u_e$ jointly. Use scaled softplus outputs with small positive floors. On calibrated data, derive pressure and temperature rather than predicting four independent quantities:

$$
p_e = n_e k_B T_e = \frac{2}{3}u_e,
\qquad T_e[\mathrm{eV}] = \frac{2u_e}{3e\,n_e}.
$$

Here $T_e$ in the first identity is in kelvin; $e$ converts eV to joules in the second. Use SI density and energy density. Keep diagnostic noise and branch-specific residuals in the observation decoder. Do not clamp noisy labels or treat unverified density units as SI.

### B. Conservation — hard accounting, learned flows

Where predicted geometry and units support it, divide the confined plasma into 64 shells in $\rho=\sqrt{\psi_N}$. Compute positive volumes $V_i$ by integrating $2\pi R\,dR\,dZ$. Initialize electron count $N_i=n_{e,i}V_i$ and thermal energy $U_i=u_{e,i}V_i$ from the estimated origin state.

For each 5 ms interval predict outward particle and energy flow rates $\Gamma,Q$ at shell faces, and net source rates $S^N,S^E$ per shell:

$$
\begin{aligned}
N_i^{t+1} &= N_i^t + \Delta t\,(\Gamma_{i-1/2}^t-\Gamma_{i+1/2}^t+S_i^{N,t}),\\
U_i^{t+1} &= U_i^t + \Delta t\,(Q_{i-1/2}^t-Q_{i+1/2}^t+S_i^{E,t}).
\end{aligned}
$$

- Predict each internal face **once**. Its two contributions cancel exactly in the global balance. Set axis flow to zero and model outer-boundary exchange explicitly.
- Keep heating, fueling, exchange and losses distinct from internal redistribution. Limit outgoing transfers consistently on both sides of each face to preserve positive inventories; never repair a balance by clipping one shell after the update.
- Recover $n_e=N/V$ and $u_e=U/V$, then decode to native observations. Start with fixed origin volumes as a **50 ms approximation**, not a law. Moving shells require consistent moving-boundary and work terms.

**Local accounting does not require local transport.** The Transformer can use the entire plasma to predict each face flow. Unknown sources can mimic redistribution, so balance alone cannot identify physical heat flux. See the [energy audit](artifacts/next/05-energy-balance.md).

### C. Magnetic geometry — exact field construction, soft equilibrium constraints

Predict axis-referenced poloidal flux $\psi(R,Z)$ on the 65 × 65 grid, magnetic axis and signed axis-to-boundary span. Derive the axisymmetric poloidal field from one scalar:

$$
B_R=-\frac{1}{R}\partial_Z\psi,\qquad
B_Z=\frac{1}{R}\partial_R\psi.
$$

This enforces zero poloidal divergence in the continuum. Use compatible discrete derivatives and test the discrete identity. It does not reconstruct the toroidal field.

- Penalize nonzero flux and gradient at the predicted axis in the axis-referenced gauge. Encourage nested surfaces only in the supported confined region.
- Extract the outermost closed contour at the predicted span enclosing the predicted axis. Count failures. Never use a true boundary to pick a contour.
- D1 closed a contour on only **68.1%** of labeled origin–seed predictions. Use predicted geometry confidence, retain the native radial path, and fall back to the direct head on invalid geometry or unsupported units. Report coverage and fallback error. **True EFIT maps, convergence and label availability are supervision only**, never inputs, routing signals or selection criteria.

A later soft check could use the Grad–Shafranov residual $\Delta^*\psi+\mu_0R^2p'(\psi)+F(\psi)F'(\psi)$, with $F=RB_\phi$. Do not enforce it with electron pressure substituted for total pressure, unknown current profiles or unverified static equilibrium.

### D. Magnetic-surface-aware attention — a learnable spatial prior

Points far apart on the Thomson chord can lie on the same magnetic surface:

~~~text
Inboard      A ─── B ─── axis ─── C ─── D      Outboard
             └─────┼──────────────┼─────┘      A ↔ D
                   └──────────────┘            B ↔ C
~~~

After block 2, use each causal prefix's predicted flux to compute $\psi_N=(\psi-\psi_{\rm axis})/(\psi_{\rm edge}-\psi_{\rm axis})$ along the chord. For both models, supply blocks 3–6 with $\rho$, the inboard/outboard branch and a gated summary of nearby flux surfaces. Bypass unsupported points. Share a shell state but allow distinct observation residuals: the audit found [19.6% pressure disagreement between branches](artifacts/next/05-energy-balance.md).

For the D2-only ablation, add a bias to **spatial** attention logits before softmax:

$$
\ell_{ij}^{h}=\frac{q_i^h\cdot k_j^h}{\sqrt{d_h}}+b_h(R_i,R_j,\rho_i,\rho_j).
$$

| Heads | Bias | Purpose |
|---|---|---|
| 1–2 | $-\alpha_h(R_i-R_j)^2$ | Favor nearby physical positions |
| 3–4 | $-\beta_h(\rho_i-\rho_j)^2$ | Connect nearby surfaces, including opposite branches |
| 5–6 | Zero | Preserve unrestricted global attention |

Learn nonnegative strengths instead of imposing hard masks. Turn off the flux bias when either coordinate is unreliable. Do not force equal profiles on opposite branches.

### E. Transport regularity — a soft diffusion prior

For the optional transport stage, split the electron heat flux density into conductive and learned components:

$$
q_e=-n_e\chi_e\nabla(k_BT_e)+q_{\rm learned},
\qquad \chi_e=\operatorname{softplus}(f_\theta(x)).
$$

Integrate the normal component over the face to obtain a power, distinct from flux density. Allow signed residual energy transport and signed particle convection, including inward pinch. Regularize coefficients weakly across time and neighboring shells while preserving sharp gradients and transport barriers. Compare against unrestricted flows. A learned residual is **not** evidence of nonlocal transport.

### F. Temporal evolution — one trajectory, no forecast feedback

Keep attention causal in time, including the geometry and recovery heads. Missing diagnostics do not imply missing plasma: retain a latent state, validity masks and measurement ages. Predict ten interval rates in parallel, then accumulate their increments from one estimated initial state. No lead reads a future observation or a previous predicted profile. Test weak temporal regularization rather than forbidding fast transients.

### Assumptions to avoid

Do not require monotone radial temperature, strictly downhill heat flow, exclusively diffusive transport, identical inboard and outboard profiles, constant total electron energy, complete absorption of injected beam power or stationary equilibrium throughout the forecast.

## Evaluation and release gates

- **Inputs and training.** Keep ten Thomson frames (−45 to 0 ms), trailing 5 ms magnetic summaries, and only pre-cut actuator values and masks in the forecast head. Retain all windows. Keep the three M-1 objectives: $L=L_{\rm forecast}+0.25L_{\rm evicted}+0.25L_{\rm equilibrium}$. Freeze new penalties and fallback rules before scoring.
- **Checks before fitting.** Verify prefix causality, invariance to hidden values and masks, EFIT isolation, finite all-missing behavior and restart parity. Before shell fitting, test manufactured balances, shared-face cancellation, source and boundary signs, positivity and geometry failures. Profile timing, peak memory and checkpoint I/O before any new admission. The unused M-1 budget is not authorization.
- **Matched comparisons.** Use seeds 17–19 in every contrast, including the archived references. Report the two-seed scale preview separately. The five-seed decision rule does not apply; report intervals, seed spread and sign counts descriptively. Use identical windows, batch order, eviction panels, optimizer, selection rule and epoch ceiling. Compare scale-only models with their own M-1 predecessors. At each paired stage report D − C, each change from the prior stage and **(D − C) after − (D − C) before**. A negative interaction favors D. Report parameters, training time, throughput, memory and failures.
- **Forecasts.** Keep 5,641 training, 100 selection and 1,257 report shots. Select by clean profile NRMSE. Average seed errors within shot, then bootstrap paired whole shots 10,000 times. Report 95% intervals, seed SD and wins, lead and change errors, observed-origin and full-history subsets. Separate the 3,897 windows whose first target precedes the actuator cut; past-only does not guarantee real-time availability.
- **Heating and reconstruction.** Keep the 72 sustained starts separate from two isolated pulses. Report peak errors, misses, false alarms and timing on at least ten common detections across all compared seeds. Score evicted readings, field and gradient error, axis and boundary distances, closure failures and fallback coverage separately. No official test evaluation.

## M-1 · Decision

[All 20 past-only fits verified](artifacts/m/M-1-final-results.md) · [Scores](artifacts/m/M-1-scores.json) · [Reconstruction](artifacts/m/M-1-reconstruction.json) · [Reproduction and accounting](artifacts/m/README.md). All four H100s released; 8.446 aggregate hours used. A and B remain frozen references. Replay was deferred. The 2,004 test shots remain sealed.

### Comparisons fixed before fitting

M-1 required a paired 95% interval excluding zero and at least four of five seed wins in the same direction. D − C was +0.00102 [+0.00028, +0.00178] NRMSE. C had lower mean error; D won three seeds. **Unresolved, not equivalent.** B (GRU + Fourier) had the lowest mean, 0.41176. D had the lowest hidden Thomson errors and fewer missed heating arrivals than C.

### Auxiliary evaluation details (fixed before reconstruction scoring)

Use the [frozen scoring definitions](https://github.com/spolu/tokamak/blob/2c2ca71/M_EXPERIMENTS.md#auxiliary-evaluation-details-fixed-before-reconstruction-scoring). Score only deliberately hidden finite readings against last-retained and interpolation references. Compare clean magnetic outputs against training-mean and ridge references on all labeled origins. Report boundary distances only on common successes, alongside failures.

[Original M-1 protocol](https://github.com/spolu/tokamak/blob/2c2ca71/M_EXPERIMENTS.md) · [M-0 audit](artifacts/m/M-0-full-audit.md) · [Experiment register](NEXT_EXPERIMENTS.md) · [Paper](report/mast-forecasting.pdf)
