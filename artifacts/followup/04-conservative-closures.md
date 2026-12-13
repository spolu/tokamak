# 04 · Can a conservative model distinguish local from distant transport?

**Result: the synthetic check passed. The MAST closure comparison is blocked by missing physical inputs.** We can distinguish the two prescribed laws under ideal conditions. That is not evidence that the measured MAST heat flux is nonlocal. No real-shot flux was assigned or fitted.

## What the real data support

I audited all 6,998 training and validation shots against the pinned TokaMark v1 metadata. The test split stayed sealed. The signal availability table covers 6,714 of these shots; the other 284 have unknown coverage in that table. Shot statistics cover all 6,998. Neither source guarantees valid samples during a particular 50 ms window.

| Requirement | Evidence | Missing for a real balance |
|---|---|---|
| Geometry | 6,904 shots have a finite equilibrium flux statistic and 6,890 a finite boundary-radius statistic. | Validated time-aligned diagnostic-to-flux mapping, shell volumes and changes in volume. |
| Particle inventory | 4,250 density stores say inverse cubic metres; 2,748 say `u * a`. Integrated gas is a count. | Resolve units and model ionization, fueling and recycling by shell. |
| Electron heating | 6,962 shots have a finite total beam-power statistic. | Absorbed power, deposition profile, electron fraction and delay. Injected power alone is insufficient. |
| Losses | Of the catalogued shots, 5,494 flag radiated power and 2,162 flag ion temperature. | Radiative loss distribution, electron–ion exchange and outer-boundary losses. |

These are metadata checks, not a claim that the underlying facility lacks these measurements. Fitting a free source in each shell would let source errors masquerade as transport. The correct decision under the plan was to stop the MAST comparison.

## Controlled experiment — manufactured data only

We simulated ten 5 ms steps on 64 fixed-volume shells. Each shell stores electron count and thermal energy. One shared flow per internal face enters its neighbors with opposite signs. The axis is closed; particle and heat injection and outer losses are prescribed. Both candidate laws have **four fitted coefficients**, two per inventory. Each multiplies the local gradient by a positive coefficient modulated by a bounded function of either adjacent cells or a mean over cells at least 12 cell spacings away.

The local generator uses constant diffusion coefficients (1, 2), with zero modulation. The distant generator uses the same coefficients with modulation (0.45, 0.65). For each of three seeds, 24 initial conditions and pulses were used to fit each candidate and 12 more were held out. Fits minimized rollout profile error only, not face-flow labels, with float64 L-BFGS and three starts selected by training loss. Diffusivities were bounded between 0 and 3.5 to avoid unstable trial steps. We scored flows against the known generator on the held-out rollouts.

| Generating law | Candidate | Scaled profile RMSE | Particle flow relative L2 | Energy flow relative L2 |
|---|---|---:|---:|---:|
| Local | Local | 8.0e−12 | 2.4e−9 | 4.6e−10 |
| Local | Distant | 2.2e−11 | 1.2e−8 | 7.3e−10 |
| Distant | Local | 0.00692 | 37.6% | 31.5% |
| Distant | Distant | 1.5e−11 | 6.2e−9 | 6.0e−10 |

Means over seeds 17–19. The profile RMSE pools temperature and density residuals scaled by 500 eV and 2 × 10¹⁹ m⁻³, respectively. It is not the MAST benchmark NRMSE. Flow errors divide the L2 norm of each flow residual by the corresponding true-flow norm.

**Interpretation.** Both candidates recovered constant diffusion. Only the distant candidate recovered the prescribed distant law; its fitted modulation averaged (0.45000001, 0.65000000). Even with small profile errors, the wrong law produced substantial flow errors. The experiment is deliberately favorable: noiseless full profiles, exact sources and a candidate family containing the true law. It checks the inference pipeline, not identifiability on real data.

All held-out states stayed positive, no limiter was needed, gradients were finite and the worst relative inventory-balance residual was 4.44 × 10⁻¹⁶. The four balance tests also passed, covering zero flux, shared-face gradients, open and closed inventories, limiter behavior and a transported pulse.

## Next decision

First reconstruct and validate a small set of matched equilibria and independently specified electron sources and losses. Check the balance against measurement uncertainty before training. Only then compare otherwise identical conservative closures and perturb those independent inputs to see if any advantage survives.

**Reproduce:** `uv run --locked python scripts/closure_check.py` and `uv run --locked pytest tests/test_balance.py -q`. Outputs: `04-readiness.json` and `04-manufactured.json` in `artifacts/followup/`. Data provenance: UKAEA FAIR-MAST / TokaMark v1, Rousseau et al., arXiv:2602.10132, benchmark revision `807b6be7`.
