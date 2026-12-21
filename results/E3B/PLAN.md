# E3B · Shaping trends

**Complete · validation only.** [Results](README.md) · [Edge fluctuations and validity](edge.png) · [Replay](../../e1/freerun/startup.py) · [Measurements](../../e1/freerun/startup_metrics.py) · [Checks](../../e1/tests/test_startup.py). Can FAFT develop the right shape-dependent profiles and transport from a smooth initial state, rather than preserve differences already visible in a turbulent input? [E3](../E3/shaping.md) tested continuation. E3B tests startup. It is separate from the [E3-2b kinetic restarts](../E3/paired-restarts.md) and does not change model selection.

## One model, three starts

Use the [frozen train32 FAFT zero-shift XL 1M checkpoint](../E2/checkpoints.json) (`faft-zero-xl-1m`), its training normalization and all 16 geometry-validation runs. No fine-tuning, new Gkeyll solves or test access. Let Gᵢ be a run’s archived `moment9` frame at nominal time 2i µs. Verify frame zero against the [input deck](https://github.com/gkeyllorg/gkyl-paper-inp/blob/bcb47342f9c05f0fdf09491f557de6f181ff9c73/2026_PRL_tcv_miller_scan/tcv_miller_scan_input.c#L1013-L1052): smooth Maxwellian profiles, zero prescribed parallel flow. Report differences between initial states, including residual fluctuations and potential. Do not silently replace the projected fields with analytic values.

| Start | Four inputs, oldest first | First prediction | Predictions through 1 ms |
|---|---|---:|---:|
| Cold | G₀, G₀, G₀, G₀ | 2 µs | 500 |
| Short bootstrap | G₀, G₁, G₂, G₃ | 8 µs | 497 |
| Longer bootstrap | G₄₇, G₄₈, G₄₉, G₅₀ | 102 µs | 450 |

Run **48 trajectories**, one per start and case. A repeated G₀ fills four history slots at time zero; it does not advance the clock. The model still needs that initial state. This is not generation from geometry alone. The comparison tests whether an unchanging history or missing early evolution matters. Cold and short starts deliberately fall outside the 32-frame training support rule (earliest eligible origin 62 µs). Do not pad training data or change E3 eligibility.

Use the same geometry, shaping controls and heating power for all starts of a case. Feed back only the predicted nine fields at 2 µs cadence. No added perturbations, future observations, resets, clipping or masking. Apply the [E3 numerical stop and validity rules](../E3/setup.md); preserve the offending frame and usable prefix. A stopped trajectory cannot receive a full-window score.

## Match simulation age

- Run to frame 500 (1 ms) and continue the **same** rollout to frame 1,000 (2 ms) or the last contiguous archived frame, whichever comes first. The different starts share an end time, not a step count. Retain native timestamps, revision switches and failures.
- **Primary comparison:** Gkeyll A = frames 300–399, Gkeyll B = 400–499 and model C = 400–499. Each is 100 frames (200 µs nominal). All 16 records support these windows. The κ = 1.2 archives change solver revision at frame 500, so end the statistical comparison at 499. Verify both windows are contiguous and revision-consistent. Report the frame-500 transition separately. Do not choose windows by forecast quality or apparent saturation.
- **Longer support:** report individual outcomes through the available endpoint. Only three validation runs reach frame 1,000 and none forms a complete opposite-sign pair there. Do not report a 2 ms shaping comparison from unpaired cases.
- **Startup:** compare time histories of mean profiles, fluctuation RMS and signed transport against the same Gkeyll run. Inspect the first 100 µs, turbulence growth around 200 µs and flow development around 250 µs. These are reference landmarks, not prescribed onset times. Flag delayed growth, decay to a quiet state, drift and unresolved saturation. Never count supplied frames as predictions.

### Diagnostic conventions

For the startup traces, average each frame over y using the E0 weights. Use the instantaneous binormal RMS about that frame’s mean, not the combined time/y RMS of the primary score. Plot radial transport and the mean binormal E×B drift in simulation coordinates. For the growth diagnostic, find the first two consecutive complete 20 µs bins with mean relative density RMS at least half the matched B level. Use fixed bins ending at 20, 40, …, 1,000 µs, no supplied frames. Compare Gkeyll on the same support. Flag a crossing at the first available bin as left-censored, a lag of at least two bins as delayed, and both final bins below threshold as quiet. These descriptive flags do not define physical onset or alter selection.

Flag sign contrasts when A and B disagree in sign, when |ΔB| is no larger than twice the quadrature sum of the two B block standard errors, or when either error is unresolved. Report drift separately. These are sensitivity checks, not tests of significance across independent shapes. Compare errors on common finite support only; report every failure and undefined baseline. Do not select or refit a checkpoint from E3B.

## Score profiles and shaping separately

Reproduce the [E3 radial diagnostics](../E3/shaping.md) at the outboard midplane. Average over binormal position and time within each window. Plot mean electron density and electron/ion temperature profiles, then the Figure 11 diagnostics: relative density RMS, normalized potential RMS, density skewness and signed turbulent E×B particle flux. Also report the skewness of the local fluctuation product δnₑ δvˣ, signed species particle fluxes, conductive heat fluxes and physical violations. Show all interior radial cells and report edge, separatrix and SOL separately. Preserve the block uncertainty, drift and sampling flags.

At each power (0.1, 0.5, 1, 5 MW) and fixed (κ, |δ|) = (1.2, 0.15) or (1.8, 0.60), compute **ΔF = F(+|δ|) − F(−|δ|)**. Compute each statistic before subtracting. This gives eight matched sign contrasts in two shape groups, not independent samples at every radius. It does not isolate elongation. Show both groups and each power; never substitute a different run for a failed member.

| Question | Comparison |
|---|---|
| Are the profiles right? | Per-run absolute C−B errors against A−B and repeating that start’s four inputs. |
| Is the shape response right? | Per-pair absolute ΔC−ΔB errors against ΔA−ΔB, the four-input contrast and a zero-contrast prediction. Report direction as well as magnitude. |
| How much Gkeyll startup is needed? | Compare all three starts on the same B. Use the existing late [warm-start results](../E3/shaping.md) only as context: they target different simulation ages. |

Report median and P90 errors by metric and radius, paired wins, support and sign agreement. A constant history has zero fluctuation power and undefined skewness; label it undefined, never zero. Flag signs that reverse between A and B or cannot be resolved from sampling uncertainty.

**Interpretation.** Look for stable turbulence, correct absolute profiles and resolved shaping contrasts that beat the available input-only and zero-contrast baselines with errors comparable to Gkeyll window variability in both groups. Report mixed outcomes per observable. Good mean profiles do not establish transport fidelity. If only a bootstrap works, report the shortest successful tested history, not a cold-start success. If variability obscures the effect, report it as inconclusive. Account for initialization and any solver bootstrap in [E8](../../PROTOCOL.md#e8--the-100-test); no speedup claim from simulated time alone.
