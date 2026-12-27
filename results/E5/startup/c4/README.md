# XL C4 · startup sampling restores cold particle flux in one geometry group

**All eight κ=1.2 cases went from near-zero turbulent particle flux at the separatrix to 86–113% of Gkeyll in the final 200 µs.** The effect did not generalize to κ=1.8. Neither model passed the physical screen, and matching particle flux did not recover ion heat transport.

[![Default and reweighted XL C4 signed flux ratios in each validation simulation](flux.png)](flux.png)

These are the two completed **four-frame** fits, before the eight-frame fits finish. Both reached 3.2M training targets and selected their last checkpoint. Each completed 16 cold and 16 warm validation rollouts with no numerical stop: 12,640 cold and 1,600 warm predictions per fit. No clipping, masking or test data. One seed per fit. The two groups differ in elongation, absolute triangularity and simulation duration. This does not isolate a causal shape effect.

## Cold starts: where did the flux go?

Cold predictions start with G₀ and three null slots, then use feedback only. Ratios divide the signed turbulent particle flux, cov(nₑ, vᵣ), by the positive Gkeyll value at cell 12 near the outboard separatrix. Half means ≥0.5× Gkeyll; it is not an accuracy threshold. The common age compares frames 400–499. The final window uses each run’s last 100 frames, not a common age.

| Separatrix diagnostic | Default | Startup |
|---|---:|---:|
| Common age: ≥half | 8/16 | 12/16 |
| Common age: median absolute flux error (10²⁰ m⁻² s⁻¹) | 9.21 | 1.76 |
| Final: ≥half | 4/16 | 9/15 measured, 1 missing |
| Final: inward | 9/16 | 3/15 measured, 1 missing |
| Final: within 20% of Gkeyll | 1/16 | 8/15 measured, 1 missing |
| Complete cold trajectory passes grid limits | 0/16 | 0/16 |
| Final window alone passes grid limits | 5/16 | 1/16 |

- **κ=1.2, δ=±0.15:** default ends below 0.23% of Gkeyll in absolute magnitude in every run. Startup restores outward flux for both signs and all four power levels. At 1 MW, `00046` and `00050` reach 96.8% and 106.1% respectively. All eight reweighted radial profiles are measurable, versus two with default sampling. Reweighted median radial errors are 17.6% for turbulent particle flux, 23.3% for ion temperature and **63.0% for ion heat flux**.
- **κ=1.8, δ=−0.60:** reweighted final flux reaches 39%, 54% and 48% at 0.5, 1 and 5 MW. In `00224` (0.1 MW), five nonpositive electron-density samples at cell 12 block the reweighted final estimate. It is missing, not zero. No 16-run median is reported for this separatrix window.
- **κ=1.8, δ=+0.60:** default gives 1.02–5.93× Gkeyll. Reweighting shifts the first three cases to weak inward transport and the 5 MW case to 41% of Gkeyll. Only one of the eight κ=1.8 reweighted cases has all 34 final radial cells measurable, versus six with default sampling.

At common age, the 16-run median radial particle-flux error is bounded by 94.3–235.0% for default (9 complete profiles) versus 18.2–24.5% for startup (12 complete). Each error is the sum of absolute differences across 34 interior cells divided by the sum of absolute reference values. Bounds allow every nonnegative completion of missing errors; they are not confidence intervals. Only 8 and 9 profiles remain complete at the end. No finite upper bound on the default final median is available.

## The heating response is still wrong

Mean separatrix ion-temperature change in eV, **1 minus 0.1 MW**, 800–998 µs. Each comparison holds the geometry fixed. These are separate archived simulations, not controlled kinetic restarts.

| κ | δ | Gkeyll | Default | Startup |
|---:|---:|---:|---:|---:|
| 1.2 | −0.15 | +47.2 | −0.4 | +20.4 |
| 1.2 | +0.15 | +57.9 | +10.4 | +31.2 |
| 1.8 | −0.60 | +49.6 | +244.7 | +22.4 |
| 1.8 | +0.60 | +82.8 | +91.0 | −16.0 |

Reweighting improves the magnitude in three shapes but underestimates the response in all four, reversing the sign in one. At κ=1.2 it recovers only 43–54% of the temperature response despite strong final particle flux. The default four-shape mean (+86.4 eV) hides a large overshoot. Reweighted mean +14.5 eV; Gkeyll +59.3 eV.

## Warm and physical checks

Warm rollouts use four observed frames immediately before the final 100 targets, then no resets. Both models retain at least half the separatrix flux in 16/16 runs. Median radial particle-flux error is 13.1% default and 13.5% startup; ion heat error is 37.7% and 37.9%. Default passes 21/21 power checks; startup passes 20/21, missing the outer-region ion-temperature RMS check. Both exceed the calibrated grid limit for nonpositive perpendicular electron temperature in all 16 warm runs. **Neither qualifies as a physically stable surrogate.**

## Evidence and scope

[Summary](summary.csv) · [Flux by run](separatrix.csv) · [Heating](heating.csv) · [Radial bounds](radial-summary.csv) · [Profile errors](profile-scores.csv) · [Ion-temperature hole](holes.csv) · [Warm screen](screen.csv) · [Power](power.csv) · [Grid violations](violations.csv) · [Cold validity](cold-validity.csv) · [Reducer](../interim.py) · [Forecast comparison](../README.md)

The interim analysis checks each completed fit’s own upload receipts, selected and replayed checkpoint, observed controls, per-case reports and diagnostic arrays. The final four-model audit, including independent warm-field corrections, follows the complete campaign. `age`, `tail` and `warm` refer to common cold, final cold and final warm windows. `base` and `boost` denote default and startup sampling. Blank values preserve missing support. Rebuild the figure from this directory’s CSV with `python -m results.E5.startup.interim --slots 4 --dest results/E5/startup/c4` in the E1 reporting environment.
