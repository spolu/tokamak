# Does Deep XXL respond to heating power?

**Yes, but the first-step response has the wrong shape.** Starting from frame zero, Deep XXL produces 16% of Gkeyll’s ion kinetic-energy response from 0.1 to 1 MW and 175% from 1 to 5 MW. Both discrepancies occur in all four geometries, before feedback. Repeating startup examples is worth testing; a single gain on the power input would not explain both errors.

[![Fixed-history heating response at initialization and seven later origins](response.png)](response.png)

[Contrasts](contrasts.csv) · [Gkeyll starts](gkeyll.csv) · [XXL MSE](mse.csv) · [XXL relative L2](relative.csv) · [Deep XXL](deep.csv) · [Long-time thermal drift](../drift/README.md)

## Fixed histories, one step

For each of four validation geometries, take the observed **1 MW** state history ending at 0, 2, 4, 6, 50, 200, 700 or 900 µs. Hold the history and geometry fixed. Set the power control to 0.1, 0.5, 1 or 5 MW. Predict the next 2 µs once, without reusing the prediction. The first three origins use the actual startup policy: three, two or one empty slots after normalization. The other five use four observed frames. All three terminal checkpoints see the same inputs: **384 predictions** (3 × 4 × 8 × 4). One seed, no test-set access, no new solver runs.

At frame zero the archived power scan supplies a particularly useful comparison. Within each geometry, the four initial states are **identical after the models’ float32 normalization**. Density and both second moments also match exactly in the native exports. The small differences in raw parallel momentum and potential are below 2 × 10⁻¹³ training standard deviations. The input geometry arrays match exactly. Actual first Gkeyll output times are 2.0001–2.0044 µs. These are separate archived runs, not identical 5D kinetic restarts.

**Change in the first-step kinetic-energy increment, joules in the simulated sector**

| Power comparison | Gkeyll | XXL MSE | XXL relative L2 | Deep XXL | Deep / Gkeyll |
|---|---:|---:|---:|---:|---:|
| Ions · 0.1 → 0.5 MW | 0.511 | 0.038 | 0.033 | 0.064 | 13% |
| Ions · 0.1 → 1 MW | 0.982 | 0.087 | 0.077 | 0.159 | 16% |
| Ions · 1 → 5 MW | 0.536 | 0.500 | 0.418 | 0.940 | 175% |
| Electrons · 0.1 → 1 MW | 0.801 | 0.128 | 0.130 | 0.274 | 34% |
| Electrons · 1 → 5 MW | 1.330 | 0.691 | 0.675 | 1.506 | 113% |

Subtract low from high within each geometry, then average the four differences equally. Ratios divide these means. The Gkeyll ion response from 0.1 to 1 MW spans 0.941–1.024 J; Deep XXL gives 0.151–0.163 J. At 1 to 5 MW the ranges are 0.508–0.554 J and 0.823–1.002 J. The innermost three radial cells contribute 0.967 of the 0.982 J low-power Gkeyll contrast, versus 0.185 of 0.159 J for Deep XXL. Other cells can contribute with the opposite sign.

The readout is the signed change in the cell-volume sum of $m_s(M_{2\parallel,s}+M_{2\perp,s})/2$, using the geometry Jacobian, grid spacings and all 13,824 cells. This is a cell-mean kinetic-energy diagnostic, **not injected power**, conductive flux, thermal energy alone or an exact solver energy balance. Sources, losses and redistribution all affect it. No density division, clipping or masking enters this readout.

### Once observations contain turbulence

For the 1 minus 0.1 MW switch, Deep XXL’s mean ion response is 0.159 J at frame zero, 0.057 and 0.045 J at the next two origins, then **0.043–0.048 J** with four real frames. Both low- and high-power responses stay positive at every Deep XXL origin and geometry. The network uses the control; its sensitivity depends on the state and available history. The seven later origins have **no matched off-power Gkeyll target**. Comparing separate late Gkeyll runs would also change the histories. These measurements do not identify how much of the long-time drift comes from conditioning, feedback, missing kinetic state or source dynamics.

## Is startup data scarce?

[Draw census](exposure.csv) · [Reweighting dry run](remix.csv) · [Expected shares for other mixtures](proposals.csv)

There are **220 training runs on 56 geometries**, with 55 geometries represented at both 0.1 and 1 MW. G₁ is special: subsequent histories already contain the response to the original power. Repetition adds weight but no independent starts. Training is one-step on observed histories, not on model-generated cold rollouts.

| Deep XXL targets, inclusive | Distinct available | Actual draws | Actual share | 5% mixture draws | Mixture share |
|---|---:|---:|---:|---:|---:|
| G₁ only | 220 | 4,058 | 0.127% | 7,013 | 0.219% |
| G₁–G₃ · padded | 660 | 12,002 | 0.375% | 20,994 | 0.656% |
| G₁–G₅₀ · first 100 µs | 11,000 | 200,729 | 6.27% | 350,739 | 10.96% |
| G₅₁ onward | 169,783 | 2,999,271 | 93.73% | 2,849,261 | 89.04% |

The first three rows overlap. Deep XXL saw every padded target, median 18 times (range 6–38). The original sampler chooses a run uniformly and then a valid target uniformly within that run. It does not sample the concatenated corpus uniformly. The two six-block fits saw 6,008 padded draws out of 1.6M targets, median nine per padded target.

**Proposed first ablation, not a trained result.** Preserve run IDs, order, batch, optimizer steps and schedule. In each block of 80,000 draws, choose 4,000 positions without replacement using a separate fixed RNG. Replace only those target indices with uniform draws from 1–50 of the same run. This increases early exposure 1.75× at a 5% reduction in later exposure. Deep’s simulated stream still covers all 180,783 targets. At the six-block budget, distinct targets fall from 180,737 to 180,716. Restricting that same mixture to only G₁–G₃ would increase their expected weight 14.3×, a much larger intervention.

Compare both first-step power contrasts, matched-age temperatures, signed heat and particle transport, grid validity and late forecasts. Keep the validation protocol unchanged. If repeating the same starts does not help, test paired-power supervision at G₁ separately: at fixed shape, compare the predicted difference between powers with the observed first-step difference. Do not treat later unequal histories as matched counterfactuals.

## Checks and reproduction

- [Probe](probe.py) verifies the archived ledgers, terminal checkpoint SHA-256, full 1 MW input exports, split and train220 transforms. FP32 inference on Apple Metal; float64 reduction. The original 1 MW cold replay provides a derived-temperature cross-check at three sites. Of 72 comparisons, 68 meet the tight tolerance 0.01 eV + 0.02% of the reference. Four Deep XXL electron temperatures at outer cell 26 miss by 0.023–0.028 eV. Retained in [Deep checks](deep-checks.csv), [MSE checks](mse-checks.csv) and [relative L2 checks](relative-checks.csv). These ratios divide by a low density and do not enter the energy diagnostic. Nonpositive density counts remain in the probe tables.
- [Independent CPU check](cpu-check.csv): all 96 probes on geometry 00046 repeated in FP32 on CPU. Maximum absolute differences in integrated kinetic-energy changes are below 0.00005 J. The largest discrepancy in either ion power contrast is below 0.000006 J. `cpu-check.csv` gives maxima by model, not additional validation runs.
- [Reference](reference.py) uses the first two frames of each validation export. The 1 MW fields passed full-object checks. For the other powers, read only the required native prefixes of the existing E0 objects with pinned ETags, SHA metadata, range, size and layout checks. Verify their clocks, markers, geometry, initial profiles and first two three-site traces against authenticated records. These partial reads do not constitute a fresh whole-object rehash. Only fully verified 1 MW data enter a network.
- [Sampler](exposure.py) replayed seed 17 against authenticated train220 lengths, checking each 10k-update draw digest and per-run counts for both physical batches. The dry run uses a separate seed 20261226. It changes no training code or checkpoints.
- From this directory, `uv run --no-project build.py --dest OUT` rebuilds [the plot](response.png) and contrasts from public measurements. [Tests](../../../../e1/tests/test_deep_power.py). Private reproduction uses the E1 environment with the repository root on the Python path: `python -m results.E5.deep.power.probe --name NAME --root CAMPAIGN --path CHECKPOINT --inputs VERIFIED_VALIDATION --device mps --dest OUT` for `mse`, `relative` and `deep`. Use the reference and exposure module CLIs for the separate G₀/G₁ cuts and draw replay.

Data: A. C. D. Hoffmann et al., [TCV Miller Geometry Parameter Scan](https://doi.org/10.5281/zenodo.20146930) · [Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff). Scientific, non-commercial discussion material. Publication requires approval and co-authorship with Antoine C. D. Hoffmann.
