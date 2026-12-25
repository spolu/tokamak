# E5 · What changes before cold transport fails?

**Relative L2 shows a warning at equal simulation age.** In six lower-power runs, the median separatrix flux still reaches 84% of Gkeyll at 1.116 ms. But mean electron density is already 1.82× the reference and potential fluctuations are down to 43%. All six later predict weak inward transport. The comparison at equal age rules out archive duration as the *only* explanation for the early differences. It cannot tell us whether the shorter runs would eventually fail too.

**Scope.** Retrospective diagnosis of the [four completed XXL endpoints](../physics/README.md), 25 December 2026. Reused the archived 64 cold traces and 64 first warm predictions. No new inference, test runs, training changes or selection. D appears only as a mathematical loss applied to existing errors. [Analysis plan](PLAN.md) · [Code](analyze.py) · [Plots](plots.py)

## Compare equal simulation ages, not just archive ends

[![Cold relative L2 flux, density and fluctuations by simulation age](timing.png)](timing.png)

Compare κ = 1.2, |δ| = 0.15 (longer archives) with κ = 1.8, |δ| = 0.60 (shorter). Match the sign of δ and power (0.1, 0.5 or 1 MW), giving six pairs. At the last shared frame, **all six** longer-group cases have higher density ratios and lower potential fluctuation ratios than their shorter-group partners. The same holds at frame 499, immediately before the longer group’s solver revision changes. The model neither observes that change nor receives another true frame.

| Relative L2 · trailing 100 frames | Flux / Gkeyll | Mean density / Gkeyll | Potential RMS / Gkeyll | Density RMS / Gkeyll | ≥ half flux | Inward |
|---|---:|---:|---:|---:|---:|---:|
| Shorter group · 1.116 ms | 89.1% | 1.11× | 83.2% | 100.9% | 6/6 | 0/6 |
| Longer group · 0.998 ms | 74.9% | 1.54× | 47.7% | 113.6% | 5/6 | 0/6 |
| Longer group · 1.116 ms | 84.4% | 1.82× | 42.9% | 124.3% | 4/6 | 0/6 |
| Longer group · 1.400 ms | 20.4% | 5.51× | 22.9% | 73.5% | 2/6 | 3/6 |
| Longer group · 1.944 ms | −0.43% | 6.54× | 12.9% | 25.8% | 0/6 | 6/6 |

Entries are medians of separate case ratios, except the last two columns. At 1.116 ms, individual longer-group flux ratios still range from 17.5% to 138.2%. Four of six runs enter their last sustained deficit **after** the shortest archive ends. The six first deficient window ends span 0.976–1.638 ms, not one common instant. Both 5 MW cases in that same geometry group still exceed the half-flux threshold at 1.944 ms. Power, shape, reference revision and available duration are not independently controlled.

**The other losses fail differently.** On the same six longer cases at 1.944 ms, RMSE and MAE both give nearly zero median flux. RMSE predicts a median density ratio of 0.26×, MAE 6.38×. The MSE control gives 0.96× density and 1.26× flux. A common low flux need not imply the same underlying state.

### What the traces measure

[Windows](windows.csv) · [Timing and endpoint cross-checks](timing.csv). End frame × 2 µs gives nominal age. We compute each 100-frame window on exactly matched frames. Density and potential fluctuation RMS are the square roots of the time averages of squared instantaneous binormal RMS. Mean density is the time average of binormal means. Potential RMS is **not** radial velocity RMS. For timing, we take the ratio of window means of instantaneous binormal electron density–radial E×B velocity covariance. A sustained deficit requires at least 50 successive overlapping window ends below half the matching positive Gkeyll value through the last frame. The timing CSV gives the first **end frame** in this final streak; blank means no qualifying streak. The windows are not independent replicates.

The [official score](../physics/separatrix.csv) instead centers over both time and the binormal coordinate, retaining the covariance of binormal means over time. Do not mix the two. The two definitions agree on all final half-flux classifications, and on all relative L2 signs at frame 499 and the endpoints. MAE has seven final sign disagreements, and even changes half-flux classification for one case at frame 499. Use the official numbers for endpoint decisions.

## Which errors does each objective emphasize?

[![Output gradient shares on identical warm prediction errors](weights.png)](weights.png)

**D’s weighting resembles MSE on these examples.** Holding the MSE model’s first warm predictions fixed, electron M1 accounts for 66.62% of squared output gradient under MSE, 67.38% under D and 11.84% under relative L2. On each of the other three models’ predictions, D still assigns about 70% to electron M1. Dividing by target RMS does not cancel the high error magnitude of that field. This is a prediction about the derivative on fixed examples, **not** a forecast of D’s training or physics.

**A and C have similar averages but different case weights.** RMSE gives electron M1 almost exactly 11.11% in each case. With relative L2, that share ranges from 7.56% to 18.14%. Cellwise MAE spreads squared gradient almost uniformly across nonzero residual cells. The outer six radial cells receive 16.67% under MAE versus 0.41% under MSE. This does not establish that increased outer weighting causes the observed transport failures.

[Per-case shares](weights.csv). For each of 16 warm validation origins and four models, use the +2 µs prediction before feedback and the matching target, both in train220 units. Apply each objective to exactly the same residual. Sum squared derivatives with respect to the standardized outputs and normalize by the total within that example. Average shares across cases equally. For a single field, omitting the common factor 1/(9N), the derivatives are:

| Objective | Derivative for error e, field RMS error r, stabilized target RMS s |
|---|---|
| MSE | 2e |
| A · RMSE | e / √(r² + 10⁻¹²) |
| B · MAE | sign(e) |
| C · Relative L2 | e / (r s), zero at r = 0 |
| D · Weighted | 2e / s |

Here s = (‖target‖₂ + 10⁻⁶) / √N. The lowest density decile uses true electron density; the largest fluctuation decile uses absolute deviations from its binormal mean at each radius and parallel position. Both thresholds use quantiles within the true frame; include ties. These spatial subsets overlap and do not measure burst frequency. The derivatives do not include the network Jacobian, optimizer state, or actual sampled training histories.

**Verification.** Matched the split, publication digests, calibration scales, checkpoint links, clocks, case IDs and all 64 cached truth/forecast pairs. Reproduced the archived first-lead MSE for each field at every radius. Checked analytical derivatives against autograd. No extra GPU leases or raw archive transfers.
