# E5 · Eight M222 fits: forecasts, profiles and physics gates

[Two-page scorecard](TCV-M222.pdf) · [Single table, all usable cases](available.csv) · [Same-run table](matched.csv) · [28 pairwise comparisons](pairs.csv) · [Full site breakdown](site-errors.md)

**F gives the lowest forecast MSE. D gives the strongest warm stability and profile coverage. None passes the physics gate.** In particular, F cuts +8 µs MSE by 12.29% against A (14/16 wins) but more than doubles cold Separatrix Error. A and I are close at the cold separatrix. I does not improve the ion heat flux it was designed to target.

## Terminal comparison · 400k updates

Forecasts use all 16 validation simulations. Site errors below compare **the same runs across these eight fits** separately at each site. Lower errors are better. Counts after the site names show the shared sample sizes out of 16. The cold and warm columns refer to the same final 100 frames in each simulation.

| Fit | Reset MSE | +8 µs MSE | Cold edge · 16 | Cold sep. · 14 | Cold SOL · 12 | Warm edge · 16 | Warm sep. · 15 | Warm SOL · 16 | Stable /16 | Power /21 | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A · MSE, λ=0 | .004926 | .028712 | .5295 | .4718 | .6055 | .2180 | .2654 | .2522 | 0 | 15 | Fail |
| F · Relative L2 | **.004770** | **.025182** | .6597 | 1.1432 | .6656 | **.0982** | .2909 | .2907 | 0 | 15 | Fail |
| G · Radial MSE | .006619 | .032874 | 1.1145 | .7534 | .8709 | .1892 | .4034 | **.1824** | 0 | 17 | Fail |
| H · Temperature variance | .004936 | .028574 | .4976 | .5256 | .8836 | .2205 | .3727 | .6401 | 0 | — | Fail |
| I · Ion heat flux | .004924 | .028705 | .5467 | **.4646** | .5328 | .1824 | .2805 | .2982 | 0 | 16 | Fail |
| λ=0.1 | .004931 | .029111 | .5695 | .5528 | .8223 | .1787 | **.2432** | .4718 | 1 | 15 | Fail |
| λ=0.3 | .004935 | .028328 | .5190 | .8154 | .7423 | .1717 | .2828 | .3484 | 0 | 17 | Fail |
| D · λ=1 | .004931 | .028172 | **.4464** | .7306 | **.4698** | .1724 | .2549 | .2822 | **5** | **18** | Fail |

**Gate.** All beat persistence on reset MSE. Warm eligibility also requires 16/16 stable runs and 21/21 fluctuation-power tests. Stable requires numerical completion, grid and midplane limits on nonphysical moments, and defined density ratios. The 21 tests compare seven fluctuation powers at three sites against training tolerances. H lacks a usable warm density ratio on `00225`, so no power median has 16 cases. A dash is not zero. All 256 trajectories finished without a numerical stop; **0/16 cold grid passes for every fit**.

## Full available support

Parentheses mark fewer than 16 usable runs. Complete profiles require valid density at every interior radius, not just at the three scoring sites. The narrower shared intersection above changes the cold SOL comparison substantially.

| Fit | Cold edge | Cold Separatrix Error | Cold SOL | Warm edge | Warm Separatrix Error | Warm SOL | Complete profiles cold / warm |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | .5295 | .4770 | .6073 | .2180 | .2896 | .2522 | 14 / 14 |
| F | .6597 | 1.0875 | .5786 | .0982 | .2805 | .2907 | 11 / 16 |
| G | 1.1145 | .7424 | .7613 | .1892 | .3858 | .1824 | 2 / 15 |
| H | .4976 | .5516 | .8475 | .2205 | .3727 (15) | .6401 | 8 / 11 |
| I | .5467 | .4730 | .5735 (13) | .1824 | .2796 | .2982 | 9 / 9 |
| λ=0.1 | .5695 | .5931 | .8262 | .1787 | .2554 | .4718 | 16 / 11 |
| λ=0.3 | .5190 | .8154 (14) | .7288 (15) | .1717 | .2910 | .3484 | 10 / 13 |
| D | .4464 | .6936 | .6006 | .1724 | .2733 | .2822 | 16 / 16 |

- **F vs A.** The cold separatrix increase is .6105 on all 16 cases. Ion heat flux accounts for .4720 of the increase. In `00227` (κ=1.8, δ=−0.60, 5 MW), Gkeyll gives −1.52 kW/m², F −53.16 and A −0.49. Even excluding that case as a sensitivity check, F still trails A (.684 vs .487). The case remains in every primary result.
- **I vs A.** On all 16 cold separatrix cases, I wins 9/16, with a small .0040 reduction in total error. Mean absolute ion heat error rises from 1.69 to 1.81 kW/m². Only two fluxes Γ are within 20% of Gkeyll vs seven for A. I loses 61 of 544 cold radius-windows, compared with two for A.
- **G.** Lowest warm SOL error, yet its cold separatrix particle flux nearly vanishes: negative and less than 0.3% of reference magnitude on all 16 simulations. Only two cold profiles are complete.
- **Realizability.** D has the most warm stable cases, 13/16 warm Γ estimates within 20%, and 16 complete profiles in both windows. λ=0.1 has the smallest warm Separatrix Error, but only one stable case. λ=0.3 loses two cold separatrix measurements and has no stable warm cases. Neither weaker penalty reproduces D's stability.

[Forecast and gate table](forecasts.png) · [Available vs shared site errors](sites.png) · [Support by simulation](site-errors-by-run.csv) · [Validation history](progress.csv)

## How to read the comparison

All models use 2×2×2 non-overlapping patches, six FAFT-zero blocks, 3,615,240 parameters, C4 B8, seed 17, identical initial weights and 3.2M ordered training examples. F–I use two ranks; A and the realizability sweep use four. This changes floating-point reduction order. H and I add one auxiliary to MSE; λ denotes only the moment-realizability weight. All best reset checkpoints coincide with the terminal fit. One seed, four geometries × four powers; no sealed-test data.

Reset MSE is the next frame (+2 µs) from observed history. Future MSE is the fourth prediction (+8 µs) without resetting. Both use standardized nine-field errors, independent of training loss. The PDF also reports the mean over the four leads and the warm 100-step mean and +200 µs endpoint. Cold uses G₀ only; warm uses the four observations before the final 100 frames.

For each site, take absolute errors of nₑ, Tₑ, Tᵢ, turbulent Γ and conductive Qₑ and Qᵢ. Normalize each by its mean absolute Gkeyll value across all 16 cases at that site and window. Average the six terms, then runs. Errors are dimensionless, not percentages. Nonpositive density blocks all six estimates at the affected radius-window. Do not impute gaps. The common-age cold window at 800–998 µs is separate.

[Four losses](../m-fghi/README.md) · [Realizability weights](../m-real/README.md) · [All 30 fits](../scorecard/README.md) · [Comparison](compare.py) · [Report renderer](report.py)

Gkeyll TCV Miller scan, Hoffmann et al. [Dataset](https://doi.org/10.5281/zenodo.20146930) · [Paper](https://doi.org/10.1088/1741-4326/ae4eff). Only aggregate results are published; full radial profiles stay local.
