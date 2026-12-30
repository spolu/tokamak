# The corrected heating target changes the mode ranking, not the missing growth

**68/68 fluid probes completed at 1 MW per species.** At 96 binormal
cells on negative triangularity, mode 11 now retains **57%** of its
initial electron density amplitude, ahead of the long-wave control
(mode 2, 43%). On positive triangularity mode 7 retains **25%**, still
behind mode 2 (32%). None of the injected density waves finishes above
its initial amplitude by 14 µs.

![Mode responses at the deck target](deck.png)

## Within the corrected panel

Each number is the final / initial RMS amplitude in the injected mode,
not power. Each mode is a separate diagnostic simulation with an
inner-edge perturbation, not a spontaneous instability. Same κ = 1.7,
δ = −0.6 (NT) or +0.6 (PT). Bold rows mark the archived early peaks.

| Shape | k | 24 y cells | 48 | 96 | 96 / 24 | 24 with ¼ y penalty |
|---|---:|---:|---:|---:|---:|---:|
| NT | 2 | .3677 | .4165 | .4282 | 1.16× | .4148 |
| NT | 7 | .00729 | .0721 | .3074 | 42.1× | .1022 |
| **NT** | **11** | **.000360** | **.00591** | **.5676** | **1,579×** | **.0539** |
| PT | 2 | .2842 | .3151 | .3226 | 1.14× | .3114 |
| **PT** | **7** | **.00955** | **.0836** | **.2498** | **26.1×** | **.1136** |
| PT | 11 | .000679 | .00459 | .0769 | 113× | .0562 |

Quartering just the y penalty on the 24-cell grid gives 150× and 11.9×
more amplitude for the two matched modes. The much larger 96 / 24
ratio for NT mode 11 reflects severe attenuation on the coarse grid;
**1,579× is not a growth factor in time**. The strong dependence on grid
spacing rules out a claim of spatial convergence.

## What changing the target did

Compared with the [otherwise identical low-target probes](DAMPING.md)
at 96 cells, raising the target from 1/6 to 1 MW per species increased
NT mode 11 retention from .298 to .568 (1.90×) and PT mode 7 from .149
to .250 (1.67×). On the original 24-cell grid, the corresponding ratios
are **0.91× and 1.80×**. Power alone does not remove short-wave damping.
At 96 cells, NT mode 11 grew 57% **from 10 to 14 µs** after initially
decaying. PT mode 7 fell another 13% in that interval. None of these
finite-time responses establishes a growing eigenmode.

## Checks

* Zero failures in every setting. Both unseeded controls stayed below
  6.1 × 10⁻¹⁶ RMS. All 66 seeded measurements ended above 10⁻¹³ of
  reference density. Flow probes use initial normalized electron
  momentum, not density, as the denominator.
* Minimum sampled normalized density .00569 and temperature .08136
  (8.14 eV). Worst relative particle and energy defects below
  3.9 × 10⁻¹³ and 4.82 × 10⁻⁷. Cumulative absolute numerical energy
  redistribution reached 3.04% of initial energy.
* Net core heating in the fluid budget was 1 MW per species; no
  detectable limitation at the 0.4 µs sampling interval across all
  4,760 species-intervals. The source-temperature bounds are 10 and
  5,000 eV; the sealed case adds thermal power directly. This checks
  the fluid input, not equality to [kinetic deposition](POWER.md).
* All gains reproduced from the original mode samples. Repeated
  reductions and plots matched byte for byte. No autonomous 2 ms case
  was rerun or relabelled.

[Plan](DRIVE-POWER.md) · [all gains and budgets](deck/gain.csv) ·
[time samples](deck/response.csv) · [low-target gains](sector/gain.csv)
· [scoring](../../../../e1/gyrofluid/response.py) · [plot](response_plot.py).
Job `drive02`, revision `4ed6252`. [Hoffmann et al.](https://doi.org/10.1088/1741-4326/ae4eff)
· [dataset](https://doi.org/10.5281/zenodo.20146930).
