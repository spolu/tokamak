# E10-C8-X0 · Eight verified kinetic perturbations, no time evolution

**We can change either species’ mean perpendicular pressure gradient by ±5% at the same two turbulent states.** All eight native input files passed direct moment, energy, polynomial and byte checks. The largest relative change in the charge input to the field problem was **4.07 × 10⁻¹⁵** or less. We did **not** solve for a new potential, initialize a new plasma run or take any time steps.

[Plan](PLAN.md) · [Methods and reproduction](METHOD.md) · [Audit](audit.csv) · [Figure](x0.png) · [Preceding boundary test](../boundary/README.md)

![Verified input gradient changes and predicted, not observed, density-phase separations](x0.png)

## What changed?

We used the original kinetic checkpoints from the [matched Gkeyll pair](../../sep/phase/START.md) at frame 505, about 1.01 ms into each simulation. Both have κ=1.8 and 0.5 MW; δ=−0.60 (NT) or +0.60 (PT). The original parallel connection stays fixed. **E+ and E−** steepen or flatten the electron pressure profile while leaving ions byte-identical. **I+ and I−** do the reverse. All arms start from the original, never from another perturbation.

The target is the **radial gradient of binormally averaged perpendicular pressure**, not a 5% change in density, temperature or total pressure. It spans native cells x=4…7 (15–25 mm inside the last closed surface), z=2…13. At every targeted x,z the requested multiplier is 1.05 or 0.95. We move population between magnetic-moment bins at fixed spatial position and parallel velocity. The original source and field parameters do not change.

| State and altered species | Largest feasible gradient change with chosen construction | Applied | RMS change in target species drift per arm | Relative change in the 5D distribution |
|---|---:|---:|---:|---:|
| NT · electrons | 17.88% | ±5% | 219 m/s | 2.14% |
| NT · ions | 17.86% | ±5% | 168 m/s | 1.32% |
| PT · electrons | **9.07%** | ±5% | 336 m/s | 3.60% |
| PT · ions | 11.16% | ±5% | 224 m/s | 1.93% |

**Why not 10%?** The PT electron distribution ran out of safe redistribution capacity first. We took the next common amplitude on the [predeclared ladder](PLAN.md) rather than changing the region, relaxing positivity or treating the two shapes differently. A pure subcell slope edit could support only 1.84% in the limiting case. A pressure change identical at every y failed because some NT ion cells had no certified positive margin. [All 16 feasibility checks](capacity.csv)

## What stayed fixed?

Two integrations checked the original and changed distributions: the E0 reference calculation and the [pinned solver’s actual CPU kernels](https://github.com/gkeyllorg/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/gyrokinetic/ker/gyrokinetic_mom/gyrokinetic_mom_3x2v_ser_p1.c). All figures below are worst-case relative errors across both signs and shapes, rounded up.

| Check | Maximum |
|---|---:|
| Original moments vs simultaneous Gkeyll output | 6.90 × 10⁻¹⁵ |
| Gradient error relative to **requested change** | 2.55 × 10⁻¹⁴ |
| Density change | 3.55 × 10⁻¹⁶ |
| Parallel momentum change | 4.06 × 10⁻¹⁵ |
| Parallel second moment change | 3.53 × 10⁻¹⁶ |
| Charge input change relative to original charge norm | 4.07 × 10⁻¹⁵ |
| Per-z perpendicular energy inventory change | 6.26 × 10⁻¹⁷ |
| New nonpositive distribution cell means or pressure cell means | 0 |

Each original kinetic file contains 1,327,104 phase-space cells. Depending on the state and species, 729,136–919,179 of their DG polynomials dip below zero somewhere in the cell. This is **not** the number of negative plasma densities. We left every such polynomial unchanged, including all its coefficients. In the cells we did edit, the smallest retained fraction of the original polynomial minimum was 55.9%. No clipping or repair. The original states are not everywhere positive.

**Field caveat.** Redistribution leaves the charge input invariant analytically, but finite precision means the sums were not bitwise identical. The initial field calculation also includes projection, a perpendicular solve and the parallel boundary. No measured bound on the resulting potential or E×B difference follows from a relative charge norm alone. A native initialization check is required before evolution.

## What else moved?

The construction is species-specific, **not a pure change to one scalar variable**.

- To conserve energy in each z slice, the pressure change has compensating shoulders. The norm of the mean-gradient change outside the target radial cells is 1.09–1.21 times the norm of the requested interior signal. The change vanishes at x≥11. No distribution coefficients change in the SOL or at either parallel endpoint. [Radial accounting](radial.csv)
- The safer cells carry more of each ring's change. Binormal variation accounts for **15.6–31.6% of the norm** of the added pressure, not of its power or of the background pressure. The mean profile hits its target, but the pressure fluctuations are not held fixed.
- The mixed third moment M3⊥ changes by 0.72–1.60%. Pure parallel M3 stays fixed to roundoff. Thus a subsequent phase response could include higher-moment or nonlocal effects. These are perturbed turbulent states, not newly equilibrated solutions.

## What would the competing rules predict?

Hold electric drift fixed at the initial instant. The electron rule predicts a difference between E+ and E−, but **zero direct difference** between I+ and I−. The signed ion rule predicts the opposite. A purely static map predicts no direct response to either pair. This distinction is more useful than asking which rule fits the unperturbed profile.

| Pair | Rule being tested | Mode 3 | Mode 4 | Mode 5 |
|---|---|---:|---:|---:|
| NT · E+ minus E− | E + ½ Sₑ | −2.55° | −3.40° | −4.25° |
| NT · I+ minus I− | E − 0.6855 Sᵢ | −2.66° | −3.55° | −4.44° |
| PT · E+ minus E− | E + ½ Sₑ | −3.88° | −5.17° | −6.47° |
| PT · I+ minus I− | E − 0.6855 Sᵢ | −3.57° | −4.76° | −5.95° |

These are **conditional predictions**, not Gkeyll results: signed mean differences in Fourier phase over the first nominal 2 µs, with the initial corrections held constant. The negative ion multiplier matters: the two rules predict similar signs when their *own* species is edited. In the target patches, weighted RMS predictions range from 2.50° to 6.80°. Existing unchanged A repeats differ by 0.0029°–0.0291° on the same measurement. The predicted separations are 161–1,182 times the corresponding repeat gaps. That is a scale comparison, not a significance test, detection guarantee or plasma response. [Forecasts and repeat measurements](predictions.csv)

## Decision

**Input construction passed. Evolution has not been authorized or started.** The next gate is to load these files in the original Gkeyll configuration, stop at time zero and check density, potential, E×B, boundary traces and source state against the matched controls. Only then consider evolving the signed pairs. Keep mode 4 separate from 3 and 5 because [changing the connection](../boundary/README.md) affected their propagation differently. Preserve all radial shoulders in the analysis.

**Storage.** The eight compact overlays reconstruct the exact native MPI checkpoint bytes from the original immutable inputs. Private logical bundle `e10/c8-x0-01/`: 26 objects, 18,174,244 bytes including auxiliary geometry, receipts and checks. All read back and matched. Input reads reserved 2.055 GB, about €0.02 in data transfer at €0.01/GB before tax if all billed; excludes API and storage charges, not an invoice. No new hosts, full raw downloads, training, sealed cases or solver steps.

[Summary](summary.json) · [TCV ensemble](https://doi.org/10.5281/zenodo.20146930) · [Hoffmann et al.](https://doi.org/10.1088/1741-4326/ae4eff)
