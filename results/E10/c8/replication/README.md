# E10-C8-R · The pressure correction replicates, but its size changes across the separatrix

**Adding half the signed electron pressure drift improved the next 2 µs of Gkeyll density motion in all 212 simulations outside calibration.** Compared with measured mean E×B alone, the whole-grid phase loss fell by a median **51.8%**. Compared with 1.25× E×B, it fell by **29.4%** (204/212 wins). Both comparisons held in **27/27 geometry groups**.

But **½ is too large on open field lines**. There it beat measured E×B in only 53/212 simulations. A coefficient of **0.2** led the descriptive sweep there and beat measured E×B in 212/212. That second number comes from examining the sweep, not an independent confirmation of 0.2.

[Plan](PLAN.md) · [Temporal extension](../identification/SPLIT.md) · [Methods and reproduction](METHOD.md) · [Decisions](summary.json) · [Figure](replication.png)

![Pressure correction by geometry, dependence on coefficient and radius, and electron versus ion predictions for changes](replication.png)

## What was replicated?

We started with a rotating signal inside [one FAFT temporal head](../phase/README.md). Eight pilot simulations suggested [a compact rule](../diamagnetic/README.md) for how far the pattern turns in the periodic binormal direction. Here we tested the rule **on Gkeyll density itself**. No neural forecast, new solver evolution or fitting on the replication cases.

$$v_{\rm phase}^y \approx E + \alpha S_e,\qquad E=\overline{v^y_{E\times B}},\qquad S_e=-\overline{\left(\frac{b_z}{JB}\right)}\frac{\partial_x\overline{p_{\perp e}}}{e\,\overline{n_e}}.$$

A bar denotes the average over the periodic coordinate. This predicts **pattern propagation**, not radial transport of electrons. We froze α=½, the two speed controls and the evaluation criteria before scoring. We applied them at 19 origins in each run, 4,180 origins in total. The primary panel contains 212 simulations across 27 (κ, |δ|) groups. The other eight formed the original calibration group. All 220 were FAFT training data, not sealed tests.

| Whole grid, +2 µs | Phase skill | Loss reduction from switching to ½ | Runs favoring ½ | Groups favoring ½ |
|---|---:|---:|---:|---:|
| Measured mean E×B | 63.6% | **51.8%** | **212/212** | **27/27** |
| 1.25 × E×B | 74.4% | **29.4%** | **204/212** | **27/27** |
| Pilot-fitted 1.490 × E×B | 75.1% | 31.4% | 192/212 | 27/27 |
| E×B − 0.685 × ion drift | 80.9% | 9.1% | 195/212 | 27/27 |
| E×B + ½ electron drift | **83.0%** | — | — | — |
| E×B + fixed spatial map | **83.2%** | **−4.9%** | 87/212 | 9/27 |

Skill is the reduction in amplitude-weighted spatial phase loss vs a stationary density pattern. The second column of percentages compares **paired losses**, not differences of median skills. A group wins if its median paired gain is positive. No confidence interval based on independent cells or frames. [All comparisons](phase.csv) · [Run-level losses](cases.csv) · [Group checks](groups.csv)

**A pressure-free correction remains competitive.** A fixed map of 144 offsets learned from the same eight pilots, added to current E×B, beat the half rule in 125/212 runs. The pressure rule is compact, but current pressure is not the only way to predict typical rotation. Neither model proves what FAFT computes.

The eight calibration pilots scored 85.0% for the half rule vs 64.5% for E, 7/8 wins. Across all 220 the result is 83.0% vs 63.6%, **219/220**, not a sweep of the full panel. Pilot `00220` lost by 3.0% against E. Among the 212, all eight losses against 1.25 E were at positive triangularity, seven at 0.1 MW. The worst was `00156` (+14.5% loss). Removing any one geometry group leaves 51.5–51.8% median gain vs E and 29.1–29.8% vs 1.25 E.

## Why the whole-grid number hides a regional failure

Closed surfaces occupy just one third of the radial grid but contribute a median **94.1% of the stationary phase loss** and **90.9% of the E-only loss**. The strong density signal inside dominates the whole-grid comparison. [Denominators and sample counts](support.csv)

| Region | E-only skill | ½ skill | ½ vs E: median loss reduction | Wins | Best α on fixed grid |
|---|---:|---:|---:|---:|---:|
| Closed surfaces | 64.8% | **85.6%** | **+58.4%** | 212/212 | 0.5 |
| Open lines (SOL) | **43.2%** | 41.3% | **−5.7%** | 53/212 | 0.2 |

- In the last closed patch, ½ reduced loss by 70.0% vs E (212/212); in the first open patch it **increased** loss by 9.8% (56/212 wins). At the outermost patch it lost to the spatial map in all 212. No boundary samples were removed. The radial grid does not resolve a discontinuity or establish a cause.
- In the SOL, α=0.2 reduced loss vs E by **11.6%**, range 2.8–23.5%. It also beat ½ in **208/212**. Its advantage vs E remained at common ages (212/212) but weakened at +4 µs (140/212). At +4 µs the SOL sweep favored 0.1.
- The 13-point [coefficient sweep](sweep.csv) minimizes the **mean** of per-run losses normalized to stationary. On the whole grid, 0.5 and 0.4 gave close mean skills (80.9% and 80.4%). Individual minima: 0.3 in 18, 0.4 in 71, 0.5 in 110, 0.6 in 13. Outside, 0.2 led in 149 runs; 0.5 led in none. The grid does not establish an exact coefficient.

## The reversal between typical motion and changes replicates

In [I](../identification/README.md) the signed ion rule predicted changes better than the electron rule inside the LCFS. We [specified a replication](../identification/SPLIT.md) before reading R outcomes. Compare the next 2 µs rotation at two times at the **same site and signed Fourier mode**. Subtracting the rotations cancels any fixed spatial phase offset. This comparison scores modes 1–5 individually, not the composite spatial phase above.

| Closed density | Lower-loss rule | Reduction vs the other rule | Wins | Group wins |
|---|---|---:|---:|---:|
| Single-origin rotation | ½ electron | **13.7%** | **197/212** | **27/27** |
| Change in rotation, all time pairs | −0.685 ion | **1.8%** | **193/212** | **27/27** |
| Change, similar E and large disagreement | −0.685 ion | 5.7% | 141/211 | 25/27 |
| Change, largest 20% disagreement | −0.685 ion | 5.2% | 183/212 | 27/27 |

**Both sides of the reversal passed.** The negative ion coefficient usually points the correction in the electron direction. These data identify predictive information, not a causal species. In the SOL the preference switches back: ½ electron beats the signed ion rule for changes in 185/212 runs. One case (`00116`) had no closed comparisons meeting both the E and disagreement conditions. It stays in the panel with zero matches, not a win. [Paired reductions](changes.csv) · [Counts and per-case sums](comparisons.csv)

The pressure-change effect itself also replicated. At similar E and a large electron correction change, ½ electron reduced remaining closed phase-difference loss by **11.88%** vs E in R (196/212; 48,505 site-pairs), compared with **11.89%** in I. Across all pairs the corresponding numbers are 3.91% and 3.93%. These are matched observational comparisons, not independent manipulations of pressure.

**A hybrid passed the closed-region threshold, but the gain is small.** Adding signed ion changes to an earlier electron background beats that background by 4.23% (187/212), and the current half-electron rule by just **0.61%** (126/212, 20/27 groups). Against the latter it loses 2.47% in the SOL and 0.05% on the whole grid (102/212 wins). The extra history does not justify replacing the simpler rule everywhere. [History check](history.csv)

## Geometry, power, wavelength and intensity

| Additional 212, whole grid | Runs | ½ skill | Gain vs E | Wins vs 1.25 E |
|---|---:|---:|---:|---:|
| 0.1 MW | 54 | 84.6% | 45.5% | 47/54 |
| 0.5 MW | 53 | 84.6% | 53.8% | 52/53 |
| 1 MW | 53 | 83.0% | 54.2% | 53/53 |
| 5 MW | 52 | 78.9% | 55.5% | 52/52 |

Across eight elongations, median skill ranged from 78.0% to 84.9%. At δ=−0.60 and +0.60 it was 83.5% and 74.1%. Improvement vs E was larger at +0.60 (61.5% vs 44.7%), where E alone was much less accurate. The sweep favored 0.4 or 0.5 in every elongation, signed triangularity and power stratum. These comparisons describe performance, not causal effects of shape.

- **Wavelength:** median ½ skill by mode 1–5 was 70.5%, 86.7%, 89.7%, 91.7%, 85.6%. It beat E in 212/212 at each of modes 1–4 and 200/212 at mode 5. The corresponding descriptive α minima were 0.5, 0.5, 0.6, 0.6 and 0.4. This is not a test of the warm-ion branch of [T](../theory/README.md).
- **Fluctuation intensity:** within each run, the nine quieter and ten stronger origins gave 81.3% and 83.6% median ½ skill, advantage vs 1.25 E of 28.5% and 31.4%. This split measures fluctuation strength, not the dominant instability.
- **Time:** at common ages within geometry groups, +2 µs skill was 82.9% and the gain vs 1.25 E was 30.4% (205/212). Early and late halves separately gave gains of 30.8% and 30.8%. At +4 µs the half rule still beat 1.25 E in 208/212, but its skill fell to 56.9%.

## What this establishes

A pressure-based description transfers across the scan. The pressure **level** and its **variation** carry different information. The closed–open difference, the strength of the static map and [theory’s failure to predict an exact half](../theory/README.md) argue against treating ½ as a universal law. The measurements do not identify a particular instability, prove physical closure, establish solver convergence or demonstrate reliable shaping optimization. A controlled change of electron and ion gradients at comparable electric drift and geometry would separate some of these explanations. **No such intervention was run.**

**Verification and resources.** Independent native profiles and direct Fourier synthesis reproduced 213,840 spatial loss sums and 24,416 supported modal sums within 1.15×10⁻¹³ relative. All mean-density denominators were positive. Signed nonpositive point samples were retained, including 39,044 ion densities and 287,065 ion perpendicular pressures across all 220 terminal origin sets; 1,549 ion pressure means were nonpositive. One [adjacent float32 diagnostic discrepancy](ROUNDING.md) required resuming acquisition; all native observations passed exact cut checks. The read-only transfer reserved **315.305 GB** including retries, about **€3.15** before tax if all bytes are billed at €0.01/GB, not an invoice. No new hosts, cloud writes, training, raw archive or kinetic downloads, solver runs or sealed cases.

[Independent checks](verification.json) · [Public verification script](verify.py) · [Methods](METHOD.md) · [Hoffmann et al., TCV scan](https://doi.org/10.1088/1741-4326/ae4eff)
