# E10 · Does negative triangularity separate particle and energy transport?

**[Full-poloidal follow-up](../surface/README.md):** the two longest modes still contribute after integration, but their share of the mean turbulent ion flux difference falls from 91% at this outboard sample to 52% on the first open shell of a smaller panel. [Matched-panel comparison](../surface/radial.png).

**Not systematically in these local measurements.** In 92 new matched pairs, not one had more outward ion particle flux and less outward ion thermal flux at the standard separatrix sample. Both signed fluxes were higher for negative triangularity in all 92. Adding electron thermal energy gave the proposed split in **10/92** pairs.

**The 92/92 count depends on where we measure.** Magnetic drift supplies most of both differences. Its radial projection reverses across the outboard midplane. In a separate check on the 12 pairs with both adjacent rings available, switching rings reversed **both** contrasts in 12/12 pairs over each run’s last 400 µs. A steeper ion temperature profile is not evidence that more particles escape while energy stays confined.

**The turbulent signal replicated.** At 5 MW, all 22 new pairs showed both a larger edge-to-separatrix ion temperature ratio and more outward turbulent ion particle flux in negative triangularity. The [triangularity scan](#does-the-effect-grow-steadily-with-triangularity) shows where this difference is most consistent.

[Plan before scoring](https://github.com/spolu/tokamak/commit/362ae11e2d25a77a685f9ea3641950a606a3c4a7) · [Adjacent-ring control specified after the primary result](PLAN.md) · [Methods and reproduction](../../../e10/CHANNELS.md) · [Earlier turbulent flux study](../alignment/README.md)

![Local ion particle and thermal flux contrasts, drift split, mirrored cells and power dependence](channels.png)

## What was compared?

NT means negative triangularity, PT positive. Pair differences are **NT minus PT**, reversing the earlier E10 sign convention. We matched elongation, absolute triangularity and power. Within each geometry group we averaged the same 400 µs of the same solver revision across all powers and both signs. The three Gkeyll samples lie near r/a = 0.9, 1.0 and 1.2, at outboard ring index 8. Positive flux points outward.

The [new E0 exports](../../E0/train220.md) gave 92 pairs from 24 geometry groups outside the previous study. Four additional simulations lacked a partner. The original 48 simulations give another 24 pairs from six groups. All 236 exports passed offline checks. The new panel is a replication of our earlier turbulent-flux analysis, not a blind test of the underlying published TCV scan. No sealed tests, model fits, restarts or new cloud resources.

The primary condition requires both NT and PT to have outward particle and thermal fluxes, with higher particle flux **and** lower thermal flux in NT in the same pair. We keep all pairs in the denominator, including inward measurements. Γ includes E×B and grad-B drifts as in the scan. F is the corresponding radial thermal energy diagnostic, not total energy loss.

| Separatrix, 400 µs | Pairs | Both ion channels higher in NT | More ions, less ion energy | More ions, less ion + electron energy |
|---|---:|---:|---:|---:|
| New | 92 | **92** | **0** | 10 |
| Original | 24 | 24 | 0 | 5 |
| Combined | 116 | 116 | 0 | 15 |

Both ion channels were outward in both shapes for 78/92 new pairs. All 78 still had higher values together in NT. The other 14 had one or both PT channels inward. Comparing separate halves gave the proposed split in 1/92 and 2/92 pairs. Using each run’s own last 400 or 200 µs gave 0/92 in either case. Changing from the native temperature diagnostic to ratios of cell-averaged moments also gave 0/92 on the primary window. The median paired changes were +4.83 × 10²⁰ m⁻² s⁻¹ and +16.55 kW/m². Omitting any one geometry group kept the mean changes in [+5.06, +5.51] and [+20.29, +22.22] respectively. Counts describe these runs, not independent trials. [All joint comparisons](joint.csv)

## Where the local contrast comes from

At each snapshot, split signed particle transport into turbulent E×B flux G, transport by the binormal mean flow, and grad-B drift. For the energy column apply the same split to thermal energy density $1.5 e n_i T_i$ instead of density. The first energy row is **not** the conductive heat flux.

| Separatrix component · 92 new pairs | Δ ion particles (10²⁰ m⁻² s⁻¹) | Δ ion thermal energy (kW/m²) |
|---|---:|---:|
| Turbulent E×B | +1.243 | +1.532 |
| Mean E×B | +0.824 | +3.911 |
| Magnetic-gradient drift | **+3.261** | **+16.052** |
| Full signed diagnostic | **+5.329** | **+21.495** |

Thus **61%** of the mean particle difference and **75%** of the mean thermal difference came from grad-B. This was largely *less inward* ion drift in NT (−0.753 vs −4.014 in particle units), not a new outward drift. For electrons the magnetic term has the opposite sign. Electron thermal flux was lower in NT in 68/92 cases, with mean change −6.00 kW/m². The sum of ion and electron thermal fluxes rose by 15.50 kW/m² on average. These local species fluxes need not balance at this position.

**Does the turbulent channel alone decouple?** NT had higher G and lower turbulent thermal transport in 30/92 cases. Including mean E×B flow reduced that count to 7/92. No version shows the proposed split in most cases. These are decompositions of the same observations, not simulations without magnetic drift. [Drift data](drifts.csv)

### Independent split: energy carried by particles versus conductive heat

For each species, use the same joint time and binormal average throughout:

$$F=\tfrac32 e\langle T\Gamma\rangle = \underbrace{\tfrac32 e\langle T\rangle\langle\Gamma\rangle}_{C\text{, convective}} + \underbrace{\tfrac32 e\operatorname{cov}(T,\Gamma)}_{Q\text{, conductive}}.$$

At the separatrix, NT and PT mean ion temperatures were 155 and 184 eV. The lower NT temperature offsets some of the larger particle flux, but not enough at this ring. Splitting ΔC exactly with midpoint weights gives the following differences:

| Species | From ΔΓ | From ΔT | ΔQ | ΔF (kW/m²) |
|---|---:|---:|---:|---:|
| Ions | +22.97 | −3.10 | +1.62 | **+21.49** |
| Electrons | −2.19 | −2.28 | −1.53 | **−6.00** |

Combined conductive heat barely changed in the mean (+0.10 kW/m²); the two species' changes nearly canceled. Ion conductive heat alone was inward on average in both shapes (NT −0.33, PT −1.95 kW/m²). It would be misleading to identify conductive heat with thermal power transported by particles. [Budgets](budget.csv)

## Why the sampled position matters

**Post-hoc sensitivity check.** The conventional z = 0 coordinate is a **cell edge** between indices 7 and 8. The fields are cell averages, not values evaluated exactly on that edge. We recomputed all drift terms from the same moment fields on the two adjacent rings for eight pilot and 16 validation simulations. In the 12 available pairs the grad-B geometric multiplier changes sign. No other outcome was used to choose the adjacent cell. Full fields were not cached for the 92 new pairs.

| Separatrix · 12 pairs | Mean ΔΓi | Mean ΔFi | ΔFi from grad-B | Both higher in NT | More ions, less ion energy |
|---|---:|---:|---:|---:|---:|
| Index 8, standard | +4.29 | +16.68 | +15.12 | 12/12 | 0/12 |
| Index 7, adjacent | −1.58 | −12.71 | −15.42 | 0/12 | 0/12 |
| Mean of the two | +1.35 | +1.99 | −0.15 | 7/12 | 4/12 |

These are each run's terminal 400 µs. Both signed differences were negative in 12/12 pairs at index 7. The **turbulent** ion particle contribution stayed higher on average in NT at both rings (+1.04 and +1.23). Restricting the two histories to overlapping simulation ages kept the full-flux reversal in 11/12 pairs; for the two-ring mean, ΔΓi was +0.91 and ΔFi −0.23, but only 1/12 pairs met the joint condition. Opposite signs of two averages do not establish separation in individual cases.

This test shows strong local position dependence, not that one ring is correct and the other wrong. Neither a single ring nor their arithmetic mean measures loss through the entire magnetic surface. [Ring values](mirror.csv) · [Paired checks](mirror-summary.csv)

## Heating power and radius

Both tables in this section use the 92 new pairs, matched ages and standard index 8. Flux differences use the same units as above. The ion temperature ratio compares edge to separatrix. It measures **profile shape**, not a confinement time.

| MW | Pairs | NT ratio | PT ratio | ΔΓi | ΔFi | ΔFe | More ions, less combined energy |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 24 | 1.179 | 1.153 | +3.50 | +8.43 | −3.86 | 6/24 |
| 0.5 | 23 | 1.221 | 1.193 | +5.21 | +18.50 | −3.34 | 1/23 |
| 1 | 23 | 1.231 | 1.193 | +5.48 | +22.37 | −6.49 | 2/23 |
| 5 | 22 | **1.263** | **1.180** | +7.28 | +37.96 | −10.59 | 1/22 |

At **5 MW** the normalized ion temperature gradient averaged 7.78 in NT vs 5.68 in PT, consistent in direction with [Hoffmann et al.](https://arxiv.org/pdf/2605.01117v3#page=9). The mean edge-to-separatrix gradient was −2.19 vs −1.98 keV/m. The steeper profile did not mean a higher absolute temperature: the mean separatrix temperature was **195 vs 259 eV**. The outer scrape-off layer (SOL) to separatrix temperature ratios were nearly equal (0.890 vs 0.888). At this power mean G was **31% higher in NT** (8.87 vs 6.79), even though signed thermal transport at this ring also increased. Across all powers NT had the larger normalized gradient in 84/92 pairs.

| Site | ΔG | ΔΓi | ΔFi | Δ(Γi / mean density), m/s | Δ(Fi / mean thermal density), m/s | More ions, less ion energy |
|---|---:|---:|---:|---:|---:|---:|
| Edge | +0.82 | +23.39 | +140.99 | +73.8 | +77.6 | 0/92 |
| Separatrix | +1.24 | +5.33 | +21.49 | +55.0 | +58.3 | 0/92 |
| Outer SOL | +0.65 | +2.30 | +5.45 | +38.5 | +36.7 | 12/92 |

At the edge no pair had both ion channels outward in both shapes. At the separatrix the normalized transport velocities both increased in 92/92. Mean effective ion particle diffusivity was 0.94 vs 0.28 m²/s; conductive ion heat diffusivity was −0.22 vs −0.89 m²/s. The latter is a signed flux-to-gradient ratio, not a negative global loss rate. At 5 MW in the outer SOL, **conductive** ion heat was lower in NT in 20/22 pairs, while **full** ion thermal transport was lower in only 6/22. Considering E×B alone gave the proposed split in 11/22.

## What did replicate?

The [earlier low-mode observation](../alignment/README.md) held up better than the particle-exhaust conjecture. At the standard separatrix ring **G was higher in NT in 83/92 new pairs**, and the contribution from weighted binormal modes 1–2 was higher in 84/92. The mean turbulent ion flux was 9.28 vs 8.03, **15.5% higher in NT**. Modes 1–2 contributed +1.128 of +1.243, leaving +0.115 in the other modes. That is **91% of the mean signed contrast**, not 91% of the variance. Leaving out one geometry group at a time kept the mean low-mode difference between +1.093 and +1.175. The low-band contribution to density–velocity correlation was higher in 83/92, versus 76/92 for the total snapshot correlation. Using each run’s own last 400 µs instead gave a low-mode contribution of +1.242 out of +1.461 (85%).

## Does the effect grow steadily with triangularity?

**Not for the full density–velocity correlation.** This post-hoc check uses all 116 pairs. For each elongation we matched ages across **every** available triangularity and power, not just opposite signs at fixed magnitude. That shortens some windows to 196 µs. We compare 32 scans (eight elongations × four powers) at the same separatrix ring. [Run averages](scan.csv)

The snapshot correlation ρ measures how closely above-average density tracks outward E×B velocity relative to its local mean. Its mean was higher at δ = −0.60 than +0.60 in **31/32** scans (0.366 vs 0.297). But **0/32** showed a decrease at every step from most negative to most positive. The original 400 µs windows gave 32/32 and 2/32 respectively, with different ages across magnitudes. Neither comparison supports a strictly monotonic rule.

**The cleaner pattern is on the positive side.** From +0.15 to +0.60, the contribution of modes 1–2 to ρ fell in **28/29** scans with both endpoints. From −0.15 to −0.60 it fell in only 11/29. The corresponding counts on the original 400 µs windows were 26/29 and 9/29. The low-mode contribution depends on both fluctuation magnitudes and relative phase; it is not a phase measurement alone.

![Low-mode contribution by triangularity magnitude and full correlation curves for every power and elongation](scan.png)

Holding the same 20 complete scans throughout, the mean low-mode contribution in PT fell from 0.136 to 0.117, 0.106 and 0.086 as |δ| increased. In NT it changed from 0.146 to 0.152, 0.154 and 0.157. Only 10/20 PT scans decreased at every step. This asymmetry describes the ensemble, not a law for each discharge. The signed ion particle and thermal differences remained positive together in all 116 pairs under the new time matching.

**Bottom line:** NT changes local transport and the normalized ion temperature profile. These data do not establish preferential particle exhaust at lower energy cost. For that claim we need matched particle and energy inventories, source and boundary-loss budgets and an angularly resolved flux calculation. No helium population was tested.

[Coverage](coverage.csv) · [Run diagnostics](runs.csv) · [Profiles and modes](profiles.csv) · [All summaries](summary.csv) · [Native checks](checks.json) · [Independent audit](audit.json) · [Code](../../../e10/CHANNELS.md)

Scientific discussion only. [Hoffmann et al.](https://doi.org/10.1088/1741-4326/ae4eff) · [Gkeyll TCV scan](https://doi.org/10.5281/zenodo.20146930). Publication and co-authorship approval outstanding.
