# E10-SEP-T · How often does the crossover come and go?

**28 December 2026 · The crossover is reliable in the ensemble mean, intermittent in individual pairs.** At every 16 and 32 µs start, the mean across 116 pairs has the expected regional signs. But only **54.8% of individual 16 µs windows** and **61.5% at 32 µs** show both signs. The pair chosen for the [phase experiment](../phase/README.md) was the **fifth most consistent** at 32 µs, a fact we learned after that experiment.

[Fixed plan](PLAN.md) · [Window counts](windows.csv) · [Summary](summary.csv) · [Ensemble means](aligned.csv) · [Methods](../../../../e10/TIME.md)

![Incidence versus duration, next-window transitions and the position of the restart pair](windows.png)

## What changes with observation time?

A hit means that modes 3–5 contribute more to the mean negative-minus-positive triangularity difference in turbulent radial ion transport **inside** the separatrix and modes 1–2 more **outside**. A miss means either condition fails; it need not mean the pattern reverses. We measured every possible start in the [same 400 µs records](../README.md), with the original parallel connection.

| Duration | Hits / pair windows | Original bands | All three measures together | Pairs hitting every start |
|---:|---:|---:|---:|---:|
| 8 µs | 11,822 / 22,852 | 51.7% | 40.0% | 0/116 |
| **16 µs** | **12,266 / 22,388** | **54.8%** | **44.3%** | **0/116** |
| **32 µs** | **13,194 / 21,460** | **61.5%** | **51.5%** | **1/116** |
| 64 µs | 13,748 / 19,604 | 70.1% | 61.0% | 8/116 |
| 100 µs | 13,493 / 17,516 | 77.0% | 70.5% | 28/116 |
| 200 µs | 10,229 / 11,716 | 87.3% | 83.8% | 81/116 |
| 400 µs | 102 / 116 | 87.9% | 87.9% | 102/116 |

At 32 µs, the 20 mm two-point statistic passes alone in 66.6% and the smooth 80 mm split in 63.8%. Requiring the original signs at **the two cells straddling the separatrix** instead of the two regions gives only 30.2%. Restricting the regional test to the middle 12 poloidal cells gives 60.2%. Excluding the 12 pilot pairs gives 60.9% on the full shell. The previously noted stronger-shaping group (|δ| ≥ 0.30) gives 69.0%, versus 38.8% at 0.15; this grouping is retrospective.

**Why one short run is not decisive.** Among the 102 pairs that pass at 400 µs, only 65.5% of 32 µs windows pass. Even in the other 14 pairs, 32.3% pass. Those comparisons share samples. With no shared frames, a 32 µs window hits 64.1% of the time when the *other* 200 µs half hits, versus 47.7% when it misses. Neither half is ground truth.

**Why the ensemble is different.** Average rates over pairs first, then test: all three measures pass at 193/193 offsets for 16 µs and 185/185 for 32 µs. Offsets align to the start of each geometry group's common record, not one absolute age across all shapes. These are averages over the original shapes, not evidence that the modified connection behaves the same across 116 pairs.

## What happens next, with no change to the solver?

| Two consecutive intervals | First hits → next hits | First misses → next hits | Pairs with at least one hit → miss → hit |
|---|---:|---:|---:|
| 16 µs each | 7,939 / 11,744 (67.6%) | 3,851 / 9,716 (39.6%) | **116/116** |
| 32 µs each | 8,475 / 12,042 (70.4%) | 3,662 / 7,562 (48.4%) | **105/116** |

The intervals within each sequence do not overlap. We move the sequence by one frame, so the placements **do** overlap. These are descriptive rates, not thousands of independent experiments.

The original-band pattern in the unchanged restart controls — missing in the first 16 µs, present in the next 16 µs and in their combined average — occurs in **2,388/21,460** placements (11.1%), at least once in every pair. The first-half miss alone is unremarkable.

## Revisit the actual intervention

For the specific 0.5 MW pair, κ = 1.8 and |δ| = 0.60, the unmodified archive passes the original-band regional test at **161/193** starts of length 16 µs and **170/185** of length 32 µs. Only four pairs exceed that latter frequency. The two physical-scale measures each pass at all 185 starts of length 32 µs. Availability of existing controls and strong shaping motivated this pair, not these frequencies.

At the same clocks used in E10-SEP-B, the unmodified archive reproduces both unchanged controls' regional sign pattern. The open-region mode contrast starts unusually low: only 10 of 193 windows are at or below the early value. Rates in 10²⁰ ions/s, closed / open:

| Frames after 505 | Original archive | A · unchanged restart mean | B · offset restart |
|---|---:|---:|---:|
| 506–513 | −28.17 / **−8.37** | −28.23 / **−8.38** | −12.12 / **−5.21** |
| 514–521 | −5.19 / +11.76 | −5.80 / +11.67 | −15.29 / +17.79 |
| 506–521 | −16.68 / +1.70 | −17.01 / +1.64 | −13.70 / +6.29 |

[All three measures, adjacent cells, interior and archive ranks](restart.csv)

**The coherence reversal is a different observation.** Under the original connection, we looked for an even-to-odd winding shift in the mean preference of modes 3 and 5, in potential and ion density, in **both** shapes together. Only **4/22,388** individual 16 µs pair windows have all four scores negative. Of 19,135 consecutive placements starting with all four positive, only **3** move to all four negative in the next interval, in three distinct pairs. For the restart pair, 0/177. Potential alone flips jointly in 28/19,495 placements; density alone in 10/20,200. [Preference counts](coherence.csv) · [Reversals](reversals.csv)

That provides context for [the controlled reversal](../phase/preference.png), not a p-value. Switching A to B at the same clock is not the same experiment as waiting another 16 µs under A. The repeated starts remain the direct control.

## Decision

Use short interventions to test the **prompt winding response**. Do not treat crossover retention in one short, unusually consistent pair as evidence of long-run invariance. For a sustained transport comparison, plan at least two separate 200 µs observation windows **after** checking for drift, and repeat across independently chosen states. The similar 200 and 400 µs pooled frequencies do not prove that the modified plasma has equilibrated.

**Checks.** All 232 inputs verified locally. Independent field and window calculations matched 6,496 pair-window summaries and 1,044 coherence summaries. Rebuilt all seven tables identically. No cloud spend, downloads, training, new evolution or sealed tests. [Audit](audit.csv) · [Hoffmann et al.](https://doi.org/10.1088/1741-4326/ae4eff) · [Dataset](https://doi.org/10.5281/zenodo.20146930)
