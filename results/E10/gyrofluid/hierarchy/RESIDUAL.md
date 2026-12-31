# E10 · Does the neural history correction point along the missing energy flux term?

**Better steps, poor substitute for M3⊥.** History improved the next thermal
step in every run on both sources. Yet its correction beat a zero estimate
of the missing term only twice for closed-line electrons and never in the
other three channels. The temperature-gradient direction aligned better in
every paired comparison, even after removing two shared directions.

## Test fixed before computing these scores

Post hoc, not a new holdout. Use the four 1 MW validation tails and their
cached warm Deep XL MSE rollouts. No new neural runs or fitted rules. Use the
[existing opposite-shape coefficients](../REVERSE.md) for fourth-order
`step/{e,i}/thermal/{closed,open}/fluct`, including the instantaneous fit.
Each rule came from eight neural trajectories (both signs, all powers of the
other shape pair). Apply the same coefficients to each trajectory **on its
own states**. First check whether history lowers next-step squared error
vs the instantaneous rule on each source, separately. Never difference a
neural frame and a Gkeyll frame.

Use the [previous thermal contrast and stencils](../METHOD.md): subtract
current mean `(U/B)` per particle times the density column, including on
lagged quantities. Let R, L, O denote the current co-moving rate × Δt, last
co-moving change and transported previous rate × Δt. Include final transport
Aₜ on all three. With instantaneous weight d and history weights a,b,c, test
**C = (a−d)R + bL + cO**, the change in predicted step, not the forecast
error. On Gkeyll only, compare C to the measured *missing* streaming step

```
Q = Aₜ Δt [ −div(b̂ (m M3⊥/(2e) − flow)/B) ]ₜ
flow = T M1 + V N θ
```

This is the unit-weight equation contribution, not a fitted one-step
oracle. Q uses present archived M3⊥, not a next-frame error shared with C.
Controls: replace the missing flux by the [D basis](../METHOD.md) (negative
parallel temperature gradient, fixed 1 m coefficient), or persist Q from
t−1, already transported into t, then apply Aₜ. Persistence requires an
extra measurement. No rescaling to match Q.

Per run, use all 98 overlapping triples in the last 100 frames (2 µs),
x=2…11 closed or 12…33 open, z=2…13, all y. Subtract each column's ring
mean. Report cosine with Q, norm relative to Q, and squared error divided
by ‖Q‖² (zero correction = 1). Check direction after projecting both
vectors off the span of R and the present **unsubtracted** bulk streaming
step for U/B: the comparison otherwise shares the subtracted flow and
current dynamics. This partial cosine is descriptive, not a predictor.

A useful direct substitute should beat zero in all four runs per species
and region and keep positive partial cosine in each. Show medians and paired
counts, no independent-cell inference: only two shape pairs, shared fits,
correlated fields and times. Report failures as well as successes.

## Results

[Next thermal step](residual-motion.csv): median squared error relative to
no change, instantaneous → history. All comparisons improved in 4/4 runs.

| Channel | Frozen rule on Deep XL | Same rule on Gkeyll |
|---|---:|---:|
| Electron closed | .378 → .344 | .476 → .405 |
| Electron open | .662 → .607 | .624 → .561 |
| Ion closed | .296 → .260 | .338 → .288 |
| Ion open | .617 → .573 | .594 → .551 |

[Missing streaming step on Gkeyll](residual.csv): separate medians per
column. Last two columns count strictly lower error than zero and positive
partial cosine, respectively, out of four runs.

| Channel | Candidate | Cosine | Relative norm | Error ratio | Partial cosine | Beats zero | Partial > 0 |
|---|---|---:|---:|---:|---:|---:|---:|
| Electron closed | History | .129 | .381 | 1.042 | .175 | 2 | 4 |
| | Gradient | .616 | .652 | .646 | .520 | 4 | 4 |
| | Persist | .211 | .998 | 1.574 | .198 | 0 | 4 |
| Electron open | History | .052 | .379 | 1.111 | .014 | 0 | 2 |
| | Gradient | .476 | 1.494 | 1.835 | .333 | 0 | 4 |
| | Persist | .060 | .999 | 1.879 | .070 | 0 | 4 |
| Ion closed | History | .064 | 2.156 | 5.580 | .066 | 0 | 4 |
| | Gradient | .274 | .627 | 1.060 | .271 | 0 | 4 |
| | Persist | .520 | .998 | .958 | .520 | 3 | 4 |
| Ion open | History | −.002 | 2.765 | 8.635 | −.008 | 0 | 1 |
| | Gradient | .234 | .987 | 1.541 | .232 | 0 | 4 |
| | Persist | .698 | 1.000 | .603 | .691 | 4 | 4 |

**No history row passed.** Closed-line electrons show weak positive
alignment, not reliable recovery. On open lines the electron gradient gets
the direction better but overshoots at 1 m. For ions, history is more than
twice as large as Q by median norm ratio and nearly orthogonal to it.
Persisting the actual missing term works best for open-line ions.

This tests a specific finite-step correction against an instantaneous
missing divergence times Δt. Motion skill can reflect time discretization,
other unresolved terms or subcell effects. Q also includes linearization
error. Partial cosine removes linear overlap with two columns, not all
shared state dependence. We neither observe a hidden neural M3 nor exclude
kinetic information in the network. The test does not measure autonomous
hierarchy stability, startup growth or transport.

## Checks and reproduction

[Diagnostic](../../../../e1/gyrofluid/ladder/residual.py) ·
[Tests](../../../../e1/tests/test_ladder_residual.py) ·
[Frozen table](../transfer-motion.csv).
From the repository root with the E1 environment and approved local cache:

```sh
export PYTHONPATH="$PWD/e1:$PWD"
python -B -m pytest -p no:cacheprovider -q e1/tests/test_ladder_residual.py e1/tests/test_gyrofluid.py
python -B -m gyrofluid.ladder.residual "$PRIVATE" "$OUT"
```

Pin the transfer table and deployment. Use `inputs.full` only for the four
1 MW validation exports, verify their markers, clocks, geometry and fields,
then `inputs.warm` for matching origin, endpoint, transforms and times.
The 16 pairs of Gkeyll step scores reproduced the previous table within
relative tolerance 10⁻⁸. Synthetic checks cover M3 units, sign, two successive
translations, label/future isolation and removal of shared directions.
