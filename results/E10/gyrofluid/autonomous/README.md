# Autonomous gyrofluid benchmark · TCV Miller scan

**[Four through twelve moments per species](../hierarchy/README.md).**
Even when initialized with measured perturbations, every order damped the
modes that grew 148× and 33× in Gkeyll. [Matched growth](../hierarchy/growth.png).

**[Eight native Gkeyll cold starts](STARTUP.md):** both original runs
reproduced the archived onset. Centring the periodic geometry derivative
delayed the signal but left rapid amplification. With twice as many
binormal cells, **81–92% of onset power was above the original grid’s
Nyquist limit**. At 16 µs both grids agreed on the leading mode for each
shape, not the amplitude. Both modified-boundary runs aborted.
[Growth and peaks](startup.png) · [spectra over time](bands.png).

**[Native Gkeyll first step](FIRST.md):** changing only the periodic
geometry stencil reduces electron density fluctuations by 740–917×.
This isolates the seed, not what amplifies it. [Plot](first.png).
The [seed spectrum](BIAS.md) favors k=11 on **both** shapes, unlike
the later archived peaks. [Comparison](bias.png).
[Corrected fluid heating](TARGET.md) changes mode ranking on the fine
grid but does not restore net growth by 14 µs.

**[First 2 ms completion, but not a physical match](VARIANTS.md).**
One of six cases survived. All six needed at least 5–15× as long as
Gkeyll to amplify a visible signal 100-fold. [Plot](starts.png).

**Correction:** the three 2 ms variants used 1/6 of the deck's per-species heating target.
[Direct source audit](POWER.md). It was not a power-matched benchmark.
[Earlier than radial onset: a signal at the periodic seam](SEED.md).

**The first four-moment solver did not reproduce Gkeyll.** It missed the
early growth of density fluctuations and lost positive ion parallel
temperature in all six cases before 0.21 ms. It never reached the planned
transport windows. The separate upstream comparisons below do not change
this result. A failed discretization is not proof that four moments are
insufficient.

**The first discrepancy is spatially specific.** In 12 native runs,
99.78–99.98% of the early electron density fluctuation power was in the two
innermost cells. The first open cells crossed the same local threshold
28–62 µs after the inner pair. The initial dominant waves have only
2.18 or 3.43 y cells per wavelength. The [resolution test](STARTUP.md) shows why the
coarse-grid onset alone is a poor target for fitting a heat-flux closure.

[![Native onset](early.png)](ONSET.md)

| Question | Evidence |
|---|---|
| What exactly ran? | [Plan](PLAN.md) · [equations, units and deviations from the kinetic deck](METHOD.md) · [primary freeze](BASELINE.md) |
| What failed? | [First six runs and energy diagnostic](PRIMARY.md) · [plot](diagnosis.png) · [budgets](primary/runs.csv) |
| What should an autonomous solver recover first? | [Native startup](ONSET.md) · [threshold plan](ONSET-PLAN.md) · [spectrum](crossing.csv) · [timing](timing.csv) |
| Can a different discretization survive? | [Work partition](PRIMARY.md#next-variant--shared-numerical-work) · [sheath-path test](SHEATH-PLAN.md) · [results](VARIANTS.md). Follow-ups, not replacements of the primary. |
| What drives the missing growth? | [Directional damping result](DAMPING.md) · [Fluid controls](DRIVE-PLAN.md) · [power check](DRIVE-POWER.md) · [kinetic interventions](KINETIC-PLAN.md) · [16 µs readout](STARTUP-GPU.md) · [kinetic results](STARTUP.md) · [signed prediction](SEED-SIGN.md) |
| What did the upstream codes do? | [FELTOR v8.3.1 and BOUT++ v5.2.0](UPSTREAM.md) · [FELTOR paired controls](controls.png) |
| Did the previous fitted closure solve this? | [No. It used measured states at each step.](../README.md) |

## What counts as a comparison

The matched problem starts each code from the same **macroscopic** frame-zero
state. The fluid has no access to the kinetic distribution, DG coefficients
or subsequent measurements. No network, fit, resets, temperature repair,
random seed or imposed potential. The six cases cover three pairs of
triangularities at the 1 MW **scan label**. Target: 1,000 outputs at 2 µs intervals. Kinetic
references end at 1.068–1.998 ms. Do not compare a 2 ms fluid state to an
earlier kinetic endpoint, and do not infer a speedup from an incomplete run.

The upstream pulse experiment established a separate numerical point: the
thermal–isothermal potential difference was dominated by background evolution.
Subtracting paired zero-pulse controls reduced it **278×** on the original
grid and **238×** after doubling all three resolutions. The electron-flow
contrast was more grid-sensitive. The collocated gyro-GEM execution exposed
one extra full step under a shortened output clock. Neither experiment uses
the Miller chart or constitutes a transport validation.

## Reproduction

[Solver source](../../../../e1/gyrofluid). Use the matching Git revision
for each job. With E1 dependencies and the verified private E0 layout,
`gyrofluid.start.pack(*gyrofluid.start.case_input(root, sid))` produces the
only physical input file, `input/SID.bin`. The worker gets no field history.
The CPU runner compiles with C++17 and FFTW, checks the operators and writes
separate results into an empty `OUT` directory. From a scratch directory:

```bash
python -m gyrofluid.solve --cases 00194 00222 00046 00050 00226 00254 \\
  --frames 1000 --substeps 250 --cap 0.5 --work orbit --refine
```

| Logical job | Solver revision | Arguments relative to above |
|---|---|---|
| four04 · primary | `79eb339` | omit both `--work orbit` and `--refine` |
| four05 · shared work | `32ee0c1` | `--work share` instead of orbit |
| four06 · full electrostatic barrier | `b13171a` | as above |

`--refine` adds two 250 µs pilot checks at 4 ns. After archiving and verifying
outputs, run the current `python -m gyrofluid.benchmark PRIVATE JOB DEST`.
It checks the input, archive, executable agreement, output hashes and the
816 pre-existing [E3](../../../E3/fig11.csv) validation reference values.
The plot scripts use only aggregate statistics. Archive content, launch
records and provider metadata stay private.

Reference: Antoine C. D. Hoffmann and the Gkeyll dataset team,
[dataset](https://doi.org/10.5281/zenodo.20146930) and
[paper](https://doi.org/10.1088/1741-4326/ae4eff).
