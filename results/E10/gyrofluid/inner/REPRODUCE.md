# Reproduce the inner-boundary test

The [plan](PLAN.md) predates the integrations
(`2033dc32e243a99fca72dc5f6463cb1171e8eac6`). The executed revision
is `f75b77349a42cbd641b6e6c9898a967f3f39162b`. The current branch adds
scoring, diagnostics and the report, not another solver run.
[Method](METHOD.md) describes the two maps and [static.csv](static.csv)
their initial checks on the previous atlas proposals.

## Public checks

From the repository root in the E1 Python 3.12 environment, with
C++17 and Matplotlib 3.11.2 for the native fixtures and figures:

```sh
export PYTHONPATH="$PWD/e1:$PWD"
p=results/E10/gyrofluid/inner
python -m pytest -q e1/tests/test_inner*.py
python "$p/plot.py" "$p" /tmp/timeline.png
python "$p/wave.py" "$p" /tmp/wave.png
```

[plot.py](plot.py) and [wave.py](wave.py) need only the published
summaries. The data-bearing offline viewer is private. The
[template](explorer.html) cannot display data without the inputs below.

## Authenticated evidence

Use authorized private inputs only. `PRIVATE` is the input root for
the verified E0 training exports and original startup replays.
`PRIOR`, `OLD` and `JOB` are the authenticated
[positive-stage](../positive/REPRODUCE.md),
[atlas](../atlas/REPRODUCE.md) and inner-boundary job directories,
respectively. The reader needs each job's plan and proof, submission
and result archives, and original extracted member layout.
`WORK` must be a new private directory outside the repository.
The offline map additionally needs the digest-checked
[training shaping table](https://github.com/spolu/tokamak/tree/shaping-colors-2912/results/E5/shaping).
No cloud worker is needed for analysis.

```sh
mkdir -m 700 "$WORK"
c++ -std=c++17 -O3 -Wall -Wextra -Werror -DGF_TEST -DGF_DRIVE_Y=24 \
  e1/gyrofluid/inner/check.cpp -o "$WORK/cells"
python -m gyrofluid.inner.static "$PRIVATE" "$PRIOR" "$OLD" "$WORK/cells" "$WORK/static"
python -m gyrofluid.inner.reduce "$PRIVATE" "$PRIOR" "$OLD" "$JOB" "$WORK/main"
python -m gyrofluid.inner.effect "$WORK/main" "$JOB" "$WORK/effect"
python -m gyrofluid.inner.location "$PRIVATE" "$JOB" "$WORK/main" "$WORK/location"
python -m gyrofluid.inner.reserve "$PRIVATE" "$JOB" "$WORK/reserve" "$WORK/cells"
python -m gyrofluid.inner.view "$PRIVATE" "$WORK/main" "$p/explorer.html" "$WORK/index.html"
```

Keep `lanes.json`, `profiles.csv`, the populated HTML, raw arrays,
per-cell examples and run logs private. Repeated reductions in the
original environment reproduced all summaries and the HTML byte for
byte. Floating-point last digits and near-boundary flags can depend
on the numerical library, compiler or machine. Do not waive a failed
screen. Do not treat solver restarts from differently rounded states
as reproductions.

## Worker and checks

[panel.py](../../../../e1/gyrofluid/inner/panel.py) checks the previous
program, packet hashes, natural clocks, replay interval and initial
screens. Four packets, four clocks and two geometry files went to the
CPU worker. Its [runner](../../../../e1/gyrofluid/inner/run.py) built
one C++17 binary with GCC 13 and FFTW, scheduling up to eight of the
twelve trajectories concurrently. The panel requested 216,000 steps;
76,877 completed. All twelve exited 3 (refused update). Exit 1 for
the joined panel means at least one failure, not lost data. There
was no time-limit exit, missing lane or retry.

[audit.py](../../../../e1/gyrofluid/inner/audit.py) authenticates
the archives, program, receipts, output members, full interval clocks,
an independent real-space field solve, and ledgers. Every refusal had
`PROPOSING 1` and a matching inner failure: the saved array is the raw
proposal, not the last accepted state. A future RHS failure outside
the proposal filter could have incomplete declined-stage accounting;
this reducer rejects that different case. No declined work enters
accepted totals. All first endpoints reached have a full state. The
reader reconstructs faces and corners, charge, field, global energy
and particles there and at all origins. At other frames the worker
saves full screen counts, not the complete state. Full x0 values,
electron density means and midplane cuts are available at all saves.

The normalized four-moment state is ordered n, m, H, P. Floats are
little-endian binary64. The cell order is x,z,y and the eight Gauss
nodes use bit order x + 2y + 4z. Each frame has 36×16×24 electron
density means, then in a separate file two x0 species arrays
(16×24×8×4) and an x0 potential (16×24×8). The 36×24×11
[cut convention](../atlas/REPRODUCE.md) is unchanged. Density mode
amplitudes use unweighted Gauss averages, not J-weighted line sums.

An independent trigonometric calculation checked all 804 saved mode
amplitude pairs and 451 signed cosines with both amplitudes >10⁻¹³ n₀
(maximum cosine difference 4.55 × 10⁻⁹). Real-space variance and
trigonometric k4 sums checked 106 cold field/clock combinations.
An independent stencil and covariance implementation reproduced
27,336 paired profile readings within 2.8 × 10⁻¹³ in display units.
Chromium verified all readings in the offline viewer, the 220 reference
cases and seven viewport widths.

## Tables and decisions

- [Runs](runs.csv), [paired gates](paired.csv), [stops](stops.csv)
  and [trace](trace.csv) separate the last accepted step and last
  complete forecast, initial conditions, masks, and clocks. Event times
  refer to the start of the corresponding accepted update. Step `it`
  is the number of completed steps; a declined step adds no time.
  The two schemes use the same outer treatment. The physical flag
  includes full polynomial corners; the active flag excludes inactive
  directions in the hybrid collar. Neither flag is reset on recovery.
- [Controls](controls.csv), [growth](growth.csv), [onset](onset.csv):
  the [control convention](CONTROL.md) was recorded after launch
  before inspecting trajectory values. Compare amplitude ratios in
  [½, 2] and an absolute signed-cosine change ≥−0.1. No y shift,
  no later repaired G control and no fallback when an endpoint
  is missing. A blank comparison means unavailable, not zero.
  Threshold crossings must strictly exceed the specified level.
- [Density](density.csv) gives RMS, total nonzero power, peak and the
  fixed target mode. [Spectrum](spectrum.csv) contains all 12 nonzero
  binormal modes. Use the Fourier transform divided by 24 of each
  ring after subtracting the ring mean. Average squared magnitudes
  over x,z and count conjugates twice except the Nyquist mode. For
  mode vectors a (model) and b (reference), use the real part of
  $a^* b$ divided by the product of their norms; coherence uses its
  modulus, phase its angle. Values near roundoff are retained, not
  interpreted as measured seeds. [Modes](modes.csv) includes shorter
  prefixes spaced by one twentieth of each native interval.
- [Errors](errors.csv) covers every paired time and all six metrics,
  including origins and flagged states. Sum absolute differences
  over x1–34 and divide by summed absolute reference values only
  with full support and a nonzero denominator. Report signed x12
  directions; actual site values and differences stay in the local
  viewer. Turbulent particle and conductive heat fluxes are signed
  single-frame y covariances at the outboard midplane, not averages
  across time.
- [Inner stages](radial_stages.csv), [outer stages](outer_stages.csv),
  [inner impulses](intervention.csv), [parent filter](parent.csv)
  and [example checks](examples.csv): direct stage weights 1/6, 2/3,
  1, distinct from RHS quadrature. Radial counts are two-species
  cells, shared changes are lines, pressure changes are species-lines.
  Parent counts are species-cells after the x0 pass. Raw and fixed
  minima in the radial ledger combine both species and both normalized
  temperatures. Stage move columns are unnormalized half-absolute
  J-integrals. In the accepted summary normalize mass by initial
  total particle number, H and P by initial total energy; m remains
  in solver units. The example audit includes one declined correction.
- Secondary, not new success criteria: [post-action diagnostic](EFFECT.md)
  ([effect](effect.csv), [prefix](prefix.csv)) and
  [feasibility question](FAILURES.md) ([counts](feasibility.csv))
  were specified after partial progress. The latter tests radial
  pair or whole-cell constraints on all x0 cells. Feasibility is
  independent of the mandatory incoming Gauss density guard. A
  half-slope witness is deliberately far from the boundary. Its
  movement fractions use x0 only.
- [Conditioning and location](RESERVE.md) were post hoc.
  [reserve.csv](reserve.csv) uses the reported refusal vertex and
  all 384 x0 cells per V run. The analytic pressure-root implementation
  plus two binary64 extrapolations is deliberately not the original
  inlined worker path. The unit scale is $2^{-53}\sum_j|E_{ij}n_j|$.
  The extra witness mixes a fraction 2⁻⁴⁰ toward the species line
  anchor with common density flattened, conserving charge and the
  four totals per species. Only already affected pairs move.
  [location.csv](location.csv) gives the strongest x and z bins
  separately, end-plane shares, and the same measures for k4 alone.
