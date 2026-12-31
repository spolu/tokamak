# Reproduce the four-moment shaping pilot

The [plan](PLAN.md) was committed at `8401310f187961fbeb6f89e3b865d14bf9ce1976`,
before deployment `425905618978fa047baa703db448546911f9a04c`.
The source tree contains no copied E0 data or worker access. The
[template](explorer.html) needs the private payload; it is not the
populated atlas.

## Public checks

From the repository root with the E1 environment on Python 3.12:

```sh
export PYTHONPATH="$PWD/e1:$PWD"
p=results/E10/gyrofluid/atlas
python -m pytest -q e1/tests/test_atlas_*.py
# Matplotlib 3.11.2
python "$p/plot.py" "$p" /tmp/pilot.png
```

[plot.py](plot.py) uses the published rows only. [runs.csv](runs.csv)
gives the start and target, steps, last accepted clock and last
complete saved pair. [trace.csv](trace.csv) has one entry for the
handoff and each subsequent matched save. [errors.csv](errors.csv)
has one row per metric per pair. Its relative L1 sums absolute
differences across 34 radii and divides by summed absolute Gkeyll
values; it requires all radii and a nonzero denominator. Missing
support and undefined ratios are not zeros.

## Private inputs and worker

Use only the verified E0 training exports of 00194 and 00222, their
native startup diagnostic replays, the [earlier authenticated
release](../positive/REPRODUCE.md), and the frozen
[training-only shaping table](https://github.com/spolu/tokamak/tree/shaping-colors-2912/results/E5/shaping)
for the reference map. The map uses only window B and checks the
table digest and training roster, including coordinates and clocks.

[panel.prepare](../../../../e1/gyrofluid/atlas/panel.py) takes the
private input root and earlier authenticated job directory. It
verifies the previous program, all archive members, the original
four requests, static charts, final conserved states, disposition
table and replay clocks. The four single-use starts are as follows:

| Run | Prior arm | Restart frame | Target frame |
|---|---|---:|---:|
| 00194 | cold | 1 | 659 |
| 00222 | cold | 1 | 534 |
| 00194 | radial | 5 | 659 |
| 00222 | radial | 7 | 534 |

All use four moments per species, Ny24, equal electric-work sharing
and the 1,000-substep version of the previous trial. For each restart
the packet holds the base geometry followed by the unchanged final
conserved vector. No potential, neural field, kinetic outcome or
intermediate target is supplied. The independent geometry packet
reconstructs the same nodal chart. The clock file contains the
replay time followed by the actual E0 time of each later frame.

[run.py](../../../../e1/gyrofluid/atlas/run.py) is the standalone
four-lane worker. It builds [evolve.cpp](../../../../e1/gyrofluid/atlas/evolve.cpp)
with GCC 13, FFTW and the previous numerical flags. The step, limiter,
field and transport headers are unchanged. Each complete native-clock
interval uses exactly 1,000 SSPRK3 steps. No hidden state is required
at the start of a complete step. Potential is solved from charge.
Independent portable preflight recovered the previous potentials to
within 3.2 × 10⁻¹³ V and exactly reproduced the trace counts.

The saved cut is little-endian float64, shape
`(frames,36,24,11)`. Each sample contains the eight Gauss-point
averages of each of n, m, H, P for electrons then ions at z8
(one average per conserved quantity), then three potential averages
at z7, z8, z9. Reconstruct the two parallel second moments as
2(H−P) and perpendicular as 2P, then undo the original normalization.
This is not a kinetic restart. Worker exit 3 is a rejected update;
the panel exits 1 if any lane fails. Exit 4 would indicate the time
budget. The four requests each produced a receipt and rejected
proposal. No retry or timeout occurred.

## Private reproduction from verified results

Set `PRIVATE` to the authorized input root, `PRIOR` to the
positive-stage job directory, `JOB` to this pilot's authenticated
job directory and `DEST` to a **new private directory outside Git**.
Do not start a worker to reproduce the scores.

```sh
python -m gyrofluid.atlas.reduce "$PRIVATE" "$PRIOR" "$JOB" "$DEST" "$p/explorer.html"
for f in runs trace errors activity stages stops; do
  cmp "$DEST/$f.csv" "$p/$f.csv"
done
```

Open `$DEST/index.html` locally. The populated file and
`$DEST/profiles.csv` include reference values and stay private.
The reducer binds the program digest and every input and output to
their receipts, checks ordering and clocks, reconstructs the
handoff from the original full endpoint and checks the worker cut.
The first pair uses the original replay and its own time; later pairs
use the indicated E0 frames and clocks, not replayed outcomes.
The archived clocks change kinetic revision at frame 290 (NT) and
225 (PT). No fluid run reached those transitions. Matched later
snapshots compare autonomous continuations with the archive, not
two trajectories resumed from a common full phase-space checkpoint.

Use the E0 spatial drift stencil and Jacobian/trapezoidal weights
on each curve separately. For a single frame, ⟨·⟩ averages over y;
for 100 frames it also averages over time. Subtract the **whole
window** mean in covariances. The plots show nₑ, Tₑ, Tᵢ, turbulent
particle flux cov(nₑ,vᴱₓ) and conductive heat
1.5 e cov(Tₛ,Γₛ), with species particle flux including the signed
grad-B contribution. The latter is not total energy flux. Density
nonpositivity anywhere at a radius excludes the whole radius-window.
No clipping of signed estimates or temperatures. The archive map
defaults to a fixed colour range across powers and radii per metric.
Pilot profile axes pool the same metric and window type across signs;
a narrow snapshot can use its own scale, indicated on the page.

## Accounting and verification

- Full and active screens include the complete previous trial,
  saved states and all accepted stages. A proposal at step j enters
  the history of save i only for j < i. A first-event clock is the
  beginning of the update, not a claim about a fractional RK time.
  The final refused step never increments the accepted clock.
- [stages.csv](stages.csv) keeps declined records separate.
  [activity.csv](activity.csv) covers the continuation only. It
  weights direct impulses by 1/6, 2/3 and 1. Moved energy is half
  the volume integral of absolute ΔH divided by the continuation
  start's total energy. See [the limiter method](../positive/METHOD.md).
- [stops.csv](stops.csv) identifies the first rejected node.
  Density and temperatures there are normalized (n₀=2 × 10¹⁹ m⁻³,
  T₀=100 eV). The two cell temperatures are in eV. The post hoc
  footprint counts all bad species-nodes in the untouched proposed
  state, not just the first reported cell.
- The four runs realized 1 MW per species within 5 × 10⁻¹³ MW over
  17 saved intervals. Maximum relative particle residual was
  4.81 × 10⁻¹³, raw energy discrepancy 1.73 × 10⁻⁵ and discrepancy
  after accounting for nonreciprocal field work 3.18 × 10⁻⁹.
  These global checks do not imply local pressure positivity.
- Repeated authenticated reductions and the published reducer
  reproduced all tables and the populated atlas byte for byte.
  An independent midplane calculation verified 8,568 paired scalar
  readings to within 2 × 10⁻¹³ in display units. Both E0 terminal
  reference windows matched all 408 archived scalar values.
  Chromium exercised both arms, every paired sample and radius,
  all 220 archive cases and seven viewport widths.
