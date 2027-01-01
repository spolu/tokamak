# Reproduce the buffer and wave comparison

[Results](README.md) · [Plan](PLAN.md) · [Admission](STATIC.md) ·
[Code](../../../../e1/gyrofluid/buffer)

Frozen panel: `e8ca64a0de5e7677dfca9cfeacb3ee8c707ba99b`.
Executed solver: `e5a30b239b12875ec9d1a31a2a60ef4237a7b853`.
The report adds analysis, not a second integration. All timestamps
use seconds unless the label specifies µs. Do not mix the replay
and archival clocks or interpret an origin as a forecast.

## Public checks

From the repository root in the E1 Python 3.12 environment, with
C++17 for the native fixtures and Matplotlib 3.11.2 for the plots:

```sh
export PYTHONPATH="$PWD/e1:$PWD"
p=results/E10/gyrofluid/buffer
python -m pytest -q e1/tests/test_buffer*.py e1/tests/test_inner*.py
python "$p/probe_plot.py" "$p" /tmp/probes.png
python "$p/signature_plot.py" "$p" /tmp/signature.png
python "$p/plot.py" "$p" /tmp/timeline.png
```

[Probe gains](probe_plot.py), [spatial marginals](signature_plot.py)
and [timeline](plot.py) use the aggregate tables alone. The interactive
viewer, individual profiles, native packets, job receipts, binary states
and per-cell correction examples stay private. The public tables include
summary checks and signed directions, not raw profile values.

## From archived evidence, without evolution

Use authorized, digest-verified inputs. `PRIVATE` is the input root for
E0 training exports and original startup replays. `PRIOR`, `OLD`,
`INNER` and `JOB` are the authenticated [positive](../positive/REPRODUCE.md),
[atlas](../atlas/REPRODUCE.md), [inner](../inner/REPRODUCE.md) and
buffer job directories. Each contains the original plan, proofs,
archives and extracted member layout. `WORK` is a fresh private
directory outside the repository. Run with assertions enabled.

```sh
mkdir -m 700 "$WORK"
c++ -std=c++17 -O3 -Wall -Wextra -Werror -DGF_TEST -DGF_DRIVE_Y=24 \
    e1/gyrofluid/inner/check.cpp -o "$WORK/cells"
python -m gyrofluid.buffer.static "$PRIVATE" "$PRIOR" "$INNER" "$WORK/cells" "$WORK/static"
python -m gyrofluid.buffer.reduce "$PRIVATE" "$PRIOR" "$OLD" "$INNER" "$JOB" "$WORK/cells" "$WORK/main"
python -m gyrofluid.buffer.parity "$PRIVATE" "$JOB" "$WORK/parity"
python -m gyrofluid.buffer.blocks "$PRIVATE" "$JOB" "$WORK/blocks"
python -m gyrofluid.buffer.signature "$PRIVATE" "$JOB" "$WORK/main" "$WORK/signature"
```

Optional offline viewer: first generate the earlier `lanes.json` as
in [inner reproduction](../inner/REPRODUCE.md), using `PREVIOUS` as
the directory containing that exact digest-pinned file. The viewer
also needs the verified 220-case terminal training shaping table.

```sh
python -m gyrofluid.buffer.view "$PRIVATE" "$WORK/main" "$PREVIOUS" \
    "$p/../inner/explorer.html" "$WORK/index.html"
```

The shared [template](../inner/explorer.html) retains the prior three
variants and adds B at both stepsizes. Clocks, reference profiles and
cumulative screens match by frame; no interpolation. The new viewer
includes 56 B and 67 prior V/G snapshots and 220 terminal references,
not the artificial probes. Chromium checked all 50,184 displayed
snapshot readings and seven widths from 320 to 1,440 pixels.

## Inputs and ledger

- [Panel](../../../../e1/gyrofluid/buffer/panel.py) checks all four
  unmodified packets against the earlier receipts. For each probe,
  add identical density increments at each species' Gauss nodes;
  scale the other conserved components by the new/old density ratio.
  This preserves velocity and specific energies, not pressure.
  The initial spectral check includes phase, support, leakage and
  the mean. [Admission](admission.csv) lists every probe, including
  both signs. The origin density check uses the actual saved state.
- The [runner](../../../../e1/gyrofluid/buffer/run.py) used one CPU
  worker, GCC 13, FFTW and up to eight concurrent trajectories. The
  program received 20 input packets, 20 schedules and two geometry
  packets. Each original replay interval precedes the remaining
  archived intervals. The solver computed potential internally from
  charge each SSPRK3 stage. No neural or later Gkeyll feedback.
- All 32 [receipts](runs.csv) matched one binary and the frozen input
  and output manifests. The joined exit was 1: eight autonomous runs
  refused an update (exit 3); 24 probes completed (exit 0). No retries,
  timeouts or missing trajectory. Of 258,000 requested steps, 77,252
  B and 96,000 P steps completed. P completion never counts toward
  B survival. Per-trajectory times sum to 17,142 seconds and overlap;
  not a wall-clock total or a speedup.
- [Raw checks](../../../../e1/gyrofluid/inner/audit.py) use the original
  [array layout](../inner/REPRODUCE.md), including accepted clocks,
  conserved states and an independent field solve on origins, first
  handoffs and completed final states. Other snapshots provide full
  density means, inner states, budgets, screen counts and midplane cuts,
  not whole states. The [trace](trace.csv) covers B snapshots only;
  [subframe modes](modes.csv) contain selected k7 and k11 amplitudes,
  **not** k4 vectors. Only saved density arrays enter the paired scores.
- [Inner](radial_stages.csv) and [outer](outer_stages.csv) ledgers
  separate accepted and declined work. Every [stop](stops.csv) had
  `PROPOSING 1`, identifying an untouched candidate. A different RHS
  failure would need a separate audit. Use direct impulse weights
  1/6, 2/3, 1, not the RHS weights. [Example checks](examples.csv)
  compare against an independent root implementation; maximum scaled
  difference <9 × 10⁻¹⁴. [Parent counts](parent.csv) are species-cells
  after B. [Inner counts](intervention.csv) are joint cells, shared
  density lines and energy-only or joint species-lines **before** the
  extra blend. Even the nominal energy-only branch can move the other
  moments through the blend. The projection preserves line integrals,
  not each node. A later clean save cannot waive a prior violation.

## Scores and exploratory work

- [Prespecified failures and decisions](PLAN.md) apply at both step
  sizes. [Conventions](CONVENTIONS.md) were written after launch,
  before inspecting trajectory measurements. Use the same verified
  unmodified G controls from the [previous experiment](../inner/CONTROL.md).
  All 21 available comparisons passed that matching test; the three
  perturbed endpoints per shape lie before G's first x0 change.
  Old V serves only as a comparator for numerical extension and the
  short common-clock B/V contrasts. G and V are not interchangeable.
- [Probe scoring](../../../../e1/gyrofluid/buffer/probes.py) uses the
  electron density cell means, in units of n₀ = 2 × 10¹⁹ m⁻³. Subtract
  the y mean on every ring; normalize the forward transform by 24.
  Count both conjugates except at Nyquist. For a non-Nyquist mode a,
  amplitude is √(2 mean |a|²) over all x,z. The applied local RMS is ε;
  the domain RMS is √(11/36) ε. Use the measured initial amplitude in
  each gain. Signed cosine is the real part of the normalized complex
  inner product; coherence takes its magnitude. Phase uses conjugate
  model times reference. The sign-independent error and odd RMS use
  the **entire** density field, including the y mean. `factor=2` halves
  the seed, `sub=2000` halves the step. The three settings are checks,
  not statistical replicates. A failed gate does not erase raw ratios.
- [Additional diagnostics](DIAGNOSIS.md) were recorded after progress
  logs. [Phase](phase.csv) includes the old mode and unchanged starting
  pattern. [Signatures](signature.csv) illustrate the phase-invariant
  comparison using separately normalized x and z marginals. The
  reference uses each shape's observed dominant mode at frame 3.
  [Parity](PARITY.md) and [block](BLOCKS.md) checks are explicitly
  post hoc. [Refusals](declined.csv) include static evaluation of every
  x0 cell even when the worker had stopped earlier. [Feasibility](feasibility.csv)
  distinguishes algebraic witnesses from actual map acceptance.
- Fresh reductions reproduced all aggregate tables, private profiles
  and HTML byte for byte in the original environment. A direct
  trigonometric calculation independently checked all 36 non-origin
  probe pairs (maximum relative gain discrepancy <8 × 10⁻¹⁶), all 24
  parity samples and 168 block rows. A separate calculation reproduced
  22,848 paired profile values within 2.1 × 10⁻¹³ in display units,
  672 paired density amplitudes and 435 resolved signed cosines
  (maximum difference <4.1 × 10⁻¹¹). Last digits can depend on the
  compiler and numerical library. No branch or threshold was selected
  by retrying an integration.
