# E10-SEP-B · Reproduce the parallel phase test

[Results](../results/E10/sep/phase/README.md) · [Experiment plan](../results/E10/sep/phase/PLAN.md) · [Boundary diagnosis](../results/E10/sep/TRACE.md) · [Parity definition](../results/E10/sep/PARITY.md) · [E3 control clocks](../results/E3/restart-errors.md)

## Operator

Use the [pinned solver](https://github.com/gkeyllorg/gkeyll/tree/6362e2a19fa52eb7fc095023a14a2939504ecacc), not a Fourier-only translation. The [CPU harness](sep_twist.c) instantiates the native twist-shift updater on the 12 closed radial cells with the original 36 × 24 × 16 configuration grid. Both the 3D potential basis and the 3x2v hybrid basis use the native kernels. Two velocity cells exercise distinct matrix columns without a full phase-space allocation. Shifts are P1 projections of the callback evaluated at radial edges. A and B have opposite lower and upper shifts. The imposed half-period difference is exactly 12 binormal cells.

[Operator checks](sep_operator.py) feed deterministic sector harmonics with random complex subcell coefficients (seed 505) and compare B against the shifted and signed A coefficients. Report relative L² discrepancies divided by the input norm. Each forward/reverse comparison applies the two **projected** maps. The loss of subcell content in a round trip on synthetic discontinuous data is not a measured physical damping rate. In 3D, compare both independent z-basis blocks against [direct quadrature](sep_trace.py). For the separate native face replay, test all 132 cached pilot traces. Do not initialize a plasma continuation from this test.

## Branch protocol

[sep_phase.py](sep_phase.py) pins both signs to kinetic frame 505, their own 16 consecutive 3D targets and the final Gkeyll revision. The control [E3 driver](../e1/freerun/twins_loop.c) samples the recomputed origin before any updates. It keeps the suggested adaptive step across outputs, caps a step at the next actual target and waits at each observation for an acknowledgement. Every accepted step, RK count and timestamp must reconcile. The process receives permission to proceed only after durable off-host readback of that frame and its clock prefix. Keep incomplete trajectories and their status separate; do not score a partial panel as complete.

A uses the retained E3 executable. B changes only the two callback expressions. Check both against the same immutable SM89 shared library. The preparation gate rebuilds A using the original compiler flags and compares the executable text section byte for byte with the archived one. The native PT input is made from the original MPI records, not the E0 five-dimensional averages. Recover all eight species moments from the native distributions and mapped velocities and compare with the stored fields at the same clock before accepting that input. Use the same distribution digests in A, its repeat and B for each sign. Reject a repeat of either completed NT control.

## Readout

[sep_readout.py](sep_readout.py) requires a verified manifest for each trajectory. Each contains the original nine DG moment and potential arrays at all 17 distinct times. Match the sign, branch, clock, output digests and complete status. Check the boundary directly at **every** frame before interpreting the branch: the assigned projection of the upper potential trace must match the lower one within 10⁻⁶ relative error in fluctuations, and more closely than the alternative. An origin potential change is not by itself a dynamical response.

- Use the [same parity stencil](SEP.md#connection-phases-and-transport) for both A and B. Freeze the original even/odd labels. Compare the odd-mode average (3 and 5), mode 4 and their difference U. The signed rate uses z=2…13, the same cells as the coherence numerator and denominator. For the full-shell statistic only, the closed z-end derivative samples the actual branch donor. Only the diagnostic shift changes; q and geometry do not.
- Keep the two A trajectories separate. Require the B decline in U relative to their midpoint to exceed **the entire A gap** plus the [fixed tolerance](../results/E10/sep/phase/PLAN.md#frozen-readout) in both shapes, for each quantity separately. Report earlier and later windows, not the most favorable horizon. Do not mistake opposite signs of U for opposite signs of the odd average itself.
- Compare B’s NT − PT difference with all four A pairings. Average over closed or open radii within each arm and show x=11 and 12 separately. Record the rate, two bands, D, 20 mm covariance and smooth 80 mm split. Repeat over z=2…13. Correlated repeats and neighboring samples are not independent error bars.
- Estimate particle inventory and kinetic energy with cell-mean J and the moments $M_0$ and $m_s(M_{2\parallel}+M_{2\perp})/2$, summed over all cells with three-sector weighting. At the two open ends estimate the field-parallel outward particle rate from the P1 trace of $M_1$ times $\pm J B^3/B$ at the nearest geometry cell, times $3\Delta x\Delta y$. These are streaming proxies, not the numerical sheath flux. The E3 outputs omit time-integrated sources, complete loss budgets and field energy. Count every nonpositive density and every nonpositive directional temperature at positive density. No replacement, masking, clipping or energy-confinement inference.

## Published tables

The [results directory](../results/E10/sep/phase/) contains only summaries, not native fields. Arm names combine `nt` or `pt` with `d0` and `d1` for the unchanged repeats or `phase` for B. `origin` precedes evolution; `early`, `late` and `all` cover leads 1–8, 9–16 and 1–16. Compute coherence from the power sums for each window, not the average of shorter-window ratios.

- `records.csv`: four windows × six arms × three quantities × two regions. The parity comparison uses x1–11 and x12–22, z2–13. Coherences are fractions; multiply contrasts by 100 for percentage points. Rate unit: 10²⁰ ions/s.
- `contrasts.csv`: U, each mode and the odd-mode average. The primary test uses only `late,closed,U`; `decline` includes the full absolute repeat gap and the frozen tolerance. The sign reversal of interest is `reversed` for `odd`, not U.
- `radial.csv`: shell or interior z sum at x1–34 for each arm. G is the turbulent ion rate; low and mid sum k1–2 and k3–5; D is low minus mid. See [scale definitions](SEP.md#signed-scale-diagnostics) for lag and smooth.
- `shaping.csv`: compare regional NT − PT means over x1–11 and x12–34, plus x11 and x12 individually. `outside` is a strict, unrounded comparison with four control pairings. At zero time, a repeat range at floating-point precision does not establish a physical difference.
- [sep_health.py](sep_health.py) reduces private clock reports and `checks.csv` to `audit.csv` (maximum assigned and minimum alternative face residual, accepted steps, capped proposals, RK retries, time to last observation) and `inventories.csv` (all-time bounds, change from origin to end, evolved mean outward streaming proxies and invalid counts). Counts ending in `_max` give the worst single observation including the origin; `_evolved` sums all 16 later observations.

## Local verification

Use the E1 environment from the repository root. Tests require no cloud access or native trajectories.

```sh
export PYTHONPATH="$PWD/e1:$PWD" OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=1
py=e1/.venv/bin/python
$py -B -m pytest -q -c e1/pyproject.toml e10/test_sep*.py e1/tests/test_twins.py
out=$(mktemp -d)
(cd e1 && uv run --offline --locked --no-sync --with matplotlib==3.11.2 \
  python -B ../results/E10/sep/phase/plot.py --out "$out")
```

Authorized input holders only. Use the original solver tar SHA-256 `ce049532aec96287660fd6d32d068781b2429cc8f24a4417520b5c56c964f3a0`, a fresh scratch directory, the pilot manifest and a private root containing `origins.json` and the six independently verified branch paths and marker digests in `verified.json`. The macOS build uses Accelerate. The following commands run no gyrokinetic evolutions:

```sh
set -eu
umask 077
bash e10/sep_twist.sh "$SOURCE" "$TMP/build"
$py -B -m e10.sep_operator "$TMP/build/twist" "$NATIVE_STAGE" "$TMP/operator" --pin "$NATIVE_PIN"
$py -B -m e10.sep_readout "$VERIFIED_ROOT" "$RECEIPTS" "$TMP/readout"
$py -B -m e10.sep_health "$VERIFIED_ROOT" "$TMP/readout" "$TMP/health"
```
