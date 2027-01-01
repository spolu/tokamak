# Reproduce the twist diagnostics

[Plan](PLAN.md) · [Conventions](SCORING.md) · [Static tests](STATIC.md) · [Code](../../../../e1/gyrofluid/twist)

The first plan commit is `cd6280fbb69caa7a5f8413224b3284d302ca20ee`.
The executed revision is `e03807746e83e89f90b3087e44d7821157215685`.
It corrects the plan's arithmetic before launch: 196 initial-value
problems × two intervals, 70 fine and 126 coarse, 532,000 steps maximum.
There was no change to the roster. The worker received 18 packets,
18 schedules and two geometry files. No future measurements.

## Public code and tables

Run in the E1 Python environment from the repository root. Tests use
C++17. Render figures with Matplotlib 3.11.2.

```sh
export PYTHONPATH="$PWD/e1:$PWD"
p=results/E10/gyrofluid/twist
python -m pytest -q e1/tests/test_twist*.py e1/tests/test_buffer*.py e1/tests/test_inner*.py
figures=$(mktemp -d)
python "$p/plot.py" "$p" "$figures"
python "$p/rate_plot.py" "$p" "$figures/rate.png"
```

- [Inputs](../../../../e1/gyrofluid/twist/panel.py) authenticate the
  previous cold and ± packets, including perturbations, charge, initial
  spectra, velocity and temperature preservation. Only the clocks are
  shortened. Frame 1 is the original startup replay endpoint; frame 2
  uses the corresponding archive clock. No interpolated output.
- [Roster](../../../../e1/gyrofluid/twist/run.py) and [launcher](../../../../e1/gyrofluid/inner/run.py):
  one CPU panel, up to eight processes, GCC 13 with FFTW, binary64,
  9,000 s shared application budget. A separate watchdog bounded the
  lease. No retries. `sub=1000` and `2000` mean steps per interval;
  `factor=1` and `2` mean local seed RMS 10⁻¹⁰ and 5 × 10⁻¹¹ n₀.
  The signs are paired interventions, not independent samples.
- [Code for the plasma edges](../../../../e1/gyrofluid/twist/connection.hpp)
  replaces two fractional overlaps by one straight pair in T and Z only.
  [Field code](../../../../e1/gyrofluid/spatial/poisson.hpp) applies the
  same configured map in every potential and potential-rate evaluation.
  R uses the transpose interpolation, **not** the inverse. O and R keep
  the upper end's y mean at both ends. N uses radial vertices rather
  than cell centers. All arms retain the unmodified B pressure rule and
  the same three-stage updates. No alteration to the open-line sheath.

## Authorized evidence only

The commands below read the private archives. They do **not** run the
panel. Use a fresh `WORK` outside the repository. `PRIVATE` is the input
root for the E0 training exports and original startup packet receipts.
`PRIOR`, `INNER`, `BUFFER` and `JOB` are the authenticated job directories
for the [positive](../positive/REPRODUCE.md), [inner](../inner/REPRODUCE.md),
[buffer](../buffer/REPRODUCE.md) and twist panels, respectively. Preserve
the original directory names, plan and receipts, archives and extracted
members. Never publish those files. Run with assertions enabled.

```sh
mkdir -m 700 "$WORK"
for d in check tendency; do
  c++ -std=c++17 -O3 -Wall -Wextra -Werror -DGF_TEST -DGF_DRIVE_Y=24 \
      "e1/gyrofluid/twist/$d.cpp" -o "$WORK/$d"
done
python -m gyrofluid.twist.static "$PRIVATE" "$PRIOR" "$INNER" "$BUFFER" "$WORK/check" "$WORK/static"
python -m gyrofluid.twist.tendency "$PRIVATE" "$PRIOR" "$INNER" "$BUFFER" "$WORK/tendency" "$WORK/rate"
python -m gyrofluid.twist.jump "$PRIVATE" "$PRIOR" "$INNER" "$BUFFER" "$WORK/rate" "$WORK/jump"
python -m gyrofluid.twist.reduce "$PRIVATE" "$PRIOR" "$INNER" "$BUFFER" "$JOB" "$WORK/main"
```

[The rate calculation](MECHANISM.md) uses archived B/P signs at 2 µs,
not the new trajectories. It applies the seven instantaneous operators
to the same full states, not to an inferred fluctuation. Its decomposition
and [independent derivation](JUMP.md) are supplemental diagnostics.

## Compact evidence and checks

The [archive audit](../../../../e1/gyrofluid/inner/audit.py) checks the
frozen revision, program digest, inputs, roster, binary identity, per-file
hashes, status, clocks and stage ledgers. Every lane records:

- `trace.csv`: minimum density and temperature, full and active screens,
  number, energy and heating, nonreciprocal field work, accepted changes
  and elapsed time. `run.log` contains the separate per-stage ledgers.
  The physical screen includes accepted flags **between** saves. A failure
  just after a clock cannot remove or change that clock's observation.
- `density.f64`: electron means at the available clocks, shape
  (frame,36,16,24), order x,z,y, normalized by n₀ = 2 × 10¹⁹ m⁻³.
  `quarters.f64` carries the three extra means inside each complete
  interval, with the same layout. `modes.csv` gives separate k7 and k11
  amplitude diagnostics. `cuts.f64` and `edge.f64` use the
  [earlier midplane and inner layouts](../inner/REPRODUCE.md).
- `origin.f64`: computed initial potential. `fields.f64`: subsequent
  pairs of charge and potential, shape (save,2,36,16,24,8). Potential
  units 100 V. Node bits x+2y+4z. The [independent field check](../../../../e1/gyrofluid/twist/fields.py)
  assembles real-space Q1 planes with free ends and periodic y, applies
  the prescribed interpolation, and compares all nodes. Check charge
  and field energy integrals, inner nodal values and midplane means.
  Full higher-dimensional coefficient states are not retained at
  successful endpoints. Refusals and timeouts retain the complete
  declined proposal or last accepted state, respectively.

## Reading the comparisons

Only aggregate results are public. Keep the generated trace, stop,
intervention, parent and any example tables private. Check the other
main tables against the corresponding CSVs here. Rebuild the static,
tendency and jump tables separately. Floating-point digits can differ
across toolchains.

For the field jump subtract the two traces at each point **before**
the Fourier transform. An initial check of the opposite order found
a difference of 1.11 × 10⁻¹⁸ in normalized potential at a nearly
continuous node. The audit now compares orders at 64 machine epsilons
times the sum of input trace maxima per node. The largest absolute
difference over 150 available non-origin sign pairs was 1.61 × 10⁻¹⁵ V
or less. This cross-check does not enter the density tests.

The [paired reduction](../../../../e1/gyrofluid/twist/compare.py)
uses the actual half-difference of the two density arrays. Remove the
mean in each y ring and normalize the Fourier transform by 24. A mode
vector a has RMS √(2 mean |a|²) over x,z, except at Nyquist, counted once.
Divide by the measured initial RMS. The even error and odd RMS include
zonal terms. Neither phase rotation nor spatial shifting enters a gate.

`usable` requires C replication and isolation across **all** settings
for that arm and mode. `available` refers to both signs; if only the
cold control is missing, report raw signed amplitudes with no even
error or decision. A blank ratio is unavailable, not zero. Missing
quarters are not estimates. `gain_vs_C` compares at fixed seed, step,
mode and clock. `target_vs_C` refers to the kinetic-peak *mode in the
fluid*, not a ratio to a kinetic measurement. A failed gate takes
precedence over the numerical size of a raw ratio.
