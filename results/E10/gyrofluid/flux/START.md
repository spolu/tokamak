# Implementation checks · no time evolution

The three inputs are byte-identical to [N](../node/STARTS.md): geometry,
measured-slope NT state, and clock file. The [input builder](../../../../e1/gyrofluid/flux/panel.py)
checks those against the authenticated prior result and original packet
construction. Only 8.0012359354 → 10.0011989726 µs is used. No data from
the measured endpoint enter the solver.

A zero-duration invocation on each of the eight arms evaluated the
initial state and one density RHS. Every state passed the initial full
and active screens. The potential, density, x0 and midplane samples
matched archived N (absolute tolerance 3 × 10⁻¹⁰ in normalized units plus
10⁻¹⁰ relative). The sum of 50 separately computed electron density terms
matched the assembled cell-mean RHS to <3.1 × 10⁻¹⁴ in normalized units,
across x0 and x1, all y,z and arms. Only the prescribed face terms
changed. The X−N change matched (I−N)+(O−N); M−N matched (X−N)+(Y−N).
These equalities are at the common origin, **not** predictions of linear
superposition at the endpoint.

The [tests](../../../../e1/tests/test_flux_panel.py) cover face assignment,
the product identity on random polynomials, accepted-step accounting,
roster, clock and terminal-file constraints. Clang portable and Ubuntu
24.04 GCC 13.3 / FFTW builds passed. The [ledger](../../../../e1/gyrofluid/flux/budget.hpp)
uses the difference of two trace constructions, not the analytic increment
used in the [evolution kernel](../../../../e1/gyrofluid/spatial/dg.hpp).
