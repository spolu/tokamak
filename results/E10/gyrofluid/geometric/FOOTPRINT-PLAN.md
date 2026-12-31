# E10 · Failure footprint (supplementary diagnostic)

After the initial rate result, before seeing new trajectories. Freeze
privately during transfer/preflight; publish alongside the results.
The previous panel failed at the limiter, but the first bad point
does not tell us whether this is a localized perturbation failure or
a broad failure of the background.

For every seeded temperature/density stop at a Gauss point take the
entire y ring at the same species, x, z and local Gauss index in
the failed stage. Count all nonphysical Gauss points on that ring.
Also form the **conserved-variable** y average. Check admissibility
of that average independently, without clipping or averaging
temperatures. Compare to the previous matched limiter computation.
A bad ring-mean state cannot arise only from the threshold being
crossed at a single Fourier trough on top of a physically admissible
ring mean. A good mean does not prove a physical fluctuation caused
the failure. A failed stage is not a forecast or an additional saved
time. Report shape/grid and arm, both steps, and rejected/completed
exceptions. Distinguish Gauss-index averages from y-cell averages
over both y Gauss branches. Also report the mean of both branches.
No adjustment of solver, stop rules or endpoints.
