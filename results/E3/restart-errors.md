# E3-2b · What separates the neural forecast from a Gkeyll restart?

**At +8 µs, fluctuations account for 95% and 84% of FAFT’s error at the two starts, but only 1.7% and 0.8% of the unchanged restarts’ error.** Each comparison uses the archived fields at the same physical time. A solver restart can have appreciable error in the binormal mean and still place the eddies correctly. The forecast error has a different spatial structure.

[Field errors, all 14 checkpoints](restart-errors.csv) · [Clocks and retries](restart-clocks.csv) · [Fluctuation correlations](restart-correlations.md) · [Design](paired-restarts.md) · [Code](restart_errors.py)

![Squared error against the original archive. Left: binormal mean. Right: fluctuations. Gkeyll restarts stay much closer to the archived fluctuations than FAFT at both origins.](restart-errors.png)

Each solver curve averages **errors**, not trajectories. The unchanged curve uses D0 and D1, not just D0 as in the [earlier matched forecast plot](restart-forecast.png). E+ and E− have opposite perturbations of amplitude 10⁻¹⁰ in the parallel-velocity slope of both species. FAFT here is the frozen zero-shift XL 1M forecast. It sees four frames of 3D moments and potential, not the solver’s full 5D kinetic state. The two 0.5 MW validation cases are not a population sample.

## Same initial state, same physical timestamps

For each field, let *d* be the difference of the cell means divided by the train32 standard deviation. At each radial and parallel cell, split *d* into its binormal mean and the residual. Their squared norms add exactly under uniform grid weighting. Average the nine standardized field errors equally. “Mean” here still varies with radius and parallel position; it is not the time average used in the transport scorecard.

| κ, δ | Lead (µs) | D vs archive: mean | D: fluctuations | FAFT vs archive: mean | FAFT: fluctuations |
|---|---:|---:|---:|---:|---:|
| 1.2, −0.15 | 2 | 2.074e−5 | 1.208e−7 | 0.002052 | 0.001026 |
| | 8 | 2.425e−4 | 4.166e−6 | 0.000574 | 0.01077 |
| | 16 | 3.210e−5 | 1.337e−6 | 0.002929 | 0.08225 |
| | 32 | 4.236e−5 | 5.582e−5 | 0.005222 | 0.1564 |
| 1.8, −0.60 | 2 | 1.193e−4 | 1.945e−6 | 0.002381 | 0.003258 |
| | 8 | 0.004661 | 3.944e−5 | 0.003034 | 0.01606 |
| | 16 | 0.001399 | 2.552e−5 | 0.004054 | 0.08802 |
| | 32 | 0.002911 | 1.587e−4 | 0.005958 | 0.1043 |

At κ = 1.8 and +8 µs, FAFT’s mean component is actually **smaller** than D’s, but its fluctuation error is about **407× larger**. At +32 µs, electron M1 alone accounts for 79.8% and 69.2% of total FAFT MSE at κ = 1.2 and 1.8. The striking difference between the two solver states also matters: by +32 µs the binormal mean contributes 43% and 95% of D’s error, respectively. Neither geometry isolates the effect of elongation.

### Does the perturbation dominate repeatability?

| κ | Lead (µs) | D0 vs D1 | D vs E (four pairs) | E+ vs E− | D vs archive | E vs archive |
|---|---:|---:|---:|---:|---:|---:|
| 1.2 | 2 | 2.626e−5 | 1.977e−5 | 3.738e−8 | 2.086e−5 | 2.445e−7 |
| | 8 | 5.302e−4 | 1.635e−4 | 1.008e−4 | 2.467e−4 | 9.748e−5 |
| | 32 | 2.451e−5 | 3.284e−5 | 2.655e−5 | 9.818e−5 | 9.759e−5 |
| 1.8 | 2 | 6.398e−5 | 8.732e−4 | 1.478e−4 | 1.212e−4 | 8.895e−4 |
| | 8 | 0.005442 | 0.003858 | 0.000268 | 0.004701 | 0.001542 |
| | 32 | 0.004250 | 0.002660 | 0.000150 | 0.003070 | 0.001603 |

Total standardized MSE. At κ = 1.8, all four D/E discrepancies exceed D0/D1 at +2 µs, but their range includes D0/D1 at +8 and +32 µs. At κ = 1.2, all four are smaller than D0/D1 at +8 µs. **There is no consistent separation at these two starts.** The four comparisons share branches, and E± are antithetic, not independent samples. Full-field MSE is not monotone. Neither these data nor the [correlations](restart-correlations.md) determine a Lyapunov exponent, a closure error or a noise floor to subtract from neural loss.

## Clocks, origin and execution audit

The low state uses the original E3-2 origin (frame 900). The high state shifts one frame earlier to 505 for kinetic support. The exact final leads were 31.997886 and 31.998484 µs. We standardized native DG cell means once; neural predictions were already standardized. The [CSV](restart-errors.csv) includes origin differences for the ten solver/archive pairs per state and all 16 nonzero leads for those pairs and 14 aligned neural continuations. No neural origin error was imputed.

Unchanged electron and ion coefficients were byte-identical across D0/D1. At the origin, the largest relative RMS mismatch with the archive among the eight moments was below 7.64e−13 for D and 2.93e−10 for E. Recomputing potential gave relative RMS differences of 1.69e−5 and 5.83e−5. Replaying a checkpoint also changes the adaptive step history. A target cap limits a proposed step to the remaining interval; an internal retry can shorten it further, so there may be more caps than output intervals.

| State | Branch | Accepted steps | Caps | Stage 2 / 3 retries | RHS calls | Solver h |
|---|---|---:|---:|---:|---:|---:|
| Low | D0 | 7,442 | 17 | 4,780 / 182 | 32,068 | 4.634 |
| | D1 | 7,444 | 18 | 4,772 / 177 | 32,053 | 4.631 |
| | E+ | 7,445 | 21 | 4,760 / 169 | 32,024 | 4.630 |
| | E− | 7,445 | 19 | 4,752 / 166 | 32,005 | 4.627 |
| High | D0 | 12,493 | 25 | 9,217 / 135 | 56,048 | 8.092 |
| | D1 | 12,505 | 26 | 9,210 / 128 | 56,063 | 8.102 |
| | E+ | 12,491 | 22 | 9,168 / 113 | 55,922 | 8.075 |
| | E− | 12,500 | 26 | 9,026 / 115 | 55,667 | 8.036 |

All eight used one SM89 binary on separate L40S workers. The [first H100 attempt](paired-restarts.md) accepted zero steps. After five L40S jobs completed, a failed handoff prevented **any** second-wave submission. Only the three outstanding branches ran in the final window. All eight finished before their respective 13 h limits. Solver wall time through the final output includes earlier frame acknowledgements. These are not end-to-end speed measurements.

Verified **136 DG frames, 79,765 accepted steps, 174 caps and 351,850 RHS calls**. Rechecked every cumulative log against its terminal log and every step against the target clock. All 312 objects (1,163,295,415 bytes) are durable under private logical prefix `e3/restarts-02/`, separate from `e3/restarts-01/` references and the failed-attempt evidence. Dedicated instances, volumes, IPs, security groups, recovery clones, snapshots and temporary watchdog identities were retired and checked. Estimated leases including guardians: initial attempt €25.24, CPU preparation €0.33, first five €76.30, final three €36.95; **€138.82** total, before tax, storage and ancillary costs. Receipt estimates include conservative parking times, not an invoice.

Reproduce from `e1/` with the verified low/high references and eight independently audited job folders. Without the two options, only redraw the plot from the CSV.

```sh
PYTHONPATH=.. uv run --locked --with matplotlib==3.11.2 python -m results.E3.restart_errors \
  --references REFERENCES --folders LOW_D0 LOW_D1 LOW_PLUS LOW_MINUS HIGH_D0 HIGH_D1 HIGH_PLUS HIGH_MINUS
```

Data: Hoffmann et al., [TCV Miller Geometry Parameter Scan](https://doi.org/10.5281/zenodo.20146930) · [Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff). Scientific, non-commercial review only.
