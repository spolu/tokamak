# E10-C8-X1 · Historical cross-device check

[Hardware amendment](HARDWARE.md) · [Plan](PLAN.md)

The [earlier H100 attempt](../../../E3/paired-restarts.md) stopped before advancement, but retained the two unchanged negative-δ starts. [All four comparisons](starts.csv) with the two L40S starts at the same clock agree closely: maximum relative cell-mean differences 3.00 × 10⁻¹⁵ for the eight moments, 9.17 × 10⁻¹⁵ for potential and 1.70 × 10⁻¹⁴ for transverse electric drift. The y-mean binormal drift discrepancy was below 2.85 × 10⁻¹¹ m/s RMS. The H100 original-connection trace residual was below 1.25 × 10⁻¹², versus 1.62 under the alternative. [Reproduction](../../../../e10/c8_x1_hardware.py).

These are **archived unperturbed starts**, not X1 preflights. No corresponding unchanged H100 positive-δ start or H100 endpoint is available here. The check cannot certify the field solve on a perturbed state or the repeatability of a subsequent update.

[Parallel execution](../../../../e10/c8_x1_parallel.py) assigns the fixed arm order round-robin to the available devices. A [single-rank launcher](../../../../e10/c8_x1_exec.py) binds each process to its assigned physical GPU. At both starts, verify the live process-to-device mapping and all batch diagnostics before acknowledging any process. Require the complete eight-arm preflight receipt before launching the second pass.
