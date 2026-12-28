# H100-02 · direct diffusion in evolution

[Fixed protocol](../EVOLUTION.md) · [kernel](../diffusion.cuh) · [audit](audit.csv)

**Target: ≤330 H100 loop seconds per simulated µs.** Both arms use stock flux grids. Eight same-device pairs, four in each order.

[Round 1](trials.csv): **399.32 → 330.98 s/µs**, four stock and four direct runs on different GPUs, all reaching frame 506. Diffusion fell from 95.20 to 56.48 ms/RHS across both species. The same-GPU crossover and endpoint checks are pending. Do not treat this round as the final paired result.

## Shadow check

**824/824 diffusion calls matched bitwise** across eight GPUs, 96 accepted updates and 412 RHS evaluations including retries. Each comparison covered both complete additive RHS and CFL arrays. Each required finite values and a nontrivial change. Both species used the direct kernel to advance. Maximum initial field relative L2 against E3: 7.40×10⁻¹⁵. Audit copying, duplicate kernels and comparisons are absent from timed trials. Do not benchmark using `audit.csv`.
