# H100-03 · direct diffusion plus smaller flux grids

[Fixed protocol](https://github.com/spolu/tokamak/blob/896bde0/gkeyll-gpu/COMBINED.md) · [audit](audit.csv) · [flux wrapper](../grid_live.cuh)

**Target: ≤330 H100 loop seconds per simulated µs.** Both arms use direct diffusion. Only the two collisionless CUDA launch sizes differ. Eight same-GPU pairs, four in each order. [Round 1](trials.csv): **332.83 → 320.20 s/µs** on four independent devices per arm. Transport fell from 52.83 to 45.83 ms/RHS. Paired speedups and endpoint checks require the reverse round.

## Live audit

**824/824 flux calls and 824/824 diffusion calls matched bitwise** across eight GPUs. Each process advanced with both changes for 12 accepted updates. We checked both species at every one of the 412 RHS evaluations, including retries. The grid audit checked complete flux and CFL buffers against original launches. The diffusion audit checked complete additive RHS and CFL buffers against generic DG. All arrays passed finiteness and nontrivial-output checks. Maximum initial relative L2 against the E3 restart: 8.39×10⁻¹⁵. No shadow operations enter the scored runs.
