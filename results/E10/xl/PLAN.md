# E10 · FAFT XL 400k · transfer check

Exploratory analysis of one frozen seed. Decisions below follow inspection of the original XL weights, eight pilot training runs and their network derivatives, before scoring the rule on the 16 validation tails. The validation simulations are familiar from model development, not blind tests. No other fits, restarts or new data.

## Candidate

At outboard midplane cell 12 define `a = Ti,parallel`, `b = Ti,perpendicular` in eV, `D = mean(b−a)`, `G = cov(ni, vE,x)` and `Γ = ni (vE,x + b vgradB,i per eV)`. With `e` the elementary charge, the two signed contributions to ion conductive heat are `A = e/2 cov(a, Γ)` and `B = e cov(b, Γ)`. Use the E0 drift stencil, quadrature and joint binormal/time centering. Positive points outward.

Change coordinates to `Q = A+B` and `P = (2A−B)/3`. Then `A = P + Q/3`, `B = −P + 2Q/3` exactly. The question is whether **P ≈ C X**, with **X = e D G**. The factorization is a hypothesis, not an identity. It would predict the size of opposing contributions, not necessarily the sign of their sum.

## Discovery and checks

- Use `faft-zero-xl-400k`, not E4b or the 1M schedule. Within each run's final 200 frames (zero-based), use last inputs 23, 73, 123, 173 on the eight E0 pilots and 36, 86, 136, 186 on validation16. Four real inputs, one predicted frame. No target enters a probe.
- Differentiate P, X and Q with respect to each of the 42 binormal Fourier matrix gates, scaling the learned change from seed-17 initialization. Separately gate each of the 102 temporal heads' newest writes relative to self-only. Compare 16 matched random output rotations. Split derivatives into changes through E×B velocity and through the remaining fields. Do not equate patch frequencies with unaliased physical modes.
- For each pilot pool the 4 × 36 **nonzero** Fourier-bin derivatives. Take `sum(dX dP) / sum(dX²)` then the median across pilots: **C = 0.5691**. The full derivative includes changes in D. Also freeze **0.2298** for the scalar-temperature alternative `e mean(Ti) G`, **0.0696** for `Q/X` and **0.3511** for the P coefficient from the six DC bins. Use the rounded coefficients as printed. Check whether first-block DC and temporal block 2 head 9 (one-based), selected by pilot P sensitivity, recur on validation. Confirm derivatives by finite changes. Test direct temperature redistribution at constant ion density, flow and thermal energy to try to break the rule.
- Primary physical check: the last 200 frames of each validation run, split into 20 **non-overlapping 20 µs blocks**. Compare simultaneous P vs C X, and independently predict P over the **next** block using only the preceding block. Benchmark zero, persistence, the scalar-temperature alternative, replacing G by the signed mean Γ, and a centered local gradient estimate `−e G mean(ni) ∂xD / (3 ∂x mean(ni))`. Score Q separately. Check the same relation at edge cell 5 and SOL cell 26 as boundary tests. Report individual-run and equal-run errors, both geometry groups and signs. Future-block pairs overlap one another; no independent-window significance claims.

Reference: [Hoffmann et al., Eq. 12–13](https://arxiv.org/pdf/2605.01117v3#page=11) · [E10 protocol](../../../PROTOCOL.md#e10--extract-a-rule). A successful concurrent relation is not by itself a causal law or a profile-only closure. Replication across seeds and architectures and matched kinetic restarts remain necessary.
