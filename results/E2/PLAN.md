# E2 · Matched next-frame forecasts and Axial-T width scan

19 December 2026 · [Protocol](../../PROTOCOL.md#e2--fourier-vs-attention) · [Frozen E1 reference](../E1/reference.json) · [Models](../../e1/forecast/comparison.py) · [Mixers](../../e1/forecast/mixers.py)

**H=1 only.** No curriculum. Change either width or the spatial mixer, never both. The [E1 decision](../E1/closeout.md#why-h1-only) concerns the training loss, not the length of an evaluation. This comparison scores four free forecasts, not transport fidelity.

| Job | Variant | Width / temporal heads | Trainable real scalars |
|---|---|---:|---:|
| small | Axial-T | 96 / 3 | 924,648 |
| reference · reuse | Axial-T | 192 / 6 | 3,618,696 |
| large | Axial-T | 320 / 10 | 9,963,272 |
| xl | Axial-T | 544 / 17 | 28,635,688 |
| local | Local-T | 192 / 6 | 3,618,696 |
| fno | FNO-T | 192 / 6 | 3,578,760 |
| afno | AFNO-T | 192 / 6 | 3,609,480 |
| faft | Field-Aligned Fourier Transformer | 192 / 6 | 3,615,240 |
| faft-zero | FAFT zero-shift · same hybrid, Δ = 0 on closed lines | 192 / 6 | 3,615,240 |

## Common conditions

- **200,000 sampled targets** per model. The same 32 training and 16 validation runs, seed 17, physical batch 4, 50,000 AdamW updates and 1,000 warmup updates. Same cosine decay from 0.0003 to 0.00003, weight decay 0.01, BF16 autocast, FP32 parameters and loss. Two disposable capacity updates, then reset seeds. No gradient accumulation, recomputation or silent substitutions.
- Require 32 consecutive historical frames and all needed targets. Expose only the most recent **four** frames. No clipping, masking or test data. Match the E1 training sampler, transformations, geometry inputs and nine-field target. Verify checkpoint sampler states against E1. Initialize each new fit from scratch. Same-width alternatives reuse the reference initialization of the encoder, decoder, temporal attention and feed-forward layers, not learned weights.
- Log every update. Checkpoint and score 512 fixed train and 256 fixed validation windows every 4k examples. Full evaluations at 40k, 100k and 200k; select minimum full reset validation MSE, ties to earlier checkpoints. Report endpoints separately. Compare +2 µs reset on 12,144 validation origins, four-step mean and +8 µs on 12,096. Match measured training minutes as well as examples, distinguishing H100 PCIe and SXM. No extrapolation.
- Keep six blocks, head dimension 32 for temporal attention and MLP expansion four. Scale width in the three Axial-T controls. Change spatial mixing only in the five near-parameter-matched alternatives (within 1.2% of reference). Do not reinterpret a parameter match as equal compute.

## Spatial choices made before fitting

- **Local-T:** share the reference projections and mask each spatial line to distance ≤ 1, without cyclic neighbors. A single block can use a 3 × 3 × 3 neighborhood. A difference measures the benefit of direct distant connections, not a physical closure.
- **FNO-T:** 192 → 32 → 192. Retain 64 independent maps: real DC plus 63 low-frequency conjugate pairs, excluding Nyquist planes. Rank by squared integer wavenumber, lexicographic ties. The inverse reconstructs both signs. This avoids unused imaginary DC weights. The plain 3D FFT assumes circular boundaries even along x and z.
- **AFNO-T:** four independent complex 48 → 192 → 48 MLPs shared over all bins of a 3D real FFT. Apply GELU to real and imaginary parts separately. Take the real inverse. Both Fourier mixers operate independently on each frame in FP32, not over time.
- **[FAFT](../E2d/FAFT.md):** width 96 internally, all seven binormal bins, endpoint keys and values only on closed lines. Shift the opposite end by the analytical patch-center phase (cosine at Nyquist). The zero-shift control retains exactly the same weights, endpoint masks and open-line treatment. Absolute positions and finite patch widths still limit equivariance.

## Execution

One independent fit per H100, not distributed optimization. Share only read-only staging within a node. Use available single- and multi-GPU instances or run in waves. Require independent cloud power-off before GPU startup, bounded leases, verified private storage and complete temporary-resource cleanup. Do not retry completed jobs. The €500 campaign ceiling includes earlier work, taxes and storage allowances. Large artifacts remain private under `e2/matched-01/<job>/`.

[Tests](../../e1/tests/test_comparison.py) cover sizes, masks, real reconstruction, harmonic and Nyquist shifts, open lines, causality and gradients. E3's 200 µs physical evaluation is separate.
