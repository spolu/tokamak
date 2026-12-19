# E2d · 2× FAFT zero-shift schedule

19 December 2026 · [Protocol](../../../PROTOCOL.md#e2--fourier-vs-attention) · [5× schedule](../big/PLAN.md) · [Code](../../../e1/forecast/big.py)

**400,000 sampled next-frame targets per size, 100,000 optimizer updates.** Three independent scratch fits. This is twice the original 200k target budget, not 400k updates or a truncation of the ongoing 1M fits.

| Size | Parameters | Width / spatial width | Temporal / spatial heads | GPU |
|---|---:|---:|---:|---|
| M | 3,615,240 | 192 / 96 | 6 / 6 | H100 SXM |
| L | 9,711,752 | 320 / 160 | 10 / 10 | H100 SXM |
| XL | 28,049,704 | 544 / 288 | 17 / 18 | H100 PCIe |

Use the same [FAFT zero-shift](../FAFT.md) models, seed 17, initial weights, ordered targets, train32 transforms and 16 validation runs as the 5× fits. Require 32 frames of history, expose four, predict one. Physical batch four. No clipping, masking, gradient accumulation, recomputation or sealed tests.

- **Learning rate:** AdamW, weight decay 0.01. Warm up linearly for 2,000 updates (2%), then cosine decay from 0.0003 to 0.00003 over the remaining 98,000 updates. The 5× schedule warms up for 5,000 updates and is still decaying at 400k targets.
- **Monitoring:** record every update. Checkpoint and score fixed windows every 10k targets. Full evaluations at 100k, 200k, 300k and 400k. Select minimum full reset validation MSE, ties to earlier checkpoints. The same three-check deterioration rule cannot stop a 2× fit before its endpoint.
- **Comparison:** report the actual 400k endpoints against each model's 5× checkpoint at 400k separately from the best full checkpoints. Use 12,144 validation origins for next-frame reset, 12,096 for the four-step free mean and fourth step (+8 µs). Weight runs equally. No multi-step training.
- **Execution:** one process per GPU. Reserve both siblings for the duration of a shared node. Independent provider shutdown guard, private immutable outputs at `e2/double-01/{m,l,xl}/`, verify before cleanup. All runs count toward the same €1,000 campaign ceiling.
