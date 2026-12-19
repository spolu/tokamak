# E2d big run · FAFT zero-shift

19 December 2026 · [Protocol](../../../PROTOCOL.md#e2--fourier-vs-attention) · [First round](../../E2/README.md) · [Training code](../../../e1/forecast/big.py)

**One million sampled next-frame targets per model, not one million optimizer updates.** Two independent fits from scratch. No continuation of the 200k model's decayed learning rate. No curriculum or multi-step training.

| Size | Parameters | Width | Inner width | Heads (time, radius, parallel) | Fourier groups |
|---|---:|---:|---:|---:|---:|
| M | 3,615,240 | 192 | 96 | 6 each | 3 × 32 |
| L | 9,711,752 | 320 | 160 | 10 each | 5 × 32 |

Keep six blocks, 32 channels per temporal head, 16 per spatial head, a 4× feed-forward expansion and all seven binormal frequencies. Both sizes connect closed endpoints at the same binormal position (Δ = 0); open lines receive no extra connection. M uses the original [FAFT zero-shift](../FAFT.md) model, not its trained weights.

- **Inputs:** same train32 and validation16 runs, 32-frame eligibility, four visible frames, frozen training transforms and direct standardized `moment9` feedback. Same ordered draws until either fit stops. No sealed tests.
- **Optimization:** seed 17, physical batch 4, H=1. Up to 250,000 AdamW updates (5× the previous schedule). Keep 2% linear warmup, now 5,000 updates to 0.0003; then cosine to 0.00003. Weight decay 0.01. BF16 autocast, FP32 parameters and loss. Two discarded capacity checks before resetting the seed. No gradient accumulation or recomputation.
- **Measurement:** log each update in 500-update fragments. Every 10k targets save a recovery checkpoint and score fixed windows (512 train, 256 validation). Every 100k targets score all 26,102 train and 12,144 validation reset origins. Also score four free predictions over 12,096 validation origins, for evaluation only. Average standardized MSE over cells and fields within each run, then weight runs equally.
- **Early stopping:** stop each fit independently when three consecutive full reset validation MSEs each exceed the previous best by more than 1%. A flat curve, one spike or a rise in monitored or rollout loss alone cannot trigger a stop. Earliest stop: 400k targets. Keep the best full reset checkpoint (earlier on ties) and the actual last checkpoint. Report the stopping reason and compare both models only at observed budgets.
- **Storage:** private checkpoint and evidence prefixes `e2/big-01/m/` and `e2/big-01/l/`. Keep public results aggregate. Budget includes the existing campaign and any idle sibling GPU. Require independent cloud shutdown, verified off-host outputs and exact resource cleanup.
