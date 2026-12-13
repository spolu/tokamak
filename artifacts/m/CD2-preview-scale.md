# Scaling alone: small gains, mixed across seeds

**C2.0 beat D2.0 on both seeds.** Against their own smaller baselines, C and D each improved on only one of two seeds.

| Profile error ↓ | M-1 baseline | Scaled | Error reduction | Seed wins vs baseline |
|---|---:|---:|---:|---:|
| C · Fourier | 0.41090 | **0.41040** | 0.12% | 1/2 |
| D · Attention | 0.41732 | **0.41511** | 0.53% | 1/2 |

C2.0 had **1.13% less error than D2.0**. Its NRMSE advantage was 0.00471 (95% paired shot interval: 0.00353–0.00591).

When the initial profile was observed, both models improved on both seeds: C by **1.58%**, D by **0.79%**. Neither consistently improved heating peak error.

**Preliminary:** 1,257 validation shots, seeds 17 and 18. The interval measures shot variation, not retraining uncertainty. Scaled models had a 26-epoch cap versus 30 for M-1.

**Next:** three-seed scale results around 23:45 CET, magnetic geometry around 00:45.
