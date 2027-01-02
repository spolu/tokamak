# Cold and warm site errors

[Six scores per fit](site-summary.csv) · [Window details including 800–998 µs](site-errors.csv) · [Run support](site-errors-by-run.csv)

Mean normalized absolute errors over the same final 100 frames. Lower is better. Counts show usable runs out of 16. Validation MSE always covers all 16.

At each site, divide each absolute model–Gkeyll difference by the mean absolute Gkeyll value across all 16 runs for that quantity. Average nₑ, Tₑ, Tᵢ, turbulent Γ, Qₑ and Qᵢ equally, then average runs. A gap is never zero.

## All usable runs

| Model | Validation MSE | Cold Edge Error | Cold Separatrix Error | Cold SOL Error | Warm Edge Error | Warm Separatrix Error | Warm SOL Error |
|---|---:|---:|---:|---:|---:|---:|---:|
| m222 | 0.004926 | 0.5295 (16/16) | 0.4770 (16/16) | 0.6073 (16/16) | 0.2180 (16/16) | 0.2896 (16/16) | 0.2522 (16/16) |
| mr-010 | 0.004931 | 0.5695 (16/16) | 0.5931 (16/16) | 0.8262 (16/16) | 0.1787 (16/16) | 0.2554 (16/16) | 0.4718 (16/16) |
| mr-030 | 0.004935 | 0.5190 (16/16) | 0.8154 (14/16) | 0.7288 (15/16) | 0.1717 (16/16) | 0.2910 (16/16) | 0.3484 (16/16) |
| mo-d | 0.004931 | 0.4464 (16/16) | 0.6936 (16/16) | 0.6006 (16/16) | 0.1724 (16/16) | 0.2733 (16/16) | 0.2822 (16/16) |

## Same runs across models per site and start

| Model | Validation MSE | Cold Edge Error | Cold Separatrix Error | Cold SOL Error | Warm Edge Error | Warm Separatrix Error | Warm SOL Error |
|---|---:|---:|---:|---:|---:|---:|---:|
| m222 | 0.004926 | 0.5295 (16/16) | 0.4718 (14/16) | 0.5922 (15/16) | 0.2180 (16/16) | 0.2896 (16/16) | 0.2522 (16/16) |
| mr-010 | 0.004931 | 0.5695 (16/16) | 0.5528 (14/16) | 0.7981 (15/16) | 0.1787 (16/16) | 0.2554 (16/16) | 0.4718 (16/16) |
| mr-030 | 0.004935 | 0.5190 (16/16) | 0.8154 (14/16) | 0.7288 (15/16) | 0.1717 (16/16) | 0.2910 (16/16) | 0.3484 (16/16) |
| mo-d | 0.004931 | 0.4464 (16/16) | 0.7306 (14/16) | 0.5791 (15/16) | 0.1724 (16/16) | 0.2733 (16/16) | 0.2822 (16/16) |
