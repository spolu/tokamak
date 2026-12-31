# Cold and warm site errors

[Six scores per fit](site-summary.csv) · [Window details including 800–998 µs](site-errors.csv) · [Run support](site-errors-by-run.csv)

Mean normalized absolute errors over the same final 100 frames. Lower is better. Counts show usable runs out of 16. Validation MSE always covers all 16.

At each site, divide each absolute model–Gkeyll difference by the mean absolute Gkeyll value across all 16 runs for that quantity. Average nₑ, Tₑ, Tᵢ, turbulent Γ, Qₑ and Qᵢ equally, then average runs. A gap is never zero.

## All usable runs

| Model | Validation MSE | Cold Edge Error | Cold Separatrix Error | Cold SOL Error | Warm Edge Error | Warm Separatrix Error | Warm SOL Error |
|---|---:|---:|---:|---:|---:|---:|---:|
| m222 | 0.004926 | 0.5295 (16/16) | 0.4770 (16/16) | 0.6073 (16/16) | 0.2180 (16/16) | 0.2896 (16/16) | 0.2522 (16/16) |
| m122 | 0.004306 | 0.3950 (16/16) | 0.8438 (15/16) | 0.4237 (9/16) | 0.2310 (16/16) | 0.3741 (16/16) | 0.2695 (15/16) |

## Same runs across models per site and start

| Model | Validation MSE | Cold Edge Error | Cold Separatrix Error | Cold SOL Error | Warm Edge Error | Warm Separatrix Error | Warm SOL Error |
|---|---:|---:|---:|---:|---:|---:|---:|
| m222 | 0.004926 | 0.5295 (16/16) | 0.4831 (15/16) | 0.4834 (9/16) | 0.2180 (16/16) | 0.2896 (16/16) | 0.2424 (15/16) |
| m122 | 0.004306 | 0.3950 (16/16) | 0.8438 (15/16) | 0.4237 (9/16) | 0.2310 (16/16) | 0.3741 (16/16) | 0.2695 (15/16) |
