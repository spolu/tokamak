# Cold and warm site errors

[Six scores per fit](site-summary.csv) · [Window details including 800–998 µs](site-errors.csv) · [Run support](site-errors-by-run.csv)

Mean normalized absolute errors over the same final 100 frames. Lower is better. Counts show usable runs out of 16. Validation MSE always covers all 16.

At each site, divide each absolute model–Gkeyll difference by the mean absolute Gkeyll value across all 16 runs for that quantity. Average nₑ, Tₑ, Tᵢ, turbulent Γ, Qₑ and Qᵢ equally, then average runs. A gap is never zero.

## All usable runs

| Model | Validation MSE | Cold Edge Error | Cold Separatrix Error | Cold SOL Error | Warm Edge Error | Warm Separatrix Error | Warm SOL Error |
|---|---:|---:|---:|---:|---:|---:|---:|
| m222 | 0.004926 | 0.5295 (16/16) | 0.4770 (16/16) | 0.6073 (16/16) | 0.2180 (16/16) | 0.2896 (16/16) | 0.2522 (16/16) |
| mf-f | 0.004770 | 0.6597 (16/16) | 1.0875 (16/16) | 0.5786 (16/16) | 0.0982 (16/16) | 0.2805 (16/16) | 0.2907 (16/16) |
| mo-d | 0.004931 | 0.4464 (16/16) | 0.6936 (16/16) | 0.6006 (16/16) | 0.1724 (16/16) | 0.2733 (16/16) | 0.2822 (16/16) |
| mk-k | 0.004734 | 0.8883 (16/16) | 0.6624 (16/16) | 0.7137 (16/16) | 0.1265 (16/16) | 0.3428 (16/16) | 0.2441 (16/16) |
| mk-l | 0.004783 | 0.6152 (16/16) | 0.7143 (16/16) | 0.5837 (16/16) | 0.1251 (16/16) | 0.1965 (16/16) | 0.2265 (16/16) |
| stepwise-FD | 0.004331 | 0.3133 (16/16) | 0.4699 (16/16) | 0.3493 (15/16) | 0.1392 (16/16) | 0.2237 (16/16) | 0.1939 (16/16) |

## Same runs across models per site and start

| Model | Validation MSE | Cold Edge Error | Cold Separatrix Error | Cold SOL Error | Warm Edge Error | Warm Separatrix Error | Warm SOL Error |
|---|---:|---:|---:|---:|---:|---:|---:|
| m222 | 0.004926 | 0.5295 (16/16) | 0.4770 (16/16) | 0.5864 (15/16) | 0.2180 (16/16) | 0.2896 (16/16) | 0.2522 (16/16) |
| mf-f | 0.004770 | 0.6597 (16/16) | 1.0875 (16/16) | 0.5996 (15/16) | 0.0982 (16/16) | 0.2805 (16/16) | 0.2907 (16/16) |
| mo-d | 0.004931 | 0.4464 (16/16) | 0.6936 (16/16) | 0.5781 (15/16) | 0.1724 (16/16) | 0.2733 (16/16) | 0.2822 (16/16) |
| mk-k | 0.004734 | 0.8883 (16/16) | 0.6624 (16/16) | 0.7380 (15/16) | 0.1265 (16/16) | 0.3428 (16/16) | 0.2441 (16/16) |
| mk-l | 0.004783 | 0.6152 (16/16) | 0.7143 (16/16) | 0.6068 (15/16) | 0.1251 (16/16) | 0.1965 (16/16) | 0.2265 (16/16) |
| stepwise-FD | 0.004331 | 0.3133 (16/16) | 0.4699 (16/16) | 0.3493 (15/16) | 0.1392 (16/16) | 0.2237 (16/16) | 0.1939 (16/16) |
