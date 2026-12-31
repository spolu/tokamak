# Cold and warm site errors

[Six scores per fit](site-summary.csv) · [Window details including 800–998 µs](site-errors.csv) · [Run support](site-errors-by-run.csv)

Mean normalized absolute errors over the same final 100 frames. Lower is better. Counts show usable runs out of 16. Validation MSE always covers all 16.

At each site, divide each absolute model–Gkeyll difference by the mean absolute Gkeyll value across all 16 runs for that quantity. Average nₑ, Tₑ, Tᵢ, turbulent Γ, Qₑ and Qᵢ equally, then average runs. A gap is never zero.

## All usable runs

| Model | Validation MSE | Cold Edge Error | Cold Separatrix Error | Cold SOL Error | Warm Edge Error | Warm Separatrix Error | Warm SOL Error |
|---|---:|---:|---:|---:|---:|---:|---:|
| m222 | 0.004926 | 0.5295 (16/16) | 0.4770 (16/16) | 0.6073 (16/16) | 0.2180 (16/16) | 0.2896 (16/16) | 0.2522 (16/16) |
| m122 | 0.004306 | 0.3950 (16/16) | 0.8438 (15/16) | 0.4237 (9/16) | 0.2310 (16/16) | 0.3741 (16/16) | 0.2695 (15/16) |
| mo-c | 0.004336 | 0.5859 (16/16) | 0.7091 (16/16) | 0.6462 (14/16) | 0.1473 (16/16) | 0.2771 (16/16) | 0.2949 (15/16) |
| mo-e | 0.004353 | 0.5535 (16/16) | 0.9276 (15/16) | 1.0089 (16/16) | 0.1954 (16/16) | 0.3489 (16/16) | 0.2735 (16/16) |

## Same runs across models per site and start

| Model | Validation MSE | Cold Edge Error | Cold Separatrix Error | Cold SOL Error | Warm Edge Error | Warm Separatrix Error | Warm SOL Error |
|---|---:|---:|---:|---:|---:|---:|---:|
| m222 | 0.004926 | 0.5295 (16/16) | 0.4831 (15/16) | 0.3971 (7/16) | 0.2180 (16/16) | 0.2896 (16/16) | 0.2221 (14/16) |
| m122 | 0.004306 | 0.3950 (16/16) | 0.8438 (15/16) | 0.3410 (7/16) | 0.2310 (16/16) | 0.3741 (16/16) | 0.2453 (14/16) |
| mo-c | 0.004336 | 0.5859 (16/16) | 0.7477 (15/16) | 0.7281 (7/16) | 0.1473 (16/16) | 0.2771 (16/16) | 0.3050 (14/16) |
| mo-e | 0.004353 | 0.5535 (16/16) | 0.9276 (15/16) | 0.7101 (7/16) | 0.1954 (16/16) | 0.3489 (16/16) | 0.2518 (14/16) |
