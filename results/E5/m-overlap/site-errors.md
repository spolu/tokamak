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
| mo-d | 0.004931 | 0.4464 (16/16) | 0.6936 (16/16) | 0.6006 (16/16) | 0.1724 (16/16) | 0.2733 (16/16) | 0.2822 (16/16) |
| mo-fcn3 | 0.011266 | — (0/16) | — (0/16) | 0.6744 (4/16) | 1.0376 (3/16) | 0.5307 (2/16) | — (0/16) |

## Same runs across models per site and start

| Model | Validation MSE | Cold Edge Error | Cold Separatrix Error | Cold SOL Error | Warm Edge Error | Warm Separatrix Error | Warm SOL Error |
|---|---:|---:|---:|---:|---:|---:|---:|
| m222 | 0.004926 | — (0/16) | — (0/16) | — (0/16) | 0.0855 (3/16) | 0.2025 (2/16) | — (0/16) |
| m122 | 0.004306 | — (0/16) | — (0/16) | — (0/16) | 0.1250 (3/16) | 0.2897 (2/16) | — (0/16) |
| mo-c | 0.004336 | — (0/16) | — (0/16) | — (0/16) | 0.0769 (3/16) | 0.2778 (2/16) | — (0/16) |
| mo-e | 0.004353 | — (0/16) | — (0/16) | — (0/16) | 0.1273 (3/16) | 0.2106 (2/16) | — (0/16) |
| mo-d | 0.004931 | — (0/16) | — (0/16) | — (0/16) | 0.1070 (3/16) | 0.1445 (2/16) | — (0/16) |
| mo-fcn3 | 0.011266 | — (0/16) | — (0/16) | — (0/16) | 1.0376 (3/16) | 0.5307 (2/16) | — (0/16) |
