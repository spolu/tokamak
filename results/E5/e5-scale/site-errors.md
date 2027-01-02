# Cold and warm site errors

[Six scores per fit](site-summary.csv) · [Window details including 800–998 µs](site-errors.csv) · [Run support](site-errors-by-run.csv)

Mean normalized absolute errors over the same final 100 frames. Lower is better. Counts show usable runs out of 16. Validation MSE always covers all 16.

At each site, divide each absolute model–Gkeyll difference by the mean absolute Gkeyll value across all 16 runs for that quantity. Average nₑ, Tₑ, Tᵢ, turbulent Γ, Qₑ and Qᵢ equally, then average runs. A gap is never zero.

## All usable runs

| Model | Validation MSE | Cold Edge Error | Cold Separatrix Error | Cold SOL Error | Warm Edge Error | Warm Separatrix Error | Warm SOL Error |
|---|---:|---:|---:|---:|---:|---:|---:|
| mo-d | 0.004931 | 0.4464 (16/16) | 0.6936 (16/16) | 0.6006 (16/16) | 0.1724 (16/16) | 0.2733 (16/16) | 0.2822 (16/16) |
| scale-l | 0.003782 | 0.4504 (16/16) | 0.6236 (16/16) | 0.5472 (16/16) | 0.1460 (16/16) | 0.2354 (16/16) | 0.2097 (16/16) |
| scale-xl | 0.003011 | 0.3679 (16/16) | 0.4637 (16/16) | 0.4350 (16/16) | 0.1069 (16/16) | 0.1806 (16/16) | 0.1545 (16/16) |

## Same runs across models per site and start

| Model | Validation MSE | Cold Edge Error | Cold Separatrix Error | Cold SOL Error | Warm Edge Error | Warm Separatrix Error | Warm SOL Error |
|---|---:|---:|---:|---:|---:|---:|---:|
| mo-d | 0.004931 | 0.4464 (16/16) | 0.6936 (16/16) | 0.6006 (16/16) | 0.1724 (16/16) | 0.2733 (16/16) | 0.2822 (16/16) |
| scale-l | 0.003782 | 0.4504 (16/16) | 0.6236 (16/16) | 0.5472 (16/16) | 0.1460 (16/16) | 0.2354 (16/16) | 0.2097 (16/16) |
| scale-xl | 0.003011 | 0.3679 (16/16) | 0.4637 (16/16) | 0.4350 (16/16) | 0.1069 (16/16) | 0.1806 (16/16) | 0.1545 (16/16) |
