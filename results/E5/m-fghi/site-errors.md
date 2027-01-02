# Cold and warm site errors

[Six scores per fit](site-summary.csv) · [Window details including 800–998 µs](site-errors.csv) · [Run support](site-errors-by-run.csv)

Mean normalized absolute errors over the same final 100 frames. Lower is better. Counts show usable runs out of 16. Validation MSE always covers all 16.

At each site, divide each absolute model–Gkeyll difference by the mean absolute Gkeyll value across all 16 runs for that quantity. Average nₑ, Tₑ, Tᵢ, turbulent Γ, Qₑ and Qᵢ equally, then average runs. A gap is never zero.

## All usable runs

| Model | Validation MSE | Cold Edge Error | Cold Separatrix Error | Cold SOL Error | Warm Edge Error | Warm Separatrix Error | Warm SOL Error |
|---|---:|---:|---:|---:|---:|---:|---:|
| m222 | 0.004926 | 0.5295 (16/16) | 0.4770 (16/16) | 0.6073 (16/16) | 0.2180 (16/16) | 0.2896 (16/16) | 0.2522 (16/16) |
| mf-f | 0.004770 | 0.6597 (16/16) | 1.0875 (16/16) | 0.5786 (16/16) | 0.0982 (16/16) | 0.2805 (16/16) | 0.2907 (16/16) |
| mf-g | 0.006619 | 1.1145 (16/16) | 0.7424 (16/16) | 0.7613 (16/16) | 0.1892 (16/16) | 0.3858 (16/16) | 0.1824 (16/16) |
| mf-h | 0.004936 | 0.4976 (16/16) | 0.5516 (16/16) | 0.8475 (16/16) | 0.2205 (16/16) | 0.3727 (15/16) | 0.6401 (16/16) |
| mf-i | 0.004924 | 0.5467 (16/16) | 0.4730 (16/16) | 0.5735 (13/16) | 0.1824 (16/16) | 0.2796 (16/16) | 0.2982 (16/16) |

## Same runs across models per site and start

| Model | Validation MSE | Cold Edge Error | Cold Separatrix Error | Cold SOL Error | Warm Edge Error | Warm Separatrix Error | Warm SOL Error |
|---|---:|---:|---:|---:|---:|---:|---:|
| m222 | 0.004926 | 0.5295 (16/16) | 0.4770 (16/16) | 0.6231 (13/16) | 0.2180 (16/16) | 0.2654 (15/16) | 0.2522 (16/16) |
| mf-f | 0.004770 | 0.6597 (16/16) | 1.0875 (16/16) | 0.6398 (13/16) | 0.0982 (16/16) | 0.2909 (15/16) | 0.2907 (16/16) |
| mf-g | 0.006619 | 1.1145 (16/16) | 0.7424 (16/16) | 0.8424 (13/16) | 0.1892 (16/16) | 0.4034 (15/16) | 0.1824 (16/16) |
| mf-h | 0.004936 | 0.4976 (16/16) | 0.5516 (16/16) | 0.9086 (13/16) | 0.2205 (16/16) | 0.3727 (15/16) | 0.6401 (16/16) |
| mf-i | 0.004924 | 0.5467 (16/16) | 0.4730 (16/16) | 0.5735 (13/16) | 0.1824 (16/16) | 0.2805 (15/16) | 0.2982 (16/16) |
