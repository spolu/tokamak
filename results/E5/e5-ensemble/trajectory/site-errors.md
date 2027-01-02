# Cold and warm site errors

[Six scores per fit](site-summary.csv) · [Window details including 800–998 µs](site-errors.csv) · [Run support](site-errors-by-run.csv)

Mean normalized absolute errors over the same final 100 frames. Lower is better. Counts show usable runs out of 16. Validation MSE covers all 16 for controls only. Trajectory means have no forecast MSE.

Average signed physical estimates equally after diagnosis, before scoring. Require every member at each site and window. [Member diagnostics](member-diagnostics.csv) count runs where every member passed, not a gate on the mean. [Transport](available.csv) uses SI units at the separatrix. Heating compares 1 vs 0.1 MW at 800–998 µs (Ti, eV).

At each site, divide each absolute model–Gkeyll difference by the mean absolute Gkeyll value across all 16 runs for that quantity. Average nₑ, Tₑ, Tᵢ, turbulent Γ, Qₑ and Qᵢ equally, then average runs. A gap is never zero.

## All usable runs

| Model | Validation MSE | Cold Edge Error | Cold Separatrix Error | Cold SOL Error | Warm Edge Error | Warm Separatrix Error | Warm SOL Error |
|---|---:|---:|---:|---:|---:|---:|---:|
| m222 | 0.004926 | 0.5295 (16/16) | 0.4770 (16/16) | 0.6073 (16/16) | 0.2180 (16/16) | 0.2896 (16/16) | 0.2522 (16/16) |
| mf-f | 0.004770 | 0.6597 (16/16) | 1.0875 (16/16) | 0.5786 (16/16) | 0.0982 (16/16) | 0.2805 (16/16) | 0.2907 (16/16) |
| mf-i | 0.004924 | 0.5467 (16/16) | 0.4730 (16/16) | 0.5735 (13/16) | 0.1824 (16/16) | 0.2796 (16/16) | 0.2982 (16/16) |
| mo-d | 0.004931 | 0.4464 (16/16) | 0.6936 (16/16) | 0.6006 (16/16) | 0.1724 (16/16) | 0.2733 (16/16) | 0.2822 (16/16) |
| trajectory-AD | — | 0.4004 (16/16) | 0.5430 (16/16) | 0.5716 (16/16) | 0.1677 (16/16) | 0.2554 (16/16) | 0.2499 (16/16) |
| trajectory-FD | — | 0.3712 (16/16) | 0.7188 (16/16) | 0.4165 (16/16) | 0.1161 (16/16) | 0.2459 (16/16) | 0.2391 (16/16) |
| trajectory-AFID | — | 0.3417 (16/16) | 0.5115 (16/16) | 0.4109 (13/16) | 0.1340 (16/16) | 0.2229 (16/16) | 0.2184 (16/16) |

## Same runs across models per site and start

| Model | Validation MSE | Cold Edge Error | Cold Separatrix Error | Cold SOL Error | Warm Edge Error | Warm Separatrix Error | Warm SOL Error |
|---|---:|---:|---:|---:|---:|---:|---:|
| m222 | 0.004926 | 0.5295 (16/16) | 0.4770 (16/16) | 0.6231 (13/16) | 0.2180 (16/16) | 0.2896 (16/16) | 0.2522 (16/16) |
| mf-f | 0.004770 | 0.6597 (16/16) | 1.0875 (16/16) | 0.6398 (13/16) | 0.0982 (16/16) | 0.2805 (16/16) | 0.2907 (16/16) |
| mf-i | 0.004924 | 0.5467 (16/16) | 0.4730 (16/16) | 0.5735 (13/16) | 0.1824 (16/16) | 0.2796 (16/16) | 0.2982 (16/16) |
| mo-d | 0.004931 | 0.4464 (16/16) | 0.6936 (16/16) | 0.5047 (13/16) | 0.1724 (16/16) | 0.2733 (16/16) | 0.2822 (16/16) |
| trajectory-AD | — | 0.4004 (16/16) | 0.5430 (16/16) | 0.5368 (13/16) | 0.1677 (16/16) | 0.2554 (16/16) | 0.2499 (16/16) |
| trajectory-FD | — | 0.3712 (16/16) | 0.7188 (16/16) | 0.3868 (13/16) | 0.1161 (16/16) | 0.2459 (16/16) | 0.2391 (16/16) |
| trajectory-AFID | — | 0.3417 (16/16) | 0.5115 (16/16) | 0.4109 (13/16) | 0.1340 (16/16) | 0.2229 (16/16) | 0.2184 (16/16) |
