# Terminal site errors

[Definition](README.md#terminal-site-errors) · [Scores](site-errors.csv) · [Run support](site-errors-by-run.csv)

Mean normalized absolute errors, with usable runs out of 16. Lower is better. MSE always uses all 16 runs.

## All usable runs

| Start | Model | Validation MSE | Edge Error | Separatrix Error | SOL Error |
|---|---|---:|---:|---:|---:|
| Cold 800–998 µs | m222 | 0.004926 | 0.6452 (16/16) | 0.4526 (16/16) | 0.6723 (16/16) |
| Cold 800–998 µs | m122 | 0.004306 | 0.6118 (16/16) | 0.8439 (15/16) | 0.6542 (12/16) |
| Cold final 100 | m222 | 0.004926 | 0.5295 (16/16) | 0.4770 (16/16) | 0.6073 (16/16) |
| Cold final 100 | m122 | 0.004306 | 0.3950 (16/16) | 0.8438 (15/16) | 0.4237 (9/16) |
| Warm final 100 | m222 | 0.004926 | 0.2180 (16/16) | 0.2896 (16/16) | 0.2522 (16/16) |
| Warm final 100 | m122 | 0.004306 | 0.2310 (16/16) | 0.3741 (16/16) | 0.2695 (15/16) |

## Same runs across models per site and window

| Start | Model | Validation MSE | Edge Error | Separatrix Error | SOL Error |
|---|---|---:|---:|---:|---:|
| Cold 800–998 µs | m222 | 0.004926 | 0.6452 (16/16) | 0.4490 (15/16) | 0.6769 (12/16) |
| Cold 800–998 µs | m122 | 0.004306 | 0.6118 (16/16) | 0.8439 (15/16) | 0.6542 (12/16) |
| Cold final 100 | m222 | 0.004926 | 0.5295 (16/16) | 0.4831 (15/16) | 0.4834 (9/16) |
| Cold final 100 | m122 | 0.004306 | 0.3950 (16/16) | 0.8438 (15/16) | 0.4237 (9/16) |
| Warm final 100 | m222 | 0.004926 | 0.2180 (16/16) | 0.2896 (16/16) | 0.2424 (15/16) |
| Warm final 100 | m122 | 0.004306 | 0.2310 (16/16) | 0.3741 (16/16) | 0.2695 (15/16) |
