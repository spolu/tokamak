# MAST temporal validation subset

| run | NRMSE | Δ vs persistence [95%] | parameters | best epoch | fit s |
| :-- | --: | --: | --: | --: | --: |
| attention-100-17-benchmark_replay | 0.42740 | -0.28809 [-0.33178, -0.24844] | 105038 | 10 | 63.8 |
| cnn_lstm-100-17-benchmark_replay | 0.45683 | -0.25867 [-0.31497, -0.20945] | 98720 | 10 | 1.6 |
| fno-100-17-benchmark_replay | 0.43635 | -0.27914 [-0.31524, -0.24521] | 106386 | 10 | 27.6 |
| fno-100-17-benchmark_replay-zero | 0.45828 | -0.25721 [-0.29593, -0.22387] | 106386 | 10 | 26.8 |
| local-100-17-benchmark_replay | 0.43927 | -0.27622 [-0.32872, -0.22878] | 103058 | 10 | 126.9 |
| mean | 1.01379 | +0.29829 [+0.23944, +0.35126] | - | - | - |
| persistence | 0.71549 | +0.00000 [+0.00000, +0.00000] | - | - | - |

## Paired shot bootstrap (10,000 resamples)

Differences below zero favor the first model. Same budget, seed, protocol and windows.

- attention-100-17-benchmark_replay minus cnn_lstm-100-17-benchmark_replay: -0.02943 [-0.05395, -0.00331]
- attention-100-17-benchmark_replay minus local-100-17-benchmark_replay: -0.01187 [-0.02253, +0.00194]
- fno-100-17-benchmark_replay minus cnn_lstm-100-17-benchmark_replay: -0.02047 [-0.04690, +0.00740]
- fno-100-17-benchmark_replay minus fno-100-17-benchmark_replay-zero: -0.02193 [-0.03491, -0.01071]
- fno-100-17-benchmark_replay minus local-100-17-benchmark_replay: -0.00292 [-0.02054, +0.01664]
- local-100-17-benchmark_replay minus cnn_lstm-100-17-benchmark_replay: -0.01756 [-0.04407, +0.01192]
