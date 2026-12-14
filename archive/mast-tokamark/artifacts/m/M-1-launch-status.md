# M-1 · Training confirmed on four H100s

13 December 2026 · 18:06 CET

**All four models are training on separate H100s in Paris.** Each completed its first full epoch (221 updates and checkpoint selection) and wrote a restart checkpoint. All three loss terms were finite for each model. GPU utilization was 98–100% at the latest check.

| Model | First training epoch | Selection |
|---|---:|---:|
| A · Stacked history + Fourier | 24.3 s | 0.20 s |
| B · GRU + Fourier | 42.9 s | 0.27 s |
| C · Temporal attention + Fourier | 48.8 s | 0.38 s |
| D · Temporal + spatial attention | 62.7 s | 0.49 s |

**ETA: around 20:15 CET for training to finish** if these rates hold and all fits run to the 30-epoch limit. This includes an allowance for reporting and transfer. Early stopping can shorten it. The last reserved node window closes at 20:48 CET. Independent scoring and analysis follow.

The 20 past-only fits are assigned exactly once, five per host, rotating models across hosts for matched seeds 17–21. The aggregate reservation is 11.31 of 12 hours including the data and profiling stages. The initial data host distributed the derived tensors directly to the other three machines on a private network. All four verified the input hashes and reproduced the benchmark persistence checks. The transfer keys have been removed.

No architecture ranking yet. The main question is whether spatial attention improves on Fourier mixing when both use temporal attention. I will report verified comparisons, not interim selection scores.

[Live register](https://github.com/spolu/tokamak/blob/main/NEXT_EXPERIMENTS.md) · [M-1 admission](https://github.com/spolu/tokamak/blob/main/artifacts/m/M-1-profile-admission.md)
