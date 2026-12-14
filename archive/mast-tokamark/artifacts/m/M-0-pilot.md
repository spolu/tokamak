# M-0 · Magnetic reconstruction has enough support for the next check

**The 80-shot training audit passed.** We have started fetching the magnetic measurements and equilibrium labels for the full training split. No GPU training yet. Validation is gated on the remaining 5,541 training shots. The official temporal test stays sealed.

We took the first 20 training discharges in the fixed shuffled manifest for development and the next 80 for audit, without replacement. This is a new cohort, not the catalogue-selected energy study. The input and representation criteria were [committed before measuring the audit](https://github.com/spolu/tokamak/blob/91271f1/configs/m1.yaml).

- **571/800 origins (71.4%)** had both enough sensors and usable equilibrium labels; threshold 40%. All **80/80 shots** contributed; threshold 70%.
- All 800 origins had ≥80 of the 115 sensor summaries (median 109). Equilibrium exclusions: 175 missing magnetic axes, 53 failed surface checks and one invalid boundary. We keep all forecast windows and mask only unsupported auxiliary losses.
- Sensors are identified by name and averaged over trailing 5 ms windows ending at the historical profile. Five saddle clocks marked uppercase S initially stopped the audit. On each, every tenth timestamp matched the independent magnetic clock to the nearest nanosecond. We now require this check for that spelling. Rechecking development changed no estimates. Saddle voltages have no explicit units and will be standardized as diagnostic values, not used as absolute voltages.

## Choosing the magnetic readout

We want the network to reconstruct the 65×65 poloidal flux field from past diagnostics. Before asking it to learn that inverse problem, we checked how well 256 numbers can **represent an already known field**. A fixed linear basis learned by singular value decomposition (SVD) of 1,408 valid, axis-referenced maps in the 20 development shots preserved substantially more detail than a 16×16 cosine expansion of the same size.

| Relative L2 error | Cosine | Training-only SVD | SVD threshold |
|---|---:|---:|---:|
| Flux field | 2.373% | 0.00088% | 5% |
| Field gradient | 31.92% | 0.0148% | 10% |

These are medians across the 80 shot medians. Gradients use physical grid spacing. **These are compression errors, not predictions.** The model will have to infer those coefficients without seeing EFIT labels at inference. The basis will stay fixed; no validation data fit it.

## M-1

Compare temporal attention with Fourier spatial mixing (C) against temporal and spatial attention (D). Keep the stacked-history (A) and GRU (B) baselines. All four get the same reconstruction tasks, direct 50 ms forecasts, and separate past-only and replay training. The implementation uses pre-RMSNorm, Q/K normalization, rotary positions, headwise output gates, SwiGLU and scaled dot-product attention. We will verify counts and input isolation before paid profiling. The 40-fit comparison must pass the shared resource cap.

[Full plan](https://github.com/spolu/tokamak/blob/main/M_EXPERIMENTS.md) · [Audit results](https://github.com/spolu/tokamak/blob/main/artifacts/m/M-0-audit.json) · [Tracker](https://github.com/spolu/tokamak/blob/main/NEXT_EXPERIMENTS.md)
