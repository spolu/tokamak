# E5 · M patch ladder · C4, B8, MSE

**30 December · Layout amendment.** After the first timing and utilization measurements, restart m222 from scratch alongside a fresh m122 on the same worker, four H100s each. Then give m112 all eight GPUs. Keep m111 uninterrupted. All runs keep global B8, seed 17, C4, startup sampling, optimizer and scientific gates. Each four-rank process group takes two contiguous examples per rank; GPU reduction order can change numerical trajectories. Keep the superseded eight-rank m222 measurements separate. Do not splice them into the new curve. Measure both concurrent fits together and check time at each stage using the original lease. Optimizer GPU-hours use the actual rank count. No selection by forecast quality.

## Original design

**Question.** Does removing spatial patch boundaries prevent autonomous density failures without suppressing turbulence? The earlier [Deep XL MSE stripe](https://github.com/spolu/tokamak/tree/0c864537402421fbd73204dce3cc9dc3c632c4dd/results/E5/shaping/stripe) motivates this test. It is not the control: that network has twelve blocks and eight frames.

| Fit | Patch x,y,z | Tokens per frame | Parameters | Placement |
|---|---|---:|---:|---|
| m222 | 2,2,2 | 1,728 | 3,615,240 | sequence 1 |
| m122 | 1,2,2 | 3,456 | 3,596,388 | sequence 2 |
| m112 | 1,1,2 | 6,912 | 3,808,722 | sequence 3 |
| m111 | 1,1,1 | 13,824 | 3,804,681 | dedicated, first priority |

- One fresh initialization per fit, seed 17. Six FAFT zero-shift blocks, width 192, temporal attention 6 × 32, radial/parallel attention 6 × 16, MLP 768. Full binormal spectrum (7 or 13 real-FFT bins). Closed-field endpoint connections cover exactly the inner 12 native radial cells. No periodic radial wrap. One token per native cell in m111. Shape-dependent parameter tensors and RNG consumption differ; only the draw stream is identical by construction.
- E5 train220; fixed 16 validation simulations. No test observations. Native moment9, static geometry and three controls, train-only scales, real frame zero, standardized zero padding. Sample the identical ordered xl-c4-boost targets (85% ordinary, 10% first 100, 5% first 20). No clipping or masks. Optimize one-step standardized MSE. Physical batch eight, one target per H100. AdamW, peak LR 0.0003 × √2, 8,000-step warmup, cosine to 10%, decay 0.01. Up to 400,000 updates / 3.2M targets **per fit**, unchanged E5 early stopping. No gradient accumulation, recomputation or compilation.
- Independent admission per 8-GPU node. Before fitting, test every assigned model on the actual device layout. Eight warmups, 100 timed updates, training-only scoring, conditional recovery upload/readback, FP32 vs BF16 parity (loss difference ≤2%, gradient cosine ≥0.98), exact next draw, LR and update, peak allocation <90%. Discard probes. Sum timings for sequential fits; do not silently shorten training, partition a fit, or substitute one variant for another.
- Monitor and checkpoint every 10k updates, full validation every 50k; verify global draw and RNG digests. Score the same 32-frame eligibility, reset, four-step mean and +8 µs; full training reset at termination. Report minimum full reset and actual terminal checkpoint, not an outcome-selected replay.
- Replay the terminal model in FP32, all 16 cold and 16 warm validation cases. Preserve standard stopping, grid, midplane, power and transport checks. Save both species' means and counts at each radius for every valid predicted frame. No extra inference on the dense training grid. Training reconstruction and held-out validation are not interchangeable.

## Readout

Primary patch comparison: m222 → m122. Secondary: m122 → m112 and m112 → m111; total m222 → m111. Adjacent comparisons remove x, y and z pairing in that order. This does not identify interactions or the z-only effect. Report at common exposure and separately by GPU-hours. One seed, no independent replications.

Count all density failures over the cold trajectories and within common G400–499 and final 100-frame windows. Report missing/stopped trajectories explicitly. On the arithmetic ion-density profile at z=8 over y and each window, scan starts 1–33: R(x) = (n[x]+n[x+1])/(n[x−1]+n[x+2]). Report minimum, all minimizing starts, parity, R(22), and fraction below 0.5. Flag undefined shoulders; never drop failed cells to improve this score. Compare to the same Gkeyll frame IDs and warm windows. A shifted or blurred stripe is not a success. Check separatrix particle flux, radial support, heating response, power, temperature violations, numerical stops and signed heat transport alongside density. No post-hoc correction or relaxation of eligibility.
