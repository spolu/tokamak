# E4-B · Autoregressive third moments

[Completed comparison](README.md) · [200 µs physical diagnostics](physics/README.md)

**One new FAFT zero-shift XL 400k training run.** Compare against [E2d XL 400k](../E2d/double/README.md) and its [stored E3 free runs](../E3/README.md). The control is the independent 400k schedule, not the 400k checkpoint of the 1M schedule. No new control fit. The context sweep is retired. Velocity-distribution input and latent compression are parked.

## Data

Keep all nine native fields in order. Append `elc_M3par`, `elc_M3perp`, `ion_M3par`, `ion_M3perp` from the existing E0 extended export. These are native third moments, not the derived heat flux. E0 stores their numerical values in units of 10³⁰ s⁻³ to avoid float32 overflow. Require one correctly labeled scalar per field, matching core/extended clocks, source revisions, grid and controls. No density masks, clipping or filled frames.

All 48 verified indices have complete M3 labels and clocks. Use 27,126 training frames and 12,656 validation frames. No new archives, splits or kinetic alignment. Rehash source payloads on the worker. Use the exact E0 train32 means and standard deviations for the original nine channels. Compute four separate population means and standard deviations in float64 over the 374,989,824 training cells per channel before loading validation. Save the transforms and field order with every checkpoint.

## Matched design

- Four observed frames × 13 dynamic fields, the same geometry and controls, one 13-channel output. Feed back **all 13 predictions** at every free step. No intermediate solver input. At +10 µs the entire dynamic input is generated.
- Same six-block backbone, zero shift, 544/288 widths and 17/18 heads. Widen only the two patch projections from 72 to 104 dynamic values per patch. **28,084,552 parameters** vs 28,049,704 (+34,848). Start from scratch, not the trained control. Preserve the seed-17 initialization of shared parameters, start the four extra input channels at zero weight with trainable gradients, and freshly initialize their decoder rows.
- Same ordered training draws, support history 32, physical batch four, seed 17, AdamW and 2,000-update warmup followed by cosine decay. 400,000 sampled next-frame targets = 100,000 updates. BF16 autocast, FP32 parameters and loss. Equal unmasked standardized squared error over **13** fields and all cells. No H>1 training, gradient accumulation or activation recomputation.
- Use the original 26,102 training and 12,144 validation reset origins and 12,096 validation four-step origins. Compare the **same nine fields**, with equal run weights. Report third-moment errors separately. Never compare the 13-field training objective numerically to a nine-field objective.
- Log every update, monitor and recover every 10k examples, full evaluation at 100k, 200k, 300k and 400k. Select minimum full common-nine validation reset MSE, earlier on ties. The existing three-check stopping rule cannot terminate this schedule before its endpoint.

## Readout

Compare actual 400k endpoints first. The historical control has reset MSE **0.005610**, free four-step mean **0.016454** and +8 µs **0.029816**. Retain the selected checkpoint even if it is not the final one. Break out fields, validation runs and geometry groups. The single-seed comparison measures the combined effect of extra inputs, supervision and recurrent feedback, not their separate causes.

At the 400k endpoint, also generate one FP32 trajectory per validation case on E3's exact 200 µs windows. Keep the 13-channel output and stop record, including the first numerical failure if any. Apply E3's common-nine validity and physical diagnostics without changing the original E3 panel or selection. The nine-field XL 400k control passed physical stability in 11/16 runs and 12/21 power checks. Check the outer SOL moment inequalities and signed transport, not just reset loss.

[Protocol](../../PROTOCOL.md#e4--autoregressive-higher-moments) · [Implementation](../../e1/forecast/moment13.py) · [Training and checkpointing](../../e1/forecast/fit.py) · [Tests](../../e1/tests/test_moment13.py). Data: Hoffmann et al., [TCV Miller Geometry Parameter Scan](https://doi.org/10.5281/zenodo.20146930) · [Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff). Scientific review only.
