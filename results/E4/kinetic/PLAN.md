# E4-C · What do the velocity distributions add?

**Design locked · 28 December 2026. One isolated dispatch approved, subject to the safety and preflight gates below.** Does one simultaneous electron–ion velocity snapshot improve the next nine-field forecast after the network has seen 14 µs of moment history? Does it still help when given the third moments?

[Protocol](../../../PROTOCOL.md#e4-c--kinetic-information-at-the-forecast-origin) · [E4-B2](../xl/PLAN.md) · [E0 export](../../E0/exports.md) · [Origin census](design.py)

**Not covered by E4-B2.** B2 uses native third moments as inputs, targets or feedback on the full 3D clock. It never observes the distributions. Here the extra data enter **only at the last observed frame**. Every model predicts the same nine fields, never M3 or a distribution. Reusing an existing dense fit as the control would confound information with training support.

## Four fresh XL fits

Every arm receives `moment9` frames Gₜ₋₇…Gₜ, geometry and prescribed controls. Predict Gₜ₊₁, about **2 µs** later, not the next kinetic snapshot 10 µs later.

| Arm | Extra information at t | Local values added | Contrast |
|---|---|---:|---|
| N | None | 0 | Matched sparse control |
| M | Electron and ion M3par, M3perp | 4 | M vs N: do third moments help without learning them as targets? |
| K | Both 12 × 8 velocity grids | 192 | K vs N and K vs M: do the distributions outperform each alternative? |
| MK | Both M3 and the distributions | 196 | **MK vs M: does kinetic information help beyond M3?** |

The fourth arm matters: K alone need not contain the exact native M3. E0 stores the DG constant coefficient divided by √32, including the phase-space Jacobian, not unweighted f or the 48 coefficients. Do not reconstruct native moments from these averages. A null result cannot establish closure.

## Matched origins

Checked 236 pinned E0 receipts and the three index files per run, not the field payloads. Every run has simultaneous snapshots at frames 0, 5, 10, … with matching native times and solver revisions. All velocity-map files have the same digest in the manifests. Require payload verification and map checks before fitting. No sealed data.

| Support | Train220 | Validation16 |
|---|---:|---:|
| Paired kinetic snapshots | 36,286 | 2,537 |
| Origins with a next 3D target | 36,237 | 2,536 |
| Scored +2 µs resets | 34,697 | 2,424 |
| Scored four-step origins | 34,578 | 2,411 |

- Sample a run uniformly, then uniformly among its actual simultaneous origins with a next target. Never interpolate or supply an earlier snapshot as if current. Include t=0 and t=5; pad pre-start history with zeros after standardization. No startup reweighting. Keep transients and solver changes.
- Use the original score eligibility of 32 real prior frames (t ≥ 31) and require all targets through the stated lead. Match by run, frame, native time and revision, not by row number. Compare per-run means with equal run weights. The 2,424 reset and 2,411 four-step origins are not independent simulations.
- **640k targets per arm** = 80k updates, about 17.66 draws per eligible target, similar to 17.70 for the dense 3.2M schedule. Running 3.2M here would repeat each eligible target about 88 times. Seed-17 sampler replay covered all 36,237 training origins, including 7,980 draws with padded history. Match ordered draw digests at every recovery boundary. This matches repetition approximately, not dense-fit compute or optimization progress.

## One change to the XL input

Use six FAFT zero-shift blocks, widths 544/288, 17/18 heads, 2×2×2 patches, context eight, physical B8, H=1. Initialize the [ordinary C8 XL](../../../e1/xl_start.py) identically from scratch in all four fits. Keep the 72-value patch decoder.

1. Reuse train220-only scales for the nine common fields, geometry and controls. Fit four separate M3 scales and 192 species/velocity-bin scales over the simultaneous training origins only. Use FP64 population statistics, preserve signs and E0’s M3 units. Reject nonfinite or constant channels; no clipping or density masks.
2. At t only, concatenate M3 then kinetic values in species, parallel-velocity, magnetic-moment order. Divide the standardized groups by √4 and √192 respectively to balance input energy. Use literal zero blocks for absent groups. Do not load an absent measurement to construct its zeros.
3. Patch these 196 channels and add a bias-free 1,568 → 544 linear projection to the **latest** token before block one. Zero-initialize it. All arms start with exactly the same nine predictions. Same tensor shapes and nominal 28,902,696 parameters; unused columns get no gradient. This controls allocated capacity, not the number of active weights.
4. Optimize [per-example, per-field relative L2](../../../e1/forecast/relative.py) on the standardized nine outputs only. FP32 weights and loss, BF16 autocast, AdamW decay 0.01, warm up 1,600 updates to 3e−4 × √2, cosine to 10%. Two ranks of four examples per fit, no accumulation or recomputation.

## Decision and follow-up

**Primary endpoint:** full common-nine standardized reset MSE at 80k updates. Report MK vs M, K vs N, K vs M and M vs N, including paired wins, per-field contributions, sign of triangularity, elongation and power. Report the interaction (MK − M) − (K − N) on the MSE scale. Save every 10k updates and score all eligible validation resets and four-step origins. Apply the [three-check rule](../../E5/PLAN.md#measurements-and-stopping); report best and actual terminal separately. No substituted endpoints after early stopping.

**Screening rule:** require ≥5% lower mean reset MSE, wins on ≥10/16 runs and lower means in both elongation groups at the endpoint, with the same aggregate direction at 70k. Apply this separately to each contrast. MK beating M supports incremental information; K must beat both N and M to motivate a standalone kinetic encoder. Require an independent seed confirmation before testing recurrent compression. A single seed cannot establish irreducible error or prove kinetic causality.

**Does a better first step last?** For leads +4 through +8 µs, feed each arm’s first prediction into the same frozen [dense nine-field C8 model](../../E5/startup/README.md#final-forecasts--32m-targets) (`xl-c8-base`, step 400000). Drop the oldest frame and append predictions only. Never refresh the extra inputs. This avoids forcing a snapshot-trained predictor to run without one. Score this explicitly as a shared continuation, not a fully kinetic simulator or a comparison with the dense model’s published score.

For terminal physics use that same continuation after a single cold or warm initialization. Start cold at G₀. Only **1/16** validation runs has kinetic data exactly 100 steps before archive end. For all arms use the latest simultaneous t with 100 remaining targets; report the 0–4 frame shift (counts 1/3/6/4/2 respectively). Recompute A, B and held-history references on those exact clocks. Keep this panel separate from the original E3 tail. Report numerical stops, whole-grid and midplane validity, power, signed transport, profiles, heating, shaping and the [ion-temperature hole](../../E3/hole/README.md). These test propagation of an initial difference, not sustained access to kinetic state.

## Execution boundary

One eight-H100 worker with four independent two-rank fits and a separate stop-only guardian. No new solver run or archive extraction. With all E5 inputs plus the three kinetic files per run, plan for **852.18 GB** of reads and about **482 GiB** for a shared packed FP32 cache before workspace and outputs. Budget disk for both if staging together. The [nine-field reference](../../E5/startup/README.md#concurrent-preflight) gives a planning baseline of ~4.1 optimizer hours per two-H100 pair at 640k targets; kinetic I/O, full scans and physics are unbenchmarked. Use a separate budget and private output namespace. Do not start before earlier lease restrictions clear. Require input, continuation and deployment pins, independent shutdown, concurrent throughput, FP32/BF16 parity, memory and exact recovery checks. A failed gate does not authorize another dispatch. No permissions carry over from E4-B2.

[Forecast and replay adapter](../../../e1/e4_kinetic.py) · [Data contract](../../../e1/forecast/kinetic_data.py) · [Tests](../../../e1/tests/test_e4_kinetic.py). Preserve the full cold trajectory to the native end. Shift **only** the warm A/B pair, including its held-input and power baselines. All forecast errors use standardized FP32 cached targets with FP64 error accumulation on the same origin lists. Report sparse persistence separately from dense E5 persistence.

To reproduce the aggregate support and draw counts using the [index-only layout](../xl/PLAN.md#which-other-data-are-usable), run from `e1/`:

```sh
PYTHONPATH=.. uv run --locked python -B -m results.E4.kinetic.design ROOT PINS
```

Hoffmann et al., [TCV Miller Geometry Parameter Scan](https://doi.org/10.5281/zenodo.20146930) · [Nuclear Fusion](https://doi.org/10.1088/1741-4326/ae4eff). Scientific review only.
