# M-0 · Full training audit passed

13 December 2026 · MAST · 50 ms forecasts

**The magnetic inputs and equilibrium labels are usable for M-1.** On the 5,541 training discharges outside the 100-shot pilot, 41,279 of 55,410 forecast origins (74.5%) had both a valid flux map and at least 80 of 115 sensor summaries. At least one origin qualified on 5,461 shots (98.6%). The frozen thresholds were 40% of origins and 70% of shots.

| Campaign | Shots with joint support / shots | Joint origins / origins | Coverage |
|---|---:|---:|---:|
| M5 | 1,144 / 1,198 | 7,102 / 11,980 | 59.3% |
| M6 | 2,010 / 2,022 | 15,766 / 20,220 | 78.0% |
| M7 | 2,085 / 2,099 | 16,629 / 20,990 | 79.2% |
| Unknown | 222 / 222 | 1,782 / 2,220 | 80.3% |

**Coverage varies with campaign.** Only 90 origins had fewer than 80 sensors, but 14,123 lacked a valid field. The largest exclusions were missing magnetic axes (11,847) and failed surface checks (1,854). A score computed only on supported magnetic labels would underrepresent M5. All 56,410 training windows, including the pilot, remain in the forecasting task. Missing supervision contributes no loss. Neither equilibrium labels nor their availability enter the predictor.

**Representation check.** The 256-direction basis fitted only on the first 20 training shots reconstructed known maps with median relative L2 errors of 0.00082% for flux and 0.0134% for its gradient (medians of shot medians). The corresponding limits were 5% and 10%. This checks compression, not the ability to infer an equilibrium from sensors or forecast a profile.

**Integrity.** All 5,641 training archives were rehashed on Scaleway. Two absent equilibrium chunks had explicit NaN fill values. Independent native Zarr decoding matched the complete logical arrays, including NaNs. One flux-loop signal lacked units; that family was masked for that shot. Rechecking the pilot left all results, the basis, schema and thresholds unchanged.

**Next:** Validation acquisition started after this gate. Once the payloads are verified, profile all eight configurations before training. The 12-hour aggregate limit includes M-node setup, acquisition and profiling. The first choice is 40 matched fits; if necessary, prioritize all 20 past-only fits. No training result yet. All 2,004 official test shots remain sealed.

[Training gate](https://github.com/spolu/tokamak/blob/main/artifacts/m/M-0-training.json) · [Independent recount](https://github.com/spolu/tokamak/blob/main/artifacts/m/M-0-support.json) · [M-1 design](https://github.com/spolu/tokamak/blob/main/M_EXPERIMENTS.md)
