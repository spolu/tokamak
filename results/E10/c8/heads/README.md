# E10 · What do FAFT’s temporal heads remember?

**We found a signal for the next density change that FAFT actually uses. We did not find convincing evidence that the temporal heads reconstruct missing kinetic heat moments.** In the same network, the strongest head for electron density is not the strongest for electron parallel flow or potential.

[Head map](heads.png) · [Readout and intervention plots](signals.png) · [Measurement details and reproduction](METHOD.md) · [Original plan](PLAN.md) · [Cross-power follow-up](TRANSFER.md) · [Previous weight study](../README.md)

We froze the startup-reweighted **FAFT XL C8 B8** trained with relative L2. It sees eight frames of nine fields, not the distribution functions or third velocity moments. We isolated the 34 temporal attention heads in blocks 2 and 3. We asked three separate questions: what hurts if removed, what a linear probe can recover, and whether FAFT itself uses the recovered signal.

**[Follow-up: a two-token rule for B2.H11](../stencil/README.md).** Restricting this head to the current and preceding learned token recovered 99.58% of its effect on the joint forecast in the median. [Interventions](../stencil/stencil.png) · [Radial dependence](../stencil/radial.png)

## 1. Three heads stand out

At each patch replace one head’s weighted sum over time with its newest value. Leave earlier queries, other heads and all weights intact. Median increases in +2 µs forecast MSE across 16 validation simulations, three histories per simulation:

| History removed from | All fields | Electron density | Electron M1 | Electron M2∥ | Electron M2⊥ | Potential |
|---|---:|---:|---:|---:|---:|---:|
| Block 2, head 11 | +8.2% | **+39.1%** | +11.1% | **+54.2%** | **+57.2%** | +0.66% |
| Block 3, head 3 | **+17.7%** | +22.1% | **+27.0%** | +44.0% | +45.1% | +0.33% |
| Block 3, head 9 | +3.4% | +5.8% | +4.0% | +8.0% | +7.9% | **+2.05%** |

**B2.H11 had the largest median effect on seven of nine fields.** It put 38.4% of its attention on the present token and 54.8% on the preceding token, 2 µs earlier. B3.H03 had the largest effect on joint error and electron M1, the signed parallel particle flux moment. B3.H09 spread attention more broadly, with only 27.4% on the newest two tokens. Earlier layers already mix time: these are token weights, not the memory horizon.

The effect is distributed. Every head increased median joint error when edited; 28 of 34 increased it in all 16 cases. Removing history from an entire block raised joint error 66.8% in block 2 and 70.9% in block 3. Single-head effects do not add.

![All 34 head interventions by field, with attention by lag for three heads](heads.png)

## 2. A signal for the next change, not just the present state

We recorded each head’s history contribution: the actual weighted sum minus its newest value, before output projection. We fit auxiliary linear readouts on **eight training simulations**. Each readout tries to recover fluctuations within the same patch. It does not update FAFT. A lower readout error means a quantity is easier to recover from the activations, not that FAFT’s forecast got better.

### Does the result transfer to other powers?

At 1 MW we picked the best individual head for each of three next changes. We [fixed those choices](https://github.com/spolu/tokamak/commit/d450da35f5e261054609b66252d4f23e102c7ba6) before decoding the other 12 validation simulations at 0.1, 0.5 and 5 MW. These simulations cover the same two geometry groups. The table shows median reductions in **readout MSE** for the next 2 µs change on those 12 runs.

| Target | Selected head | One head added to latest local patch | All 34 added to history + spatial baseline | Same 34 shifted half a period |
|---|---|---:|---:|---:|
| Electron density | B2.H11 | **53.5%** | **23.2%** | 2.5% |
| Electron M1 | B3.H07 | **22.6%** | **9.5%** | −0.3% |
| Potential | B3.H09 | **43.6%** | **21.6%** | 2.3% |

The stronger baseline already sees all eight local patches **and** FAFT’s nonlinear spatial encoding of the latest frame alone. Adding the 34 history signals improved the next-change readout in **all 108 field/run comparisons** (nine fields × 12 runs), beating the shifted control in 106. This is not 108 independent experiments. For electron density the baseline already explained 90.9% of the fluctuation-change power; adding the heads raised that to 92.6%. The 23.2% refers to the remaining error, computed within runs.

Recent changes were easier to recover than older ones. At 1 MW, adding all heads to the latest local patch cut readout error for the **preceding** electron density change by 76.2% over 2 µs but only 16.1% over 8 µs. For potential the reductions were 78.7% and 51.1%. This comparison uses no future label.

B3.H07 carried the best individually readable electron M1 change at 1 MW, but removing B3.H03 hurt the actual electron M1 forecast most. **Readability and use differ.**

## 3. Does the model use the density signal?

In B2.H11 we isolated the part of its 32-component history signal not linearly predicted by the latest patch. We removed only the directions used by the fitted next-density-change readout. Neither the future density nor a solver response is needed to make the edit. We compared eight other edits, each making an equally large change at every patch but in directions that leave this fixed readout unchanged.

| Edit to B2.H11 | Electron density MSE increase at 1 MW · 4 cases | Other powers · 12 cases |
|---|---:|---:|
| Typical equal-size control | +0.94% | +1.13% |
| Remove the density-change directions | **+3.91%** | **+3.13%** |
| Remove the whole history contribution | +32.88% | +39.12% |

In the 12 follow-up cases, the density edit hurt more than the typical control in **12/12**, and more than every control in **8/12**. Joint nine-field error rose just 0.58% versus 0.35% for controls. The density result is evidence for a useful direction inside the network, not an isolated density-only computation. The much larger effect of the whole-head edit remains mostly unexplained by this readout.

![Third-moment readouts by geometry, next-change decoding at other powers and targeted density edits](signals.png)

## 4. Did the heads recover a hidden kinetic variable?

Only the four 1 MW validation cases had locally verified full third-moment labels. We used 19 distinct eight-frame histories per case. Raw third moments include motion of the plasma as a whole; much of that can be predicted from visible lower moments. We therefore also tested the part left after subtracting bulk parallel flow. To avoid dividing by zero or masking cells with nonpositive density, we multiplied these central moments by density squared and evaluated [the resulting polynomials](METHOD.md#readout-labels) on every cell. These labels emphasize dense regions; they are not radial transport measurements.

| Present but unseen label | Raw M3: median error reduction | Flow-subtracted, density-weighted: median | κ 1.2, \|δ\| 0.15 · mean | κ 1.8, \|δ\| 0.60 · mean |
|---|---:|---:|---:|---:|
| Electron parallel | +2.6% | −1.2% | −7.4% | +7.3% |
| Electron perpendicular | +3.8% | −1.2% | −5.9% | +5.9% |
| Ion parallel | +2.9% | −0.02% | −1.8% | +3.8% |
| Ion perpendicular | +0.4% | −1.2% | −7.4% | +6.8% |

All columns measure the effect of adding the heads to the history + spatial baseline. The final two columns average over the two triangularity signs for the flow-subtracted labels. **Every such readout improved in both higher-κ runs and deteriorated in both lower-κ runs.** Elongation and triangularity magnitude vary together here, and the readouts were fit at κ 1.7, |δ| 0.60. This may reflect transfer to less familiar geometries, not a physical threshold. The raw ion parallel moment improved in 4/4 cases but the gain did not persist reliably after removing bulk flow and changing the weighting.

We also chose the best single head and central label using **only training pilots**, holding out both signs at one power at a time. B3.H04 and the ion perpendicular third moment won among 136 combinations. The median gain over the latest patch was 1.91% in the pilot folds and **0.98%** in the four validation cases (−1.75% to +3.34%). Removing those directions raised FAFT’s own ion M2⊥ MSE by **0.105%** versus 0.030% for equal-size controls. It was worse than every control in only 5/16 runs. B3.H04 had the smallest joint effect of all 34 full-head edits.

**Interpretation:** these heads make the next changes of visible fields much easier to predict. There is weaker, geometry-dependent evidence for some hidden third moments. A model can estimate the effect of unobserved dynamics without reconstructing the underlying distribution or representing a particular moment explicitly. The study cannot exclude nonlinear codes, other layers or different kinetic variables. It also cannot distinguish true closure from tracking motion and other correlations in this dataset. One checkpoint, validation data, short forecasts; no sealed tests or new solver work.

## Verification and data

- [Frozen primary plan](https://github.com/spolu/tokamak/commit/dbcc64f0a281dfe6fbfef16d3ed0bb1f52be0038) · [Follow-up](TRANSFER.md) · [Methods and commands](METHOD.md) · [Checks](summary.json).
- Reproduced 16 archived warm starts within 7.65 × 10⁻⁷ standardized RMS and both prior block interventions. Explicit rotary attention matched the weighted output within 8.77 × 10⁻⁸ relative norm on the 48 head-probe histories. Norm mismatch between targeted and control displacements stayed below 5.13 × 10⁻⁸ after rounding the edits to FP32.
- Independently checked Gkeyll M3 columns, units, frame alignment and centralization on all 76 labeled validation origins. Recomputing residuals directly with unscaled normal equations reproduced all 35 targets for the four baselines and the full HS+D readout within 6.6 × 10⁻¹² relative error. A CPU check of four individual edits and both readout removals at one warm origin agreed with MPS field MSEs to within 3.6 × 10⁻⁶ relative.
- [Head effects](heads.csv) · [All baseline comparisons](decoding.csv) · [1,190 individual readouts](readouts.csv) · [Transfer](transfer.csv) · [Conditional edits](directions.csv). Run-balanced aggregates only.
- [TCV scan](https://doi.org/10.5281/zenodo.20146930) · [Hoffmann et al.](https://doi.org/10.1088/1741-4326/ae4eff). Scientific review only.
