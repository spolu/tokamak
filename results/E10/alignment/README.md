# E10 · Which fluctuations carry the triangularity difference?

**[Replication on 92 additional pairs](../channels/README.md#what-did-replicate):** weighted modes 1–2 carried 91% of the mean turbulent ion flux contrast at matched ages. [Triangularity scan](../channels/scan.png) · [Why the full signed flux depends on the sampled ring](../channels/README.md#why-the-sampled-position-matters).

**The first two binormal modes account for nearly all the mean difference in separatrix turbulent ion flux between opposite triangularities. Different modes dominate fast changes in density–velocity alignment.** This separates a promising shaping diagnostic from a much weaker forecasting result.

- **Shape:** positive triangularity had lower mean flux in 24/24 pairs over each run’s last 400 µs, **19/24** over the same nominal simulation ages. The low-mode contribution to alignment was lower in **23/24** pairs under either comparison.
- **Forecast:** adding density–potential cross-spectra reduced next-step alignment MSE about **4%** beyond profiles, history and spectral magnitudes. No reliable gain over 20 µs.
- **Network:** one temporal head mattered for alignment. Restricting it worsened alignment RMSE 7.8% but improved the amplitude product 8.3%, leaving flux RMSE almost unchanged. A model can get the total right for compensating reasons.

[Plan frozen before scoring](https://github.com/spolu/tokamak/commit/0c1a968d11c0c00dc7fa0db228507b50aa0dbf99) · [Earlier E9 outward forecasts](../../E9/outward/README.md) · [Reproduction and formulas](../../../e10/ALIGNMENT.md)

## 1 · A shaping contrast concentrated in two modes

At each snapshot and the outboard midplane cell nearest the separatrix, let n denote ion density, v radial E×B velocity and σ their binormal RMS fluctuations. Define

$$G=\operatorname{cov}(n,v)=H\rho,\qquad H=\sigma_n\sigma_v,\qquad \rho=\operatorname{corr}(n,v).$$

G measures turbulent **ion** particle flux, outward positive. It excludes mean flow and grad-B contributions. H measures how much flux the amplitudes could carry at perfect alignment; ρ measures how efficiently they do so. Flux and H below use units of 10²⁰ m⁻² s⁻¹. We compare snapshot statistics averaged over 400 µs, not an instantaneous profile and not the full signed ion flux.

![Triangularity contrasts in Gkeyll, robustness to age and temporal variation by band](shaping.png)

Pair positive minus negative triangularity at fixed elongation κ, |δ| and heating power. Six geometry groups × four powers give 24 pairs. Mean G was **9.395 at negative δ and 7.982 at positive δ**, a 15.0% reduction relative to the negative-δ mean. Mean ρ fell from 0.363 to 0.325. H fell only from 25.58 to 24.34.

| Mean paired change | Δ | Pairs with decrease |
|---|---:|---:|
| Total G | **−1.413** | **24/24** |
| G in modes 1–2 | **−1.371** | **22/24** |
| G in remaining modes | −0.042 | 11/24 |
| H | −1.234 | 16/24 |
| ρ | −0.0381 | 22/24 |
| Contribution of modes 1–2 to ρ | **−0.0472** | **23/24** |
| Alignment within modes 1–2 alone | −0.0821 | 23/24 |

**97% is the ratio of two signed mean differences, not explained variance.** Other modes partly offset each other. Individual total differences range from −5.50 to −0.012. The low-mode mean change was negative in all six groups but its fraction of the total varied widely. In the 16 validation simulations it was −1.053 against −0.930 overall; in the 24 additional training simulations, −1.472 against −1.790. These are not 24 independent geometries.

**Amplitude or alignment?** Across the full spectrum, split the mean G contrast into changes of mean H, mean ρ and their time covariance. Contributions were −0.400, **−0.971** and −0.043 respectively, up to rounding. Within the low band alone, define size as the sum of products of the two mode magnitudes, and alignment as the signed contribution divided by that size. The analogous split is −0.647 from size, −0.515 from alignment and −0.209 from their time covariance. Both matter. These are two different exact decompositions; do not add them together.

### Try to break the pattern

- **Age:** the positive-δ runs ended earlier in 20/24 pairs. None ended at the same time. Compare only overlapping nominal times within each pair (60–176 frames, maximum clock offset 0.038 µs). Mean ΔG remained −1.250, of which −1.183 came from modes 1–2. Total ΔG was negative in 19/24 pairs and low-mode ΔG in 20/24. Using only the last common 120 µs gave 20/24 for both. Comparing each run’s own first and last 200 µs separately gave 20/24 total in each half. All cuts use one terminal solver revision.
- **Centering:** a single joint binormal/time covariance over each full interval gave ΔG = −1.422 and 24/24 decreases. It is not identical to the mean of snapshot covariances.
- **Mode definition:** the primary decomposition Fourier-transforms weighted fluctuations on 24 binormal sites. Modes 1–2 are the longest nonconstant variations on this simulated sector, not global toroidal mode numbers or FAFT patch bins. With ordinary uniform Fourier modes and a periodic binormal potential derivative instead, the low-band contrast was −1.323 (21/24 decreases). The low density–potential quadrature fell in 23/24 pairs. This independent convention supports the scale assignment, not a particular instability.

[By-run accounting](accounting.csv) · [Paired split](shaping.csv) · [Bands, full and halves](bands.csv) · [Age check](matched-age.csv). The low-band concentration, age and robustness checks are exploratory follow-ups to the pre-specified bands and paired comparison. Do not extrapolate to all 256 simulations or an experiment.

## 2 · Fast variability is different

Within a run, how much of the variation in G accompanies changes in H versus ρ? We divide each product change symmetrically between factors, then project each contribution onto the total fluctuation. Shares sum to one but need not be positive. For ρ itself we also distinguish spectral overlap (do density and velocity occupy the same modes?) from their relative phase within those modes.

| Within-run share | Pilots · 8 | Validation · 16 | Other train · 24 |
|---|---:|---:|---:|
| G variation assigned to ρ | 62.6% | 61.4% | 61.4% |
| ρ variation assigned to phase alignment vs spectral overlap | 96.1% | 95.4% | 95.1% |
| ρ variation assigned to modes 1–2 | 32.2% | 35.6% | 39.1% |
| ρ variation assigned to modes 3–5 | 62.1% | 60.5% | 57.5% |
| ρ variation assigned to modes 6–11 | 5.7% | 3.9% | 3.5% |

Alignment accounted for more than half of G variation in 46/48 runs. Modes 3–5 contributed more to ρ variation than modes 1–2 in 41/48. The endpoint modes contributed less than 0.1% on average. These are covariance identities and observed proportions, not causal attributions. A high phase share alone would not demonstrate a new mechanism.

**Relation to potential.** For a periodic centered binormal difference, the derivative rotates the potential mode by a quarter cycle and weights it by sin(2πk/24)/Δy. The density–potential quadrature therefore enters the flux. Using only that uniform binormal calculation reproduced instantaneous G with mean within-run r = 0.976 and 10.0% normalized MAE. Retaining physical weights gave 5.6% error; also restoring the native endpoint stencil gave 2.4%. The remaining difference is the z-derivative contribution. This is same-time accounting, not forecasting.

## 3 · Can phase predict the future?

Fit on eight pilots only. Transfer to 16 validation runs, 126 overlapping origins each. Four observed snapshots through t, then predict the joint statistics of the next 2, 10, 20 and 50 µs. No target-window factors enter the inputs. **Spectra** already has the profiles, amplitudes, gaps, shear, triangularity, power, G and ρ histories, band powers and overlap magnitudes. **Voltage** adds signed density–potential cross-spectra. The first three rows below test information *beyond* current flux and alignment, not an ability to reconstruct ρ from itself.

![Predictive comparisons and Fourier and temporal interventions on FAFT](prediction.png)

| Added information | Ridge at 2 µs | Transformer at 2 µs | Ridge at 20 µs | Transformer at 20 µs |
|---|---:|---:|---:|---:|
| Signed n–v bands vs Spectra | +1.27% | +0.40% | −0.39% | −0.58% |
| Orthogonal n–v component vs signed bands | +2.10% | +0.30% | −0.03% | +0.26% |
| **Density–potential cross-spectra vs Spectra** | **+4.01%** | **+3.80%** | −0.21% | −1.15% |
| Flow and shear vs Base | −0.35% | −2.35% | −1.43% | −2.81% |
| Directional temperature gaps and their gradients vs Base | +0.20% | −2.07% | −0.62% | −3.03% |

Numbers are reductions in alignment MSE, positive better. **Base** has local means, gradients, six RMS amplitudes, H, δ and power. The shear and gap additions did not transfer consistently; that does not establish that the underlying physics is irrelevant.

- The 2 µs Voltage gain held in 16/16 runs for ridge and 13/16 for the transformer. Both geometry groups, both triangularity signs and all four powers improved on average. Transformer seeds ranged +2.98% to +4.97%; sparse origins gave +5.40%. Within-run alignment skill of Voltage reached 17.0% (ridge) and 19.0% (transformer), but only 1.0% and −2.8% at 20 µs.
- With radial gradients, shear and gaps omitted on both panels, 2 µs ridge gains were +4.80% on validation and +4.78% on 24 further runs (22/24 wins), again absent at 20 µs. In a post-hoc check giving ridge each individual uniform spectral magnitude product **before** adding phases, gains were +3.93% and +4.70%; using phases from 80 µs earlier gave −0.36% and −0.17%. [Magnitude control](magnitude.csv)
- The 2 µs improvement for **G itself** was smaller: +1.89% ridge and +1.57% transformer, turning negative at 20 µs. Multiplying the three Voltage factor predictions instead of using its direct G output helped at 2 µs by 1.45% and 3.90%, respectively. The transformer gain reversed for one seed. On the additional panel the reduced ridge product lost 0.55%. No robust reason yet to replace direct flux prediction. At 2 µs, the direct Voltage transformer detected 32.0% of upper-tail G windows at ≤5% empirical false positives, versus 31.4% for the product. This is a retrospective ranking test.

[Validation scores](validation-scores.csv) · [Contrasts](validation-contrasts.csv) · [Run errors](validation-runs.csv) · [Reduced validation](validation_short-contrasts.csv) · [Additional panel](other_train-contrasts.csv)

## 4 · Inside the original FAFT XL 400k

**FAFT predicts alignment accurately one frame ahead.** At four histories in each validation tail, RMSE was **0.0448** versus 0.2356 for persistence. These are 64 selected origins, not the 2,016 rolling comparisons. FAFT trained on 32 simulations, not eight. No direct budget comparison.

- The pilot independently selected **block 2, head 9** for sensitivity of ρ, the same head as [E10 ion heat](../xl/README.md). It ranked first on validation for ρ and H among 102 heads, contributing 9.6% and 20.7% of squared head sensitivity. The first block's binormal DC map ranked first among 42 Fourier gates for both (57.3%, 67.6%). Its ρ derivative RMS was 0.117 versus 0.033–0.075 for 16 norm-matched rotations. This hidden DC map is **not** a physical low-mode identification.
- Replacing that head's newest write with its own current value raised ρ RMSE 0.0448 → 0.0483, the largest degradation among all 17 heads in block 2. Twelve of 16 runs worsened. H RMSE fell 2.597 → 2.380; G RMSE changed only 1.5092 → 1.5097. The head helps alignment but is not a dedicated alignment circuit.
- For this head, splitting the alignment derivative into paths through predicted density and velocity assigned 38% and 62% of squared response by projection. The paths opposed each other (cosine −0.755). Across all heads, alignment changes accounted for 39.7% of squared G response, versus 36.3% across Fourier gates. This derivative measure is not the temporal variance share in section 2.
- Rotating one input potential mode at a time gave the strongest ρ response at k = 2. Across modes 1–11, RMS per radian was 0.035 versus 0.039 for equal-norm fractional amplitude edits. The cosine with the *current* alignment response was only 0.171. Rotating all moment channels as well gave 0.048 RMS. The model is not copying the newest phase. These one-ring edits can disrupt spatial and temporal coherence; they are not physical perturbations. Central differences on the selected head and k = 1 potential phase agreed with derivatives within 0.08% relative RMS. [Atlas](atlas.json)

**Post-hoc warm comparison.** On the final 200 µs, the eight validation pairs gave mean low-band ΔG of −1.281 in Gkeyll (7/8 lower at positive δ) and −1.444 in autonomous FAFT (8/8). But the remaining modes gave −0.224 versus **+0.445**. Total ΔG was −1.505 versus −0.998. The model reproduced the direction at low modes and missed part of the balance. All 16 runs are included; only 11/16 met [E3 whole-grid physical checks](../../E3/README.md). [Warm measurements](warm-bands.csv)

## What would make this exploitable?

Freeze the low-band contrast and the 3–5 variability comparison on additional geometries, identical ages and longer windows. Test whether retaining only low modes for shape dependence, with a separate short-memory model for fast alignment changes, preserves transport in autonomous evolution. First replicate the scale separation: a narrow sector, short records and the chosen quadrature may affect the result. No causal law, closed transport model or speedup follows here.

Scientific discussion only. [Hoffmann et al.](https://doi.org/10.1088/1741-4326/ae4eff) · [TCV scan](https://doi.org/10.5281/zenodo.20146930) · [Prior transport analysis](https://arxiv.org/abs/2605.01117v3). Approval and co-authorship for publication remain outstanding.
