# E0 · Validation baselines

Training scales and window A extreme thresholds: train32 only. No model fitted.
A and B are consecutive 200 µs windows of one trajectory, not independent repeats.
The forecast state is moment9. Core diagnostics are a separate cross-check.
All runs contribute equally. Edge, separatrix and SOL: r/a = 0.9, 1.0, 1.2.

## +2 µs persistence · moment9

| Field | All | k1.2_absdelta0.15 | k1.8_absdelta0.60 |
|---|---:|---:|---:|
| `elc_M0` | 0.02493895 | 0.026586768 | 0.023291132 |
| `ion_M0` | 0.037151427 | 0.039998652 | 0.034304202 |
| `elc_M1` | 1.1235814 | 1.1361602 | 1.1110026 |
| `ion_M1` | 0.10262793 | 0.10145083 | 0.10380503 |
| `elc_M2par` | 0.014663725 | 0.012377277 | 0.016950172 |
| `ion_M2par` | 0.036724046 | 0.038138412 | 0.03530968 |
| `elc_M2perp` | 0.020595461 | 0.01759489 | 0.023596031 |
| `ion_M2perp` | 0.034027949 | 0.033445935 | 0.034609963 |
| `phi` | 0.037080336 | 0.025861057 | 0.048299615 |
| **Loss** | **0.15904347** | **0.15906822** | **0.15901872** |
| Origins | 12,528 | 7,908 | 4,620 |

## moment9 · All validation (16 runs, 12,528 origins)

### Persistence · +2 µs

Train32 scales, validation targets. Eight consecutive history frames required. Equal run weights.

| Field | Standardized MSE |
|---|---:|
| elc_M0 | 0.024939 |
| ion_M0 | 0.037151 |
| elc_M1 | 1.1236 |
| ion_M1 | 0.10263 |
| elc_M2par | 0.014664 |
| ion_M2par | 0.036724 |
| elc_M2perp | 0.020595 |
| ion_M2perp | 0.034028 |
| phi | 0.03708 |
| **Next-frame loss** | **0.15904** |

### Sensitivity to individual cells

No masking. Shares of each field’s squared copy error within a run. Top ten = ten largest cell transitions. Flagged = nonpositive density or directional temperature in either species at either endpoint, same cell. A zero denominator has no share.

| Field | Top ten · median / max | Flagged · median / max |
|---|---:|---:|
| elc_M0 | 0.01661% / 0.02782% | 0.5231% / 0.9428% |
| ion_M0 | 0.01674% / 0.02421% | 0.7614% / 1.425% |
| elc_M1 | 0.01962% / 0.0359% | 0.07051% / 0.1228% |
| ion_M1 | 0.02159% / 0.04869% | 0.4329% / 0.6036% |
| elc_M2par | 0.02468% / 0.04022% | 0.297% / 0.5297% |
| ion_M2par | 0.01851% / 0.03351% | 0.3984% / 0.5835% |
| elc_M2perp | 0.02083% / 0.03372% | 0.2545% / 0.4746% |
| ion_M2perp | 0.02173% / 0.03874% | 0.6298% / 0.8577% |
| phi | 0.02934% / 0.07128% | 3.22% / 6.506% |

Nonpositive cell counts. Full grid includes all times; midplane counts only the three reference radii in A and B. Moment temperatures are defined only at positive density.

| Field | Full grid | Midplane |
|---|---:|---:|
| ne | 21,089 | 0 |
| ni | 160,731 | 0 |
| Tpar_e | 52,807 | 0 |
| Tpar_i | 1,001,377 | 0 |
| Tperp_e | 62,260 | 0 |
| Tperp_i | 711,310 | 0 |

A vs B absolute discrepancy, median / P90. † at least one pair under-sampled (inconclusive); ‡ possible drift. No pair removed.

| Metric | Unit | Edge | Separatrix | SOL |
|---|---|---:|---:|---:|
| Mean electron temperature | eV | 3.145 / 6.016†‡ | 3.508 / 7.027†‡ | 2.26 / 7.486†‡ |
| Mean ion temperature | eV | 1.517 / 6.337†‡ | 2.171 / 7.099†‡ | 2.044 / 6.973†‡ |
| Mean electron density | 10¹⁹ m⁻³ | 0.04649 / 0.1081†‡ | 0.01227 / 0.04138‡ | 0.009423 / 0.01995†‡ |
| Electron temperature RMS | eV | 0.6448 / 1.413†‡ | 1.237 / 3.881‡ | 1.345 / 4.755‡ |
| Ion temperature RMS | eV | 0.376 / 1.358‡ | 0.586 / 1.456‡ | 0.5602 / 1.367‡ |
| Electron density RMS | 10¹⁹ m⁻³ | 0.02257 / 0.05758‡ | 0.01082 / 0.03605‡ | 0.009254 / 0.01786‡ |
| Electron conductive heat flux | MW/m² | 0.00295 / 0.009986‡ | 0.002288 / 0.005042‡ | 0.001537 / 0.004947‡ |
| Ion conductive heat flux | MW/m² | 0.001366 / 0.004093‡ | 0.000415 / 0.001423‡ | 0.0004848 / 0.001403‡ |
| Electron particle flux | 10²² m⁻² s⁻¹ | 0.01271 / 0.03617‡ | 0.01194 / 0.02467‡ | 0.01088 / 0.02126‡ |
| Ion particle flux | 10²² m⁻² s⁻¹ | 0.009805 / 0.03183‡ | 0.01111 / 0.02386‡ | 0.01062 / 0.02058‡ |
| Binormal E×B kinetic energy spectrum | J/m³ per bin | 0.006363 / 0.01296‡ | 0.004148 / 0.008753‡ | 0.0008947 / 0.001792†‡ |
| Temporal E×B kinetic energy spectrum | J/m³ per bin | 0.006183 / 0.01023‡ | 0.002781 / 0.003609‡ | 0.0003802 / 0.0006025†‡ |
| Density temporal correlation | µs | 0.06804 / 0.1723‡ | 0.1359 / 0.3061‡ | 0.7084 / 1.972‡ |
| Density binormal correlation | mm | 0.8404 / 1.425‡ | 0.4724 / 0.9152‡ | 1.097 / 2.587‡ |
| Density fluctuation Wasserstein distance | 10¹⁹ m⁻³ | 0.02127 / 0.04776‡ | 0.01477 / 0.03098‡ | 0.008994 / 0.01536‡ |
| Density extreme frequency | percentage points | 0.2391 / 0.837†‡ | 0.3152 / 0.6848†‡ | 0.3913 / 1.283†‡ |

### Signed fluxes

Median across runs for A / B separately; do not subtract these medians to obtain the discrepancy.

| Quantity | Unit | Edge | Separatrix | SOL |
|---|---|---:|---:|---:|
| Electron conductive heat flux | MW/m² | +0.02756 / +0.02491 | +0.01678 / +0.01814 | +0.009126 / +0.007945 |
| Ion conductive heat flux | MW/m² | +0.01005 / +0.007967 | -0.001501 / -0.001216 | +0.001707 / +0.001684 |
| Electron particle flux | 10²² m⁻² s⁻¹ | +0.05672 / +0.0644 | +0.09454 / +0.09328 | +0.04915 / +0.04837 |
| Ion particle flux | 10²² m⁻² s⁻¹ | -0.06374 / -0.06313 | +0.05296 / +0.0633 | +0.03487 / +0.03684 |

### Components and tails

Absolute discrepancy, median / P90. Spectral bands divide the non-DC bins into thirds.

| Metric | Unit | Edge | Separatrix | SOL |
|---|---|---:|---:|---:|
| Qe · par | MW/m² | 0.0006607 / 0.002102‡ | 0.0005046 / 0.001107‡ | 0.0003601 / 0.001221‡ |
| Qe · perp | MW/m² | 0.00212 / 0.007477‡ | 0.001842 / 0.003971‡ | 0.001143 / 0.003726‡ |
| Qi · par | MW/m² | 0.0006756 / 0.002237‡ | 0.000832 / 0.001863‡ | 0.0002179 / 0.001534‡ |
| Qi · perp | MW/m² | 0.0006403 / 0.001983‡ | 0.0005357 / 0.00104‡ | 0.0004741 / 0.001603‡ |
| Energy · y · low | J/m³ per bin | 0.01353 / 0.02669‡ | 0.01094 / 0.02368‡ | 0.002525 / 0.005181†‡ |
| Energy · y · mid | J/m³ per bin | 0.005079 / 0.01232‡ | 0.001443 / 0.003066‡ | 0.0002144 / 0.0003937†‡ |
| Energy · y · high | J/m³ per bin | 0.0001597 / 0.000411‡ | 4.765e-05 / 0.0001159‡ | 9.108e-06 / 1.946e-05†‡ |
| Energy · t · low | J/m³ per bin | 0.009449 / 0.01642‡ | 0.005155 / 0.006743‡ | 0.001086 / 0.001738†‡ |
| Energy · t · mid | J/m³ per bin | 0.003463 / 0.009251‡ | 0.001739 / 0.002363‡ | 2.412e-05 / 4.23e-05†‡ |
| Energy · t · high | J/m³ per bin | 0.004102 / 0.006158‡ | 0.001205 / 0.002471‡ | 2.561e-06 / 1.265e-05†‡ |
| Te · Wasserstein | eV | 0.5561 / 1.265†‡ | 1.18 / 3.725‡ | 1.391 / 3.794‡ |
| Te · temporal | µs | 0.06728 / 0.2205†‡ | 0.1517 / 0.4835‡ | 1.512 / 3.456‡ |
| Te · binormal | mm | 0.7825 / 1.359†‡ | 0.5515 / 1.482‡ | 1.64 / 2.993‡ |
| Te · lower | percentage points | 0 / 0.587†‡ | 0.163 / 0.9565†‡ | 0 / 0.02174† |
| Te · upper | percentage points | 0.1848 / 1.043†‡ | 0 / 0.1304† | 0.2174 / 3.25†‡ |
| Ti · Wasserstein | eV | 0.4624 / 1.247‡ | 0.5292 / 1.343‡ | 0.8852 / 1.441‡ |
| Ti · temporal | µs | 0.09421 / 0.1528‡ | 0.4681 / 1.374‡ | 0.6494 / 2.628‡ |
| Ti · binormal | mm | 0.527 / 1.061‡ | 1.603 / 2.94‡ | 0.827 / 2.388‡ |
| Ti · lower | percentage points | 0.08696 / 0.7935†‡ | 0.02174 / 2.152†‡ | 0.1304 / 1.565†‡ |
| Ti · upper | percentage points | 0.04348 / 1.413†‡ | 0.1848 / 1.826†‡ | 0.06522 / 2.098†‡ |
| ne · lower | percentage points | 0.25 / 0.837†‡ | 0 / 0† | 0 / 0.04348† |
| ne · upper | percentage points | 0 / 0.06522†‡ | 0.3152 / 0.6848†‡ | 0.3913 / 1.326†‡ |
| ni · Wasserstein | 10¹⁹ m⁻³ | 0.02418 / 0.04818‡ | 0.01399 / 0.03705‡ | 0.008172 / 0.01366‡ |
| ni · temporal | µs | 0.07915 / 0.149‡ | 0.08509 / 0.2841‡ | 0.5342 / 1.617‡ |
| ni · binormal | mm | 0.6516 / 1.248‡ | 0.5937 / 0.8985‡ | 1.249 / 2.087‡ |
| ni · lower | percentage points | 0.2065 / 0.7935†‡ | 0 / 0† | 0 / 0.04348† |
| ni · upper | percentage points | 0 / 0.04348† | 0.25 / 0.7609†‡ | 0.413 / 1.25†‡ |
| phi · Wasserstein | V | 3.112 / 5.137‡ | 2.099 / 3.915‡ | 4.277 / 9.267†‡ |
| phi · temporal | µs | 0.7082 / 4.738‡ | 0.36 / 0.6864‡ | 1.695 / 4.052†‡ |
| phi · binormal | mm | unresolved (8/16)†‡ | 0.5831 / 1.688‡ | 2.384 / 3.14†‡ |
| phi · lower | percentage points | 0.163 / 0.4565†‡ | 0.06522 / 0.5†‡ | 0 / 0†‡ |
| phi · upper | percentage points | 0.04348 / 0.3696†‡ | 0.1522 / 1.033†‡ | 0.8261 / 2†‡ |

### Edge-to-separatrix gradients

| Field | Unit | Median / P90 absolute discrepancy |
|---|---|---:|
| Te | eV/m | 132.6 / 339 |
| Ti | eV/m | 52.58 / 180 |
| ne | m⁻⁴ | 2.443e+19 / 5.464e+19 |
| ni | m⁻⁴ | 2.525e+19 / 5.362e+19 |
| phi | V/m | 388 / 881.8 |

## moment9 · k1.2_absdelta0.15 (8 runs, 7,908 origins)

### Persistence · +2 µs

Train32 scales, validation targets. Eight consecutive history frames required. Equal run weights.

| Field | Standardized MSE |
|---|---:|
| elc_M0 | 0.026587 |
| ion_M0 | 0.039999 |
| elc_M1 | 1.1362 |
| ion_M1 | 0.10145 |
| elc_M2par | 0.012377 |
| ion_M2par | 0.038138 |
| elc_M2perp | 0.017595 |
| ion_M2perp | 0.033446 |
| phi | 0.025861 |
| **Next-frame loss** | **0.15907** |

### Sensitivity to individual cells

No masking. Shares of each field’s squared copy error within a run. Top ten = ten largest cell transitions. Flagged = nonpositive density or directional temperature in either species at either endpoint, same cell. A zero denominator has no share.

| Field | Top ten · median / max | Flagged · median / max |
|---|---:|---:|
| elc_M0 | 0.01394% / 0.01722% | 0.7383% / 0.9428% |
| ion_M0 | 0.01528% / 0.02329% | 1.13% / 1.425% |
| elc_M1 | 0.01633% / 0.02361% | 0.08641% / 0.1121% |
| ion_M1 | 0.01926% / 0.02627% | 0.5372% / 0.6036% |
| elc_M2par | 0.02295% / 0.03837% | 0.3463% / 0.5297% |
| ion_M2par | 0.0177% / 0.02403% | 0.4751% / 0.5835% |
| elc_M2perp | 0.01851% / 0.03269% | 0.2943% / 0.4746% |
| ion_M2perp | 0.02173% / 0.02884% | 0.7885% / 0.8577% |
| phi | 0.03746% / 0.07128% | 4.585% / 6.506% |

Nonpositive cell counts. Full grid includes all times; midplane counts only the three reference radii in A and B. Moment temperatures are defined only at positive density.

| Field | Full grid | Midplane |
|---|---:|---:|
| ne | 11,173 | 0 |
| ni | 78,745 | 0 |
| Tpar_e | 26,308 | 0 |
| Tpar_i | 586,618 | 0 |
| Tperp_e | 24,211 | 0 |
| Tperp_i | 456,655 | 0 |

A vs B absolute discrepancy, median / P90. † at least one pair under-sampled (inconclusive); ‡ possible drift. No pair removed.

| Metric | Unit | Edge | Separatrix | SOL |
|---|---|---:|---:|---:|
| Mean electron temperature | eV | 2.632 / 5.494†‡ | 2.397 / 6.604†‡ | 1.465 / 3.289†‡ |
| Mean ion temperature | eV | 1.007 / 3.231†‡ | 1.645 / 2.772†‡ | 1.128 / 2.527†‡ |
| Mean electron density | 10¹⁹ m⁻³ | 0.03062 / 0.05985†‡ | 0.005301 / 0.0301‡ | 0.008963 / 0.01754†‡ |
| Electron temperature RMS | eV | 0.5625 / 0.7441‡ | 1.237 / 2.007‡ | 0.5964 / 2.323‡ |
| Ion temperature RMS | eV | 0.3716 / 1.377‡ | 0.4143 / 1.32‡ | 0.9473 / 1.313‡ |
| Electron density RMS | 10¹⁹ m⁻³ | 0.01785 / 0.04996‡ | 0.005202 / 0.01745‡ | 0.007245 / 0.01592‡ |
| Electron conductive heat flux | MW/m² | 0.002672 / 0.009983‡ | 0.002109 / 0.004642‡ | 0.001128 / 0.003302‡ |
| Ion conductive heat flux | MW/m² | 0.00173 / 0.003506‡ | 0.000154 / 0.001122‡ | 0.0008631 / 0.001491‡ |
| Electron particle flux | 10²² m⁻² s⁻¹ | 0.01345 / 0.0349‡ | 0.01253 / 0.02441‡ | 0.01339 / 0.01874‡ |
| Ion particle flux | 10²² m⁻² s⁻¹ | 0.01153 / 0.03268‡ | 0.01087 / 0.0225‡ | 0.01273 / 0.01945‡ |
| Binormal E×B kinetic energy spectrum | J/m³ per bin | 0.003619 / 0.007502‡ | 0.003916 / 0.005017‡ | 0.001129 / 0.001668‡ |
| Temporal E×B kinetic energy spectrum | J/m³ per bin | 0.004745 / 0.008098‡ | 0.002896 / 0.003375‡ | 0.0004542 / 0.0006388‡ |
| Density temporal correlation | µs | 0.02762 / 0.186‡ | 0.06942 / 0.175‡ | 0.7002 / 1.876‡ |
| Density binormal correlation | mm | 0.8404 / 1.495‡ | 0.5191 / 1.007‡ | 1.313 / 2.761‡ |
| Density fluctuation Wasserstein distance | 10¹⁹ m⁻³ | 0.01728 / 0.03719‡ | 0.0112 / 0.01958‡ | 0.00865 / 0.01321‡ |
| Density extreme frequency | percentage points | 0.163 / 0.4739†‡ | 0.1087 / 0.3652†‡ | 0.663 / 1.239‡ |

### Signed fluxes

Median across runs for A / B separately; do not subtract these medians to obtain the discrepancy.

| Quantity | Unit | Edge | Separatrix | SOL |
|---|---|---:|---:|---:|
| Electron conductive heat flux | MW/m² | +0.02904 / +0.03026 | +0.01556 / +0.01837 | +0.008299 / +0.009602 |
| Ion conductive heat flux | MW/m² | +0.01153 / +0.012 | -0.001182 / -0.0003424 | +0.003323 / +0.003434 |
| Electron particle flux | 10²² m⁻² s⁻¹ | +0.04796 / +0.06004 | +0.09393 / +0.0959 | +0.05113 / +0.06187 |
| Ion particle flux | 10²² m⁻² s⁻¹ | -0.06374 / -0.06313 | +0.04778 / +0.0633 | +0.0351 / +0.04453 |

### Components and tails

Absolute discrepancy, median / P90. Spectral bands divide the non-DC bins into thirds.

| Metric | Unit | Edge | Separatrix | SOL |
|---|---|---:|---:|---:|
| Qe · par | MW/m² | 0.0006926 / 0.002204‡ | 0.0005046 / 0.0009848‡ | 0.0003459 / 0.0008604‡ |
| Qe · perp | MW/m² | 0.002681 / 0.007169‡ | 0.001604 / 0.003688‡ | 0.0007824 / 0.002442‡ |
| Qi · par | MW/m² | 0.0007826 / 0.002456‡ | 0.0004899 / 0.001321‡ | 0.0002179 / 0.001544‡ |
| Qi · perp | MW/m² | 0.0006674 / 0.001442‡ | 0.00038 / 0.0005525‡ | 0.000553 / 0.001599‡ |
| Energy · y · low | J/m³ per bin | 0.00672 / 0.01703‡ | 0.01059 / 0.01394‡ | 0.003106 / 0.004765‡ |
| Energy · y · mid | J/m³ per bin | 0.00375 / 0.005138‡ | 0.0008649 / 0.001447‡ | 0.0001321 / 0.0003281‡ |
| Energy · y · high | J/m³ per bin | 8.773e-05 / 0.0001639‡ | 1.725e-05 / 5.224e-05‡ | 1.263e-05 / 2.069e-05‡ |
| Energy · t · low | J/m³ per bin | 0.008084 / 0.01665‡ | 0.005318 / 0.006155‡ | 0.001248 / 0.001856‡ |
| Energy · t · mid | J/m³ per bin | 0.002781 / 0.003384‡ | 0.001531 / 0.001873‡ | 2.412e-05 / 6.484e-05‡ |
| Energy · t · high | J/m³ per bin | 0.002878 / 0.004373‡ | 0.001654 / 0.002932‡ | 3.791e-06 / 1.49e-05‡ |
| Te · Wasserstein | eV | 0.5199 / 0.6393‡ | 1.037 / 2.223‡ | 0.8424 / 1.873‡ |
| Te · temporal | µs | 0.07013 / 0.1022‡ | 0.08542 / 0.2886‡ | 1.436 / 1.995‡ |
| Te · binormal | mm | 0.6789 / 0.9397‡ | 0.7047 / 1.288‡ | 1.914 / 2.952‡ |
| Te · lower | percentage points | 0.1087 / 0.8848†‡ | 3.469e-16 / 0.3261†‡ | 0 / 0† |
| Te · upper | percentage points | 0.1848 / 0.6348†‡ | 0 / 0.1043† | 0.1522 / 1.55†‡ |
| Ti · Wasserstein | eV | 0.4624 / 1.136‡ | 0.4503 / 1.021‡ | 0.8114 / 1.322‡ |
| Ti · temporal | µs | 0.06035 / 0.1262‡ | 0.2821 / 0.8859‡ | 0.4762 / 2.678‡ |
| Ti · binormal | mm | 0.4919 / 0.8115‡ | 1.145 / 2.138‡ | 0.8076 / 1.887‡ |
| Ti · lower | percentage points | 0.2283 / 1.324†‡ | 0.1413 / 1.439†‡ | 0.1304 / 0.4087†‡ |
| Ti · upper | percentage points | 0.2065 / 1.37†‡ | 0.1196 / 1.202†‡ | 0.06522 / 1.037† |
| ne · lower | percentage points | 0.163 / 0.4739†‡ | 0 / 0† | 0 / 0.1196† |
| ne · upper | percentage points | 0 / 0† | 0.1087 / 0.3652†‡ | 0.663 / 1.265‡ |
| ni · Wasserstein | 10¹⁹ m⁻³ | 0.02263 / 0.03909‡ | 0.01222 / 0.02286‡ | 0.008008 / 0.01175‡ |
| ni · temporal | µs | 0.04541 / 0.1769‡ | 0.05354 / 0.1666‡ | 0.8361 / 1.497‡ |
| ni · binormal | mm | 0.6516 / 1.375‡ | 0.5937 / 1.041‡ | 1.069 / 2.249‡ |
| ni · lower | percentage points | 0.1522 / 0.4261†‡ | 0 / 0† | 0 / 0.08696† |
| ni · upper | percentage points | 0 / 0† | 0.2174 / 0.3†‡ | 0.7174 / 1.167‡ |
| phi · Wasserstein | V | 3.112 / 5.386‡ | 1.614 / 3.706‡ | 3.605 / 9.064†‡ |
| phi · temporal | µs | 2.153 / 4.771‡ | 0.4145 / 0.8783‡ | 1.683 / 3.28†‡ |
| phi · binormal | mm | unresolved (1/8)†‡ | 0.4102 / 2.54‡ | 2.334 / 3.103†‡ |
| phi · lower | percentage points | 0.1304 / 0.5435† | 0 / 0.2304† | 0 / 0.07826†‡ |
| phi · upper | percentage points | 0 / 0.2348† | 0.06522 / 0.3783†‡ | 0.6522 / 1.976†‡ |

### Edge-to-separatrix gradients

| Field | Unit | Median / P90 absolute discrepancy |
|---|---|---:|
| Te | eV/m | 113.5 / 149.1 |
| Ti | eV/m | 44.1 / 76.41 |
| ne | m⁻⁴ | 2.019e+19 / 3.04e+19 |
| ni | m⁻⁴ | 2.228e+19 / 2.945e+19 |
| phi | V/m | 324.8 / 588.7 |

## moment9 · k1.8_absdelta0.60 (8 runs, 4,620 origins)

### Persistence · +2 µs

Train32 scales, validation targets. Eight consecutive history frames required. Equal run weights.

| Field | Standardized MSE |
|---|---:|
| elc_M0 | 0.023291 |
| ion_M0 | 0.034304 |
| elc_M1 | 1.111 |
| ion_M1 | 0.10381 |
| elc_M2par | 0.01695 |
| ion_M2par | 0.03531 |
| elc_M2perp | 0.023596 |
| ion_M2perp | 0.03461 |
| phi | 0.0483 |
| **Next-frame loss** | **0.15902** |

### Sensitivity to individual cells

No masking. Shares of each field’s squared copy error within a run. Top ten = ten largest cell transitions. Flagged = nonpositive density or directional temperature in either species at either endpoint, same cell. A zero denominator has no share.

| Field | Top ten · median / max | Flagged · median / max |
|---|---:|---:|
| elc_M0 | 0.0176% / 0.02782% | 0.365% / 0.5239% |
| ion_M0 | 0.01701% / 0.02421% | 0.5611% / 0.7574% |
| elc_M1 | 0.02681% / 0.0359% | 0.04753% / 0.1228% |
| ion_M1 | 0.0349% / 0.04869% | 0.3011% / 0.4572% |
| elc_M2par | 0.02794% / 0.04022% | 0.1646% / 0.4171% |
| ion_M2par | 0.02019% / 0.03351% | 0.2622% / 0.5719% |
| elc_M2perp | 0.02225% / 0.03372% | 0.1454% / 0.335% |
| ion_M2perp | 0.02221% / 0.03874% | 0.3496% / 0.6551% |
| phi | 0.02289% / 0.03179% | 1.961% / 2.734% |

Nonpositive cell counts. Full grid includes all times; midplane counts only the three reference radii in A and B. Moment temperatures are defined only at positive density.

| Field | Full grid | Midplane |
|---|---:|---:|
| ne | 9,916 | 0 |
| ni | 81,986 | 0 |
| Tpar_e | 26,499 | 0 |
| Tpar_i | 414,759 | 0 |
| Tperp_e | 38,049 | 0 |
| Tperp_i | 254,655 | 0 |

A vs B absolute discrepancy, median / P90. † at least one pair under-sampled (inconclusive); ‡ possible drift. No pair removed.

| Metric | Unit | Edge | Separatrix | SOL |
|---|---|---:|---:|---:|
| Mean electron temperature | eV | 3.671 / 8.853†‡ | 5.012 / 6.673†‡ | 3.13 / 10.32†‡ |
| Mean ion temperature | eV | 3.158 / 8.762†‡ | 5.016 / 12.35†‡ | 3.052 / 14.09†‡ |
| Mean electron density | 10¹⁹ m⁻³ | 0.0613 / 0.1305†‡ | 0.02544 / 0.04386‡ | 0.009423 / 0.01966†‡ |
| Electron temperature RMS | eV | 1.066 / 1.951†‡ | 1.422 / 4.588‡ | 2.33 / 5.877‡ |
| Ion temperature RMS | eV | 0.5117 / 1.354‡ | 0.6185 / 1.436‡ | 0.4331 / 1.408‡ |
| Electron density RMS | 10¹⁹ m⁻³ | 0.02363 / 0.06312‡ | 0.021 / 0.03745‡ | 0.0101 / 0.02112‡ |
| Electron conductive heat flux | MW/m² | 0.003024 / 0.007743‡ | 0.002719 / 0.005014‡ | 0.001843 / 0.00556‡ |
| Ion conductive heat flux | MW/m² | 0.0008178 / 0.003917‡ | 0.0005033 / 0.001381‡ | 0.0004473 / 0.0009296‡ |
| Electron particle flux | 10²² m⁻² s⁻¹ | 0.01271 / 0.03332‡ | 0.01194 / 0.02248‡ | 0.005273 / 0.0216‡ |
| Ion particle flux | 10²² m⁻² s⁻¹ | 0.009246 / 0.03034‡ | 0.01111 / 0.02281‡ | 0.006138 / 0.02022‡ |
| Binormal E×B kinetic energy spectrum | J/m³ per bin | 0.00787 / 0.01681‡ | 0.006952 / 0.009352‡ | 0.0007779 / 0.00155†‡ |
| Temporal E×B kinetic energy spectrum | J/m³ per bin | 0.008351 / 0.01021‡ | 0.002639 / 0.003999‡ | 0.0002967 / 0.0004627†‡ |
| Density temporal correlation | µs | 0.08205 / 0.1721‡ | 0.2482 / 0.3735‡ | 0.7265 / 2.184‡ |
| Density binormal correlation | mm | 0.7842 / 1.383‡ | 0.4042 / 0.9138‡ | 1.093 / 2.299‡ |
| Density fluctuation Wasserstein distance | 10¹⁹ m⁻³ | 0.02237 / 0.05395‡ | 0.01839 / 0.03239‡ | 0.009438 / 0.01773‡ |
| Density extreme frequency | percentage points | 0.4022 / 1.009†‡ | 0.5761 / 0.7283†‡ | 0.2717 / 1.235†‡ |

### Signed fluxes

Median across runs for A / B separately; do not subtract these medians to obtain the discrepancy.

| Quantity | Unit | Edge | Separatrix | SOL |
|---|---|---:|---:|---:|
| Electron conductive heat flux | MW/m² | +0.02099 / +0.01713 | +0.01812 / +0.01652 | +0.01017 / +0.006067 |
| Ion conductive heat flux | MW/m² | +0.007818 / +0.005691 | -0.001639 / -0.001388 | -5.189e-05 / +0.0003885 |
| Electron particle flux | 10²² m⁻² s⁻¹ | +0.104 / +0.0989 | +0.09686 / +0.08881 | +0.04633 / +0.03545 |
| Ion particle flux | 10²² m⁻² s⁻¹ | -0.02 / -0.02448 | +0.0613 / +0.05833 | +0.0338 / +0.02494 |

### Components and tails

Absolute discrepancy, median / P90. Spectral bands divide the non-DC bins into thirds.

| Metric | Unit | Edge | Separatrix | SOL |
|---|---|---:|---:|---:|
| Qe · par | MW/m² | 0.0005361 / 0.002061‡ | 0.0004542 / 0.001124‡ | 0.0003882 / 0.001463‡ |
| Qe · perp | MW/m² | 0.002017 / 0.006274‡ | 0.002159 / 0.004329‡ | 0.001455 / 0.004097‡ |
| Qi · par | MW/m² | 0.0004813 / 0.002013‡ | 0.0008851 / 0.00174‡ | 0.0001824 / 0.001429‡ |
| Qi · perp | MW/m² | 0.0006403 / 0.001903‡ | 0.00072 / 0.001157‡ | 0.0004741 / 0.001512‡ |
| Energy · y · low | J/m³ per bin | 0.01566 / 0.03272‡ | 0.01727 / 0.02592‡ | 0.002008 / 0.004261†‡ |
| Energy · y · mid | J/m³ per bin | 0.009952 / 0.0185‡ | 0.002036 / 0.003635‡ | 0.0002255 / 0.0004121†‡ |
| Energy · y · high | J/m³ per bin | 0.0002162 / 0.0005762‡ | 8.844e-05 / 0.0001544‡ | 7.587e-06 / 1.462e-05†‡ |
| Energy · t · low | J/m³ per bin | 0.01229 / 0.01622‡ | 0.004971 / 0.00743‡ | 0.0008517 / 0.001319†‡ |
| Energy · t · mid | J/m³ per bin | 0.007292 / 0.01025‡ | 0.002129 / 0.00295‡ | 2.024e-05 / 3.741e-05†‡ |
| Energy · t · high | J/m³ per bin | 0.005216 / 0.006914‡ | 0.0008685 / 0.001709‡ | 1.294e-06 / 5.747e-06†‡ |
| Te · Wasserstein | eV | 1 / 1.742†‡ | 1.211 / 4.247‡ | 2.044 / 5.022‡ |
| Te · temporal | µs | 0.05229 / 0.2281†‡ | 0.2178 / 0.54‡ | 1.767 / 4.367‡ |
| Te · binormal | mm | 0.9673 / 1.701†‡ | 0.3925 / 1.386‡ | 1.225 / 3.036‡ |
| Te · lower | percentage points | 0 / 0.2391† | 0.4783 / 1.309†‡ | 0 / 0.5848† |
| Te · upper | percentage points | 0.1957 / 1.461†‡ | 0 / 0.09565† | 0.3043 / 4.07†‡ |
| Ti · Wasserstein | eV | 0.4875 / 1.241‡ | 0.5725 / 1.543‡ | 0.9193 / 1.416‡ |
| Ti · temporal | µs | 0.1075 / 0.2397‡ | 0.8014 / 2.104‡ | 0.8029 / 1.898‡ |
| Ti · binormal | mm | 0.6923 / 1.189‡ | 2.212 / 3.43‡ | 0.827 / 2.479‡ |
| Ti · lower | percentage points | 0.04348 / 0.2804†‡ | 0 / 1.761†‡ | 0.2065 / 2.302†‡ |
| Ti · upper | percentage points | 0.02174 / 0.5478†‡ | 0.25 / 2.622†‡ | 0.06522 / 1.728†‡ |
| ne · lower | percentage points | 0.2717 / 0.9826†‡ | 0 / 0† | 0 / 0† |
| ne · upper | percentage points | 0 / 0.1522†‡ | 0.5761 / 0.7283†‡ | 0.2717 / 1.235†‡ |
| ni · Wasserstein | 10¹⁹ m⁻³ | 0.02516 / 0.06121‡ | 0.02249 / 0.03877‡ | 0.008647 / 0.01551‡ |
| ni · temporal | µs | 0.1041 / 0.1401‡ | 0.1782 / 0.3669‡ | 0.4592 / 1.864‡ |
| ni · binormal | mm | 0.7571 / 1.216‡ | 0.4819 / 0.8228‡ | 1.249 / 2.013‡ |
| ni · lower | percentage points | 0.4022 / 0.8783†‡ | 0 / 0† | 0 / 0† |
| ni · upper | percentage points | 0 / 0.08696† | 0.6957 / 0.8348†‡ | 0.2826 / 1.109†‡ |
| phi · Wasserstein | V | 3.443 / 5.073‡ | 2.539 / 4.663‡ | 5.249 / 8.596†‡ |
| phi · temporal | µs | 0.07009 / 1.909‡ | 0.36 / 0.5474‡ | 1.866 / 4.272†‡ |
| phi · binormal | mm | unresolved (7/8)†‡ | 0.817 / 1.377‡ | 2.449 / 4.111†‡ |
| phi · lower | percentage points | 0.163 / 0.2804†‡ | 0.1304 / 0.7848†‡ | 0 / 0† |
| phi · upper | percentage points | 0.1087 / 0.5435†‡ | 0.5109 / 1.18†‡ | 1.261 / 2.03†‡ |

### Edge-to-separatrix gradients

| Field | Unit | Median / P90 absolute discrepancy |
|---|---|---:|
| Te | eV/m | 288.1 / 373.7 |
| Ti | eV/m | 76.97 / 282.8 |
| ne | m⁻⁴ | 2.714e+19 / 6.76e+19 |
| ni | m⁻⁴ | 3.044e+19 / 6.523e+19 |
| phi | V/m | 414.1 / 938 |

## core · All validation (16 runs, 12,528 origins)

### Persistence · +2 µs

Train32 scales, validation targets. Eight consecutive history frames required. Equal run weights.

| Field | Standardized MSE |
|---|---:|
| ne | 0.024939 |
| ni | 0.037151 |
| ue | 0.43744 |
| ui | 13.856 |
| Tpar_e | 0.017915 |
| Tpar_i | 167.41 |
| Tperp_e | 0.32515 |
| Tperp_i | 11.02 |
| phi | 0.03708 |
| **Next-frame loss** | **21.462** |

### Sensitivity to individual cells

No masking. Shares of each field’s squared copy error within a run. Top ten = ten largest cell transitions. Flagged = nonpositive density or directional temperature in either species at either endpoint, same cell. A zero denominator has no share.

| Field | Top ten · median / max | Flagged · median / max |
|---|---:|---:|
| ne | 0.01661% / 0.02782% | 0.5466% / 0.9958% |
| ni | 0.01674% / 0.02421% | 0.7838% / 1.491% |
| ue | 97.12% / 99.92% | 99.8% / 100% |
| ui | 96.96% / 99.98% | 100% / 100% |
| Tpar_e | 99.99% / 100% | 100% / 100% |
| Tpar_i | 99.98% / 100% | 100% / 100% |
| Tperp_e | 96.45% / 99.91% | 99.78% / 100% |
| Tperp_i | 97.64% / 99.98% | 100% / 100% |
| phi | 0.02934% / 0.07128% | 3.315% / 6.707% |

Nonpositive cell counts. Full grid includes all times; midplane counts only the three reference radii in A and B. Moment temperatures are defined only at positive density.

| Field | Full grid | Midplane |
|---|---:|---:|
| ne | 21,089 | 0 |
| ni | 160,731 | 0 |
| Tpar_e | 60,439 | 0 |
| Tpar_i | 1,207,212 | 0 |
| Tperp_e | 67,040 | 0 |
| Tperp_i | 739,968 | 0 |

A vs B absolute discrepancy, median / P90. † at least one pair under-sampled (inconclusive); ‡ possible drift. No pair removed.

| Metric | Unit | Edge | Separatrix | SOL |
|---|---|---:|---:|---:|
| Mean electron temperature | eV | 3.186 / 6.027†‡ | 3.438 / 6.974†‡ | 2.258 / 7.414†‡ |
| Mean ion temperature | eV | 1.539 / 6.332†‡ | 2.134 / 7.217†‡ | 2.032 / 6.942†‡ |
| Mean electron density | 10¹⁹ m⁻³ | 0.04649 / 0.1081†‡ | 0.01227 / 0.04138‡ | 0.009423 / 0.01995†‡ |
| Electron temperature RMS | eV | 0.6375 / 1.375†‡ | 1.274 / 3.762‡ | 1.32 / 4.698‡ |
| Ion temperature RMS | eV | 0.3636 / 1.37‡ | 0.5708 / 1.567‡ | 0.5522 / 1.367‡ |
| Electron density RMS | 10¹⁹ m⁻³ | 0.02257 / 0.05758‡ | 0.01082 / 0.03605‡ | 0.009254 / 0.01786‡ |
| Electron conductive heat flux | MW/m² | 0.002891 / 0.009917‡ | 0.002419 / 0.005231‡ | 0.001469 / 0.004954‡ |
| Ion conductive heat flux | MW/m² | 0.001373 / 0.003936‡ | 0.0004615 / 0.001496‡ | 0.0005013 / 0.001472‡ |
| Electron particle flux | 10²² m⁻² s⁻¹ | 0.01276 / 0.03613‡ | 0.01194 / 0.02468‡ | 0.01088 / 0.02126‡ |
| Ion particle flux | 10²² m⁻² s⁻¹ | 0.009779 / 0.03183‡ | 0.01109 / 0.02388‡ | 0.01062 / 0.02058‡ |
| Binormal E×B kinetic energy spectrum | J/m³ per bin | 0.006363 / 0.01296‡ | 0.004148 / 0.008753‡ | 0.0008947 / 0.001792†‡ |
| Temporal E×B kinetic energy spectrum | J/m³ per bin | 0.006183 / 0.01023‡ | 0.002781 / 0.003609‡ | 0.0003802 / 0.0006025†‡ |
| Density temporal correlation | µs | 0.06804 / 0.1723‡ | 0.1359 / 0.3061‡ | 0.7084 / 1.972‡ |
| Density binormal correlation | mm | 0.8404 / 1.425‡ | 0.4724 / 0.9152‡ | 1.097 / 2.587‡ |
| Density fluctuation Wasserstein distance | 10¹⁹ m⁻³ | 0.02127 / 0.04776‡ | 0.01477 / 0.03098‡ | 0.008994 / 0.01536‡ |
| Density extreme frequency | percentage points | 0.2391 / 0.837†‡ | 0.3152 / 0.6848†‡ | 0.3913 / 1.283†‡ |

### Signed fluxes

Median across runs for A / B separately; do not subtract these medians to obtain the discrepancy.

| Quantity | Unit | Edge | Separatrix | SOL |
|---|---|---:|---:|---:|
| Electron conductive heat flux | MW/m² | +0.02723 / +0.02477 | +0.01723 / +0.01861 | +0.009163 / +0.007898 |
| Ion conductive heat flux | MW/m² | +0.009827 / +0.007766 | -0.001777 / -0.00133 | +0.00176 / +0.001756 |
| Electron particle flux | 10²² m⁻² s⁻¹ | +0.05668 / +0.06433 | +0.09445 / +0.09312 | +0.04914 / +0.04836 |
| Ion particle flux | 10²² m⁻² s⁻¹ | -0.06367 / -0.06306 | +0.05284 / +0.06321 | +0.03486 / +0.03684 |

### Components and tails

Absolute discrepancy, median / P90. Spectral bands divide the non-DC bins into thirds.

| Metric | Unit | Edge | Separatrix | SOL |
|---|---|---:|---:|---:|
| Qe · par | MW/m² | 0.0006461 / 0.002022‡ | 0.0005264 / 0.001121‡ | 0.000348 / 0.001223‡ |
| Qe · perp | MW/m² | 0.002082 / 0.00745‡ | 0.002015 / 0.004122‡ | 0.001121 / 0.003731‡ |
| Qi · par | MW/m² | 0.000647 / 0.002224‡ | 0.0008508 / 0.001894‡ | 0.0002411 / 0.001516‡ |
| Qi · perp | MW/m² | 0.0006242 / 0.001904‡ | 0.0006648 / 0.001055‡ | 0.0005223 / 0.001602‡ |
| Energy · y · low | J/m³ per bin | 0.01353 / 0.02669‡ | 0.01094 / 0.02368‡ | 0.002525 / 0.005181†‡ |
| Energy · y · mid | J/m³ per bin | 0.005079 / 0.01232‡ | 0.001443 / 0.003066‡ | 0.0002144 / 0.0003937†‡ |
| Energy · y · high | J/m³ per bin | 0.0001597 / 0.000411‡ | 4.765e-05 / 0.0001159‡ | 9.108e-06 / 1.946e-05†‡ |
| Energy · t · low | J/m³ per bin | 0.009449 / 0.01642‡ | 0.005155 / 0.006743‡ | 0.001086 / 0.001738†‡ |
| Energy · t · mid | J/m³ per bin | 0.003463 / 0.009251‡ | 0.001739 / 0.002363‡ | 2.412e-05 / 4.23e-05†‡ |
| Energy · t · high | J/m³ per bin | 0.004102 / 0.006158‡ | 0.001205 / 0.002471‡ | 2.561e-06 / 1.265e-05†‡ |
| Te · Wasserstein | eV | 0.5347 / 1.231†‡ | 1.201 / 3.658‡ | 1.392 / 3.768‡ |
| Te · temporal | µs | 0.06356 / 0.2228†‡ | 0.1447 / 0.5248‡ | 1.514 / 3.471‡ |
| Te · binormal | mm | 0.7473 / 1.418†‡ | 0.5223 / 1.523‡ | 1.582 / 2.983‡ |
| Te · lower | percentage points | 0 / 0.6087†‡ | 0.1413 / 1.098†‡ | 0 / 0.02174† |
| Te · upper | percentage points | 0.163 / 1.087†‡ | 0 / 0.1522† | 0.2174 / 3.196†‡ |
| Ti · Wasserstein | eV | 0.455 / 1.225‡ | 0.5424 / 1.37‡ | 0.8989 / 1.455‡ |
| Ti · temporal | µs | 0.08942 / 0.1529‡ | 0.4671 / 1.588‡ | 0.6924 / 2.6‡ |
| Ti · binormal | mm | 0.4984 / 1.015‡ | 1.714 / 2.822‡ | 0.8624 / 2.4‡ |
| Ti · lower | percentage points | 0.08696 / 0.9239†‡ | 0.04348 / 2.696†‡ | 0.2283 / 1.62†‡ |
| Ti · upper | percentage points | 0.04348 / 1.511†‡ | 0.1739 / 1.837†‡ | 0.04348 / 2.033†‡ |
| ne · lower | percentage points | 0.25 / 0.837†‡ | 0 / 0† | 0 / 0.04348† |
| ne · upper | percentage points | 0 / 0.06522†‡ | 0.3152 / 0.6848†‡ | 0.3913 / 1.326†‡ |
| ni · Wasserstein | 10¹⁹ m⁻³ | 0.02418 / 0.04818‡ | 0.01399 / 0.03705‡ | 0.008172 / 0.01366‡ |
| ni · temporal | µs | 0.07915 / 0.149‡ | 0.08509 / 0.2841‡ | 0.5342 / 1.617‡ |
| ni · binormal | mm | 0.6516 / 1.248‡ | 0.5937 / 0.8985‡ | 1.249 / 2.087‡ |
| ni · lower | percentage points | 0.2065 / 0.7935†‡ | 0 / 0† | 0 / 0.04348† |
| ni · upper | percentage points | 0 / 0.04348† | 0.25 / 0.7609†‡ | 0.413 / 1.25†‡ |
| phi · Wasserstein | V | 3.112 / 5.137‡ | 2.099 / 3.915‡ | 4.277 / 9.267†‡ |
| phi · temporal | µs | 0.7082 / 4.738‡ | 0.36 / 0.6864‡ | 1.695 / 4.052†‡ |
| phi · binormal | mm | unresolved (8/16)†‡ | 0.5831 / 1.688‡ | 2.384 / 3.14†‡ |
| phi · lower | percentage points | 0.163 / 0.4565†‡ | 0.06522 / 0.5†‡ | 0 / 0†‡ |
| phi · upper | percentage points | 0.04348 / 0.3696†‡ | 0.1522 / 1.033†‡ | 0.8261 / 2†‡ |

### Edge-to-separatrix gradients

| Field | Unit | Median / P90 absolute discrepancy |
|---|---|---:|
| Te | eV/m | 134.5 / 340.7 |
| Ti | eV/m | 51.32 / 188.5 |
| ne | m⁻⁴ | 2.443e+19 / 5.464e+19 |
| ni | m⁻⁴ | 2.525e+19 / 5.362e+19 |
| phi | V/m | 388 / 881.8 |

## core · k1.2_absdelta0.15 (8 runs, 7,908 origins)

### Persistence · +2 µs

Train32 scales, validation targets. Eight consecutive history frames required. Equal run weights.

| Field | Standardized MSE |
|---|---:|
| ne | 0.026587 |
| ni | 0.039999 |
| ue | 0.1556 |
| ui | 27.1 |
| Tpar_e | 0.0020073 |
| Tpar_i | 334.76 |
| Tperp_e | 0.047024 |
| Tperp_i | 20.114 |
| phi | 0.025861 |
| **Next-frame loss** | **42.475** |

### Sensitivity to individual cells

No masking. Shares of each field’s squared copy error within a run. Top ten = ten largest cell transitions. Flagged = nonpositive density or directional temperature in either species at either endpoint, same cell. A zero denominator has no share.

| Field | Top ten · median / max | Flagged · median / max |
|---|---:|---:|
| ne | 0.01394% / 0.01722% | 0.7765% / 0.9958% |
| ni | 0.01528% / 0.02329% | 1.176% / 1.491% |
| ue | 95.11% / 99.54% | 99.78% / 99.98% |
| ui | 99.08% / 99.98% | 100% / 100% |
| Tpar_e | 99.97% / 100% | 100% / 100% |
| Tpar_i | 100% / 100% | 100% / 100% |
| Tperp_e | 95.88% / 99.82% | 99.76% / 99.99% |
| Tperp_i | 98.43% / 99.98% | 100% / 100% |
| phi | 0.03746% / 0.07128% | 4.76% / 6.707% |

Nonpositive cell counts. Full grid includes all times; midplane counts only the three reference radii in A and B. Moment temperatures are defined only at positive density.

| Field | Full grid | Midplane |
|---|---:|---:|
| ne | 11,173 | 0 |
| ni | 78,745 | 0 |
| Tpar_e | 30,545 | 0 |
| Tpar_i | 688,679 | 0 |
| Tperp_e | 26,259 | 0 |
| Tperp_i | 478,144 | 0 |

A vs B absolute discrepancy, median / P90. † at least one pair under-sampled (inconclusive); ‡ possible drift. No pair removed.

| Metric | Unit | Edge | Separatrix | SOL |
|---|---|---:|---:|---:|
| Mean electron temperature | eV | 2.685 / 5.596†‡ | 2.331 / 6.639‡ | 1.484 / 3.245†‡ |
| Mean ion temperature | eV | 1.023 / 3.224†‡ | 1.642 / 2.679†‡ | 1.132 / 2.539‡ |
| Mean electron density | 10¹⁹ m⁻³ | 0.03062 / 0.05985†‡ | 0.005301 / 0.0301‡ | 0.008963 / 0.01754†‡ |
| Electron temperature RMS | eV | 0.5763 / 0.7772‡ | 1.274 / 2.015‡ | 0.5929 / 2.289‡ |
| Ion temperature RMS | eV | 0.3636 / 1.376‡ | 0.4016 / 1.389‡ | 0.9864 / 1.35‡ |
| Electron density RMS | 10¹⁹ m⁻³ | 0.01785 / 0.04996‡ | 0.005202 / 0.01745‡ | 0.007245 / 0.01592‡ |
| Electron conductive heat flux | MW/m² | 0.002664 / 0.009886‡ | 0.002188 / 0.004871‡ | 0.001111 / 0.003309‡ |
| Ion conductive heat flux | MW/m² | 0.001706 / 0.003544‡ | 0.0001757 / 0.001175‡ | 0.0008989 / 0.001539‡ |
| Electron particle flux | 10²² m⁻² s⁻¹ | 0.01348 / 0.03486‡ | 0.01252 / 0.02442‡ | 0.01339 / 0.01874‡ |
| Ion particle flux | 10²² m⁻² s⁻¹ | 0.01151 / 0.03269‡ | 0.01087 / 0.02253‡ | 0.01273 / 0.01945‡ |
| Binormal E×B kinetic energy spectrum | J/m³ per bin | 0.003619 / 0.007502‡ | 0.003916 / 0.005017‡ | 0.001129 / 0.001668‡ |
| Temporal E×B kinetic energy spectrum | J/m³ per bin | 0.004745 / 0.008098‡ | 0.002896 / 0.003375‡ | 0.0004542 / 0.0006388‡ |
| Density temporal correlation | µs | 0.02762 / 0.186‡ | 0.06942 / 0.175‡ | 0.7002 / 1.876‡ |
| Density binormal correlation | mm | 0.8404 / 1.495‡ | 0.5191 / 1.007‡ | 1.313 / 2.761‡ |
| Density fluctuation Wasserstein distance | 10¹⁹ m⁻³ | 0.01728 / 0.03719‡ | 0.0112 / 0.01958‡ | 0.00865 / 0.01321‡ |
| Density extreme frequency | percentage points | 0.163 / 0.4739†‡ | 0.1087 / 0.3652†‡ | 0.663 / 1.239‡ |

### Signed fluxes

Median across runs for A / B separately; do not subtract these medians to obtain the discrepancy.

| Quantity | Unit | Edge | Separatrix | SOL |
|---|---|---:|---:|---:|
| Electron conductive heat flux | MW/m² | +0.02892 / +0.03011 | +0.01587 / +0.01884 | +0.008323 / +0.009583 |
| Ion conductive heat flux | MW/m² | +0.01139 / +0.01183 | -0.00131 / -0.0004171 | +0.003403 / +0.003525 |
| Electron particle flux | 10²² m⁻² s⁻¹ | +0.04783 / +0.05984 | +0.09381 / +0.0958 | +0.05112 / +0.06186 |
| Ion particle flux | 10²² m⁻² s⁻¹ | -0.06367 / -0.06306 | +0.04768 / +0.06321 | +0.03509 / +0.04453 |

### Components and tails

Absolute discrepancy, median / P90. Spectral bands divide the non-DC bins into thirds.

| Metric | Unit | Edge | Separatrix | SOL |
|---|---|---:|---:|---:|
| Qe · par | MW/m² | 0.0006894 / 0.002147‡ | 0.0005264 / 0.000999‡ | 0.0003407 / 0.0008627‡ |
| Qe · perp | MW/m² | 0.00268 / 0.00716‡ | 0.001662 / 0.003889‡ | 0.00077 / 0.002446‡ |
| Qi · par | MW/m² | 0.0007604 / 0.00248‡ | 0.0005761 / 0.001414‡ | 0.0002561 / 0.001532‡ |
| Qi · perp | MW/m² | 0.0006726 / 0.001421‡ | 0.0003942 / 0.0007291‡ | 0.0005686 / 0.001599‡ |
| Energy · y · low | J/m³ per bin | 0.00672 / 0.01703‡ | 0.01059 / 0.01394‡ | 0.003106 / 0.004765‡ |
| Energy · y · mid | J/m³ per bin | 0.00375 / 0.005138‡ | 0.0008649 / 0.001447‡ | 0.0001321 / 0.0003281‡ |
| Energy · y · high | J/m³ per bin | 8.773e-05 / 0.0001639‡ | 1.725e-05 / 5.224e-05‡ | 1.263e-05 / 2.069e-05‡ |
| Energy · t · low | J/m³ per bin | 0.008084 / 0.01665‡ | 0.005318 / 0.006155‡ | 0.001248 / 0.001856‡ |
| Energy · t · mid | J/m³ per bin | 0.002781 / 0.003384‡ | 0.001531 / 0.001873‡ | 2.412e-05 / 6.484e-05‡ |
| Energy · t · high | J/m³ per bin | 0.002878 / 0.004373‡ | 0.001654 / 0.002932‡ | 3.791e-06 / 1.49e-05‡ |
| Te · Wasserstein | eV | 0.5262 / 0.6314‡ | 1.098 / 2.236‡ | 0.836 / 1.848‡ |
| Te · temporal | µs | 0.06893 / 0.1037‡ | 0.1006 / 0.293‡ | 1.44 / 1.987‡ |
| Te · binormal | mm | 0.6875 / 0.9213‡ | 0.6855 / 1.267‡ | 1.9 / 2.975‡ |
| Te · lower | percentage points | 0.1304 / 0.9196†‡ | 0 / 0.3022†‡ | 0 / 0† |
| Te · upper | percentage points | 0.163 / 0.6478†‡ | 0 / 0.1043† | 0.1522 / 1.572†‡ |
| Ti · Wasserstein | eV | 0.455 / 1.146‡ | 0.443 / 1.063‡ | 0.8455 / 1.327‡ |
| Ti · temporal | µs | 0.05781 / 0.1249‡ | 0.2924 / 0.8561‡ | 0.4881 / 2.657‡ |
| Ti · binormal | mm | 0.4984 / 0.7786‡ | 1.075 / 2.115‡ | 0.8387 / 1.912‡ |
| Ti · lower | percentage points | 0.25 / 1.424†‡ | 0.163 / 1.391†‡ | 0.2283 / 0.3957†‡ |
| Ti · upper | percentage points | 0.2283 / 1.496†‡ | 0.05435 / 1.296†‡ | 0.06522 / 1.022† |
| ne · lower | percentage points | 0.163 / 0.4739†‡ | 0 / 0† | 0 / 0.1196† |
| ne · upper | percentage points | 0 / 0† | 0.1087 / 0.3652†‡ | 0.663 / 1.265‡ |
| ni · Wasserstein | 10¹⁹ m⁻³ | 0.02263 / 0.03909‡ | 0.01222 / 0.02286‡ | 0.008008 / 0.01175‡ |
| ni · temporal | µs | 0.04541 / 0.1769‡ | 0.05354 / 0.1666‡ | 0.8361 / 1.497‡ |
| ni · binormal | mm | 0.6516 / 1.375‡ | 0.5937 / 1.041‡ | 1.069 / 2.249‡ |
| ni · lower | percentage points | 0.1522 / 0.4261†‡ | 0 / 0† | 0 / 0.08696† |
| ni · upper | percentage points | 0 / 0† | 0.2174 / 0.3†‡ | 0.7174 / 1.167‡ |
| phi · Wasserstein | V | 3.112 / 5.386‡ | 1.614 / 3.706‡ | 3.605 / 9.064†‡ |
| phi · temporal | µs | 2.153 / 4.771‡ | 0.4145 / 0.8783‡ | 1.683 / 3.28†‡ |
| phi · binormal | mm | unresolved (1/8)†‡ | 0.4102 / 2.54‡ | 2.334 / 3.103†‡ |
| phi · lower | percentage points | 0.1304 / 0.5435† | 0 / 0.2304† | 0 / 0.07826†‡ |
| phi · upper | percentage points | 0 / 0.2348† | 0.06522 / 0.3783†‡ | 0.6522 / 1.976†‡ |

### Edge-to-separatrix gradients

| Field | Unit | Median / P90 absolute discrepancy |
|---|---|---:|
| Te | eV/m | 111 / 146.8 |
| Ti | eV/m | 42.01 / 77.12 |
| ne | m⁻⁴ | 2.019e+19 / 3.04e+19 |
| ni | m⁻⁴ | 2.228e+19 / 2.945e+19 |
| phi | V/m | 324.8 / 588.7 |

## core · k1.8_absdelta0.60 (8 runs, 4,620 origins)

### Persistence · +2 µs

Train32 scales, validation targets. Eight consecutive history frames required. Equal run weights.

| Field | Standardized MSE |
|---|---:|
| ne | 0.023291 |
| ni | 0.034304 |
| ue | 0.71927 |
| ui | 0.61235 |
| Tpar_e | 0.033823 |
| Tpar_i | 0.051535 |
| Tperp_e | 0.60327 |
| Tperp_i | 1.9262 |
| phi | 0.0483 |
| **Next-frame loss** | **0.45026** |

### Sensitivity to individual cells

No masking. Shares of each field’s squared copy error within a run. Top ten = ten largest cell transitions. Flagged = nonpositive density or directional temperature in either species at either endpoint, same cell. A zero denominator has no share.

| Field | Top ten · median / max | Flagged · median / max |
|---|---:|---:|
| ne | 0.0176% / 0.02782% | 0.3871% / 0.5412% |
| ni | 0.01701% / 0.02421% | 0.5966% / 0.7773% |
| ue | 97.44% / 99.92% | 99.81% / 100% |
| ui | 95.33% / 98.62% | 100% / 100% |
| Tpar_e | 99.99% / 100% | 100% / 100% |
| Tpar_i | 99.97% / 100% | 100% / 100% |
| Tperp_e | 97.37% / 99.91% | 99.95% / 100% |
| Tperp_i | 96.64% / 99.89% | 100% / 100% |
| phi | 0.02289% / 0.03179% | 2.267% / 2.806% |

Nonpositive cell counts. Full grid includes all times; midplane counts only the three reference radii in A and B. Moment temperatures are defined only at positive density.

| Field | Full grid | Midplane |
|---|---:|---:|
| ne | 9,916 | 0 |
| ni | 81,986 | 0 |
| Tpar_e | 29,894 | 0 |
| Tpar_i | 518,533 | 0 |
| Tperp_e | 40,781 | 0 |
| Tperp_i | 261,824 | 0 |

A vs B absolute discrepancy, median / P90. † at least one pair under-sampled (inconclusive); ‡ possible drift. No pair removed.

| Metric | Unit | Edge | Separatrix | SOL |
|---|---|---:|---:|---:|
| Mean electron temperature | eV | 3.708 / 8.903†‡ | 4.88 / 6.659†‡ | 3.062 / 10.26†‡ |
| Mean ion temperature | eV | 3.08 / 8.771†‡ | 5.105 / 12.51†‡ | 3.051 / 14.06†‡ |
| Mean electron density | 10¹⁹ m⁻³ | 0.0613 / 0.1305†‡ | 0.02544 / 0.04386‡ | 0.009423 / 0.01966†‡ |
| Electron temperature RMS | eV | 1.047 / 1.907†‡ | 1.436 / 4.499‡ | 2.313 / 5.828‡ |
| Ion temperature RMS | eV | 0.5187 / 1.347‡ | 0.6453 / 1.677‡ | 0.4577 / 1.369‡ |
| Electron density RMS | 10¹⁹ m⁻³ | 0.02363 / 0.06312‡ | 0.021 / 0.03745‡ | 0.0101 / 0.02112‡ |
| Electron conductive heat flux | MW/m² | 0.002952 / 0.007524‡ | 0.002799 / 0.005078‡ | 0.001784 / 0.005545‡ |
| Ion conductive heat flux | MW/m² | 0.0007994 / 0.003784‡ | 0.0005705 / 0.001411‡ | 0.0004549 / 0.0009399‡ |
| Electron particle flux | 10²² m⁻² s⁻¹ | 0.01276 / 0.03331‡ | 0.01194 / 0.02247‡ | 0.005273 / 0.0216‡ |
| Ion particle flux | 10²² m⁻² s⁻¹ | 0.009232 / 0.03034‡ | 0.01109 / 0.02282‡ | 0.006138 / 0.02021‡ |
| Binormal E×B kinetic energy spectrum | J/m³ per bin | 0.00787 / 0.01681‡ | 0.006952 / 0.009352‡ | 0.0007779 / 0.00155†‡ |
| Temporal E×B kinetic energy spectrum | J/m³ per bin | 0.008351 / 0.01021‡ | 0.002639 / 0.003999‡ | 0.0002967 / 0.0004627†‡ |
| Density temporal correlation | µs | 0.08205 / 0.1721‡ | 0.2482 / 0.3735‡ | 0.7265 / 2.184‡ |
| Density binormal correlation | mm | 0.7842 / 1.383‡ | 0.4042 / 0.9138‡ | 1.093 / 2.299‡ |
| Density fluctuation Wasserstein distance | 10¹⁹ m⁻³ | 0.02237 / 0.05395‡ | 0.01839 / 0.03239‡ | 0.009438 / 0.01773‡ |
| Density extreme frequency | percentage points | 0.4022 / 1.009†‡ | 0.5761 / 0.7283†‡ | 0.2717 / 1.235†‡ |

### Signed fluxes

Median across runs for A / B separately; do not subtract these medians to obtain the discrepancy.

| Quantity | Unit | Edge | Separatrix | SOL |
|---|---|---:|---:|---:|
| Electron conductive heat flux | MW/m² | +0.02075 / +0.01686 | +0.01864 / +0.01708 | +0.01017 / +0.006064 |
| Ion conductive heat flux | MW/m² | +0.007528 / +0.005517 | -0.001867 / -0.001467 | -1.093e-06 / +0.000443 |
| Electron particle flux | 10²² m⁻² s⁻¹ | +0.1038 / +0.09875 | +0.09668 / +0.08867 | +0.04631 / +0.03544 |
| Ion particle flux | 10²² m⁻² s⁻¹ | -0.01995 / -0.02443 | +0.0612 / +0.05825 | +0.03378 / +0.02493 |

### Components and tails

Absolute discrepancy, median / P90. Spectral bands divide the non-DC bins into thirds.

| Metric | Unit | Edge | Separatrix | SOL |
|---|---|---:|---:|---:|
| Qe · par | MW/m² | 0.0004992 / 0.001991‡ | 0.0004868 / 0.001167‡ | 0.0003791 / 0.001459‡ |
| Qe · perp | MW/m² | 0.001945 / 0.006174‡ | 0.002299 / 0.004381‡ | 0.001405 / 0.004086‡ |
| Qi · par | MW/m² | 0.0004736 / 0.001946‡ | 0.001004 / 0.001783‡ | 0.0001871 / 0.001456‡ |
| Qi · perp | MW/m² | 0.0006242 / 0.001837‡ | 0.0008811 / 0.001185‡ | 0.000492 / 0.001506‡ |
| Energy · y · low | J/m³ per bin | 0.01566 / 0.03272‡ | 0.01727 / 0.02592‡ | 0.002008 / 0.004261†‡ |
| Energy · y · mid | J/m³ per bin | 0.009952 / 0.0185‡ | 0.002036 / 0.003635‡ | 0.0002255 / 0.0004121†‡ |
| Energy · y · high | J/m³ per bin | 0.0002162 / 0.0005762‡ | 8.844e-05 / 0.0001544‡ | 7.587e-06 / 1.462e-05†‡ |
| Energy · t · low | J/m³ per bin | 0.01229 / 0.01622‡ | 0.004971 / 0.00743‡ | 0.0008517 / 0.001319†‡ |
| Energy · t · mid | J/m³ per bin | 0.007292 / 0.01025‡ | 0.002129 / 0.00295‡ | 2.024e-05 / 3.741e-05†‡ |
| Energy · t · high | J/m³ per bin | 0.005216 / 0.006914‡ | 0.0008685 / 0.001709‡ | 1.294e-06 / 5.747e-06†‡ |
| Te · Wasserstein | eV | 0.9846 / 1.69†‡ | 1.201 / 4.214‡ | 2.015 / 4.996‡ |
| Te · temporal | µs | 0.05005 / 0.238†‡ | 0.2175 / 0.6248‡ | 1.818 / 4.362‡ |
| Te · binormal | mm | 0.9632 / 1.701†‡ | 0.3767 / 1.426‡ | 1.232 / 3.136‡ |
| Te · lower | percentage points | 0 / 0.2522† | 0.587 / 1.424†‡ | 0 / 0.5783† |
| Te · upper | percentage points | 0.2174 / 1.511†‡ | 0 / 0.1087† | 0.2826 / 4.078†‡ |
| Ti · Wasserstein | eV | 0.4943 / 1.236‡ | 0.589 / 1.642‡ | 0.8989 / 1.401‡ |
| Ti · temporal | µs | 0.1035 / 0.2334‡ | 0.8103 / 2.249‡ | 0.8845 / 1.914‡ |
| Ti · binormal | mm | 0.6102 / 1.126‡ | 2.109 / 3.205‡ | 0.8624 / 2.498‡ |
| Ti · lower | percentage points | 0.08696 / 0.2891†‡ | 0.02174 / 2.27†‡ | 0.2283 / 2.357†‡ |
| Ti · upper | percentage points | 0.02174 / 0.5304†‡ | 0.2717 / 2.609†‡ | 0.04348 / 1.704†‡ |
| ne · lower | percentage points | 0.2717 / 0.9826†‡ | 0 / 0† | 0 / 0† |
| ne · upper | percentage points | 0 / 0.1522†‡ | 0.5761 / 0.7283†‡ | 0.2717 / 1.235†‡ |
| ni · Wasserstein | 10¹⁹ m⁻³ | 0.02516 / 0.06121‡ | 0.02249 / 0.03877‡ | 0.008647 / 0.01551‡ |
| ni · temporal | µs | 0.1041 / 0.1401‡ | 0.1782 / 0.3669‡ | 0.4592 / 1.864‡ |
| ni · binormal | mm | 0.7571 / 1.216‡ | 0.4819 / 0.8228‡ | 1.249 / 2.013‡ |
| ni · lower | percentage points | 0.4022 / 0.8783†‡ | 0 / 0† | 0 / 0† |
| ni · upper | percentage points | 0 / 0.08696† | 0.6957 / 0.8348†‡ | 0.2826 / 1.109†‡ |
| phi · Wasserstein | V | 3.443 / 5.073‡ | 2.539 / 4.663‡ | 5.249 / 8.596†‡ |
| phi · temporal | µs | 0.07009 / 1.909‡ | 0.36 / 0.5474‡ | 1.866 / 4.272†‡ |
| phi · binormal | mm | unresolved (7/8)†‡ | 0.817 / 1.377‡ | 2.449 / 4.111†‡ |
| phi · lower | percentage points | 0.163 / 0.2804†‡ | 0.1304 / 0.7848†‡ | 0 / 0† |
| phi · upper | percentage points | 0.1087 / 0.5435†‡ | 0.5109 / 1.18†‡ | 1.261 / 2.03†‡ |

### Edge-to-separatrix gradients

| Field | Unit | Median / P90 absolute discrepancy |
|---|---|---:|
| Te | eV/m | 295.9 / 378.8 |
| Ti | eV/m | 76.88 / 300.8 |
| ne | m⁻⁴ | 2.714e+19 / 6.76e+19 |
| ni | m⁻⁴ | 3.044e+19 / 6.523e+19 |
| phi | V/m | 414.1 / 938 |
