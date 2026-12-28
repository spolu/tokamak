# E10 pilot · What did Axial-T learn about electric drift?

**[FAFT XL C8 · 27 December](c8/README.md)** · [Weights](c8/weights.png) · [Interventions](c8/mechanism.png). The startup-reweighted eight-frame model uses perpendicular potential differences and history. Removing two patch contrasts increased median next-step MSE 33.4× across three validation histories per simulation.

**[E10-SEP · Triangularity and the separatrix scale crossover](sep/README.md)** · [Projected distances](sep/scales.png) · [Boundary check](sep/TRACE.md) · [Even–odd prediction](sep/parity.png). The crossover survives without fixed Fourier bands. The imposed shift also predicts an alternating transport pattern in all 232 simulations. In [E10-SEP-B](sep/phase/README.md), shifting the boundary reversed the mean odd-mode coherence preference in both shapes while the regional crossover survived. One matched pair, 32 µs.

**[Radial crossover replicated · 27 December](replication/README.md)** · [Profiles and pairs](replication/crossover.png) · [Robustness and mechanism](replication/checks.png). Modes 3–5 account for more of the mean NT − PT difference inside the separatrix and modes 1–2 outside. Both regional signs hold in 93/104 further pairs and 102/116 overall.

**[Poloidal pilot · 27 December](surface/README.md)** · [Radial spectrum](surface/radial.png) · [Amplitude, phase and geometry](surface/mechanism.png). The low-mode contrast survives on both sides of the separatrix in a 12-pair pilot. Modes 3–5 account for more of the difference inside, modes 1–2 outside.

[Does negative triangularity separate particle and energy transport?](channels/README.md) · [Paired fluxes and adjacent rings](channels/channels.png) · [Triangularity scan](channels/scan.png)

**Follow-up:** [Density–velocity alignment and triangularity](alignment/README.md) · [Mode contrasts](alignment/shaping.png) · [Forecasts and FAFT](alignment/prediction.png)

[**Earlier E10 + E9 review (PDF)**](report/TCV-ion-transport.pdf) · [Scope and reproduction](report/README.md)

**Second pass:** [FAFT XL 400k · opposing contributions to ion heat](xl/README.md) · [Physical checks](xl/law.png) · [Weight probes](xl/mechanism.png).

**The best one-step model uses differences in electric potential to move density fluctuations in the direction of E×B drift.** It also uses the preceding frame to correct that motion. We traced most of this correction to three temporal attention heads, then intervened on those heads at different times. Their effect on the model survived the check. **Their timing did not yield a better physical law.**

This is a first [E10](../../PROTOCOL.md#e10--extract-a-rule) investigation, not a closure result. We examined [H=1, update 25,000](../E1/h1.md) (validation MSE 0.021676 at +2 µs). All new measurements use **training** histories from eight runs at κ=1.7, δ=±0.6, four powers. No new fits, validation probes, sealed tests or solver restarts. One seed, one architecture, one geometry group. The [code and reproduction notes](../../e10/README.md) specify every window and control. [Public measurements](pilot.json) · [Plots](plot.py).

![Encoder contrasts, signed density response, lag gains and all 90 head interventions](mechanism.png)

## 1 · Two directions stand out in the weights

The first linear layer maps a 2×2×2 patch of nine standardized fields to 192 numbers. We asked which of its 72 input directions it amplifies most. Two simple patterns stand out: **subtract opposite faces of the potential cube**, first in radius x, then in the periodic binormal direction y. Both measure a potential difference perpendicular to the field-line coordinate z.

The leading two right singular vectors overlap that two-dimensional contrast space by **78.8%**, versus **2.0%** at initialization (mean squared principal cosine). For the change in weights since initialization, overlap is **85.7%**. The first two singular values account for only **8.3%** of total squared encoder weight, not 78.8% of its information or forecast skill.

We restored the encoder's action on selected contrasts to its seed-17 initialization. We left the other directions, biases, all subsequent weights, inputs and true targets unchanged. Scores average the nine fields on the full grid.

| Restored direction | Discovery MSE | Change | Change on different windows |
|---|---:|---:|---:|
| None | 0.016769 | — | baseline 0.017034 |
| Radial φ difference | 0.022254 | +32.7% | +30.7% |
| Binormal φ difference | 0.017584 | +4.9% | +4.9% |
| Both | 0.023723 | **+41.5%** | **+40.0%** |
| Field-line φ difference | 0.016779 | +0.06% | +0.04% |
| Patch mean φ | 0.026704 | +59.3% | +59.7% |

For both differences together, 16 random changes of **exactly the same size on each input patch** raised MSE by 0.9–2.5% (median 1.4%). Restoring the learned pair hurt all eight runs on both panels. The patch mean mattered even more, despite its smaller weight change. Its input amplitude differs. Weight size alone does not rank importance.

## 2 · Does the model use those differences as an electric field?

A radial potential gradient should move a density pattern along y. A binormal gradient should move it along x with the opposite sign. We changed **only φ** by a smooth ±1.5 V sine profile throughout each eight-frame history. We compared the resulting change in the network's output with the predicted displacement of its unperturbed forecast over 2 µs. No fitted scale, sign or phase. We removed the binormal mean and used the actual metric and voltage units.

| Interior response | Radial φ → binormal motion | Binormal φ → radial motion |
|---|---:|---:|
| Electron density: cosine / gain | **0.714 / 0.695** | **0.655 / 0.302** |
| Ion density: cosine / gain | 0.702 / 0.664 | 0.636 / 0.329 |
| Electron M1: cosine / gain | 0.573 / 0.423 | 0.136 / 0.078 |
| Electron density: along-gradient control cosine | 0.101 | 0.103 |

Cosine tests direction. Gain 1 would match the signed, first-order transverse displacement in projection. Both density species respond similarly despite opposite charge, as expected for E×B drift. The electron-density projection has the expected sign on **8/8 runs in both directions**. Reverting the two contrasts reduced radial-drive gain from **0.706 to 0.298** on the check windows, relative to the same intact forecast. The electric-field interpretation predicts behavior beyond the weights.

Limits matter. A spatially constant φ offset also changes the forecast (projection 0.119 on the radial-drive template). The radial-drive cosine falls to **0.172** outside the separatrix for the lowest mode, but rises to **0.759** there at mode 8. The model does not implement a universal drift operator. We tested transverse advection only, not the full gyrokinetic equation. Independent φ edits need not satisfy quasineutrality, sheath or radial boundary conditions.

The [H=4 continuation](../E1/h4.md) retains the encoder pattern (80.3% overlap) and signed response (cosines 0.615, 0.659). Direct H=4 has neither here (2.8%; −0.032, 0.048). The continuation inherited H=1 and had more lifetime compute; direct H=4 received fewer optimizer steps. Neither is an independent replication.

## 3 · A short memory in three heads

For a radial drive, the interior electron-density gain was **+1.306** at the newest input, **−0.472** one frame earlier and **−0.138** over all six older inputs combined. The first two signs hold on every run. The model responds more to a newly imposed gradient than a sustained one. That looks like extrapolation, not a simple time average.

We followed the previous frame's signal through each temporal head into this scalar response, counting each path when it first reached the newest frame. **Block.head 1.3, 2.5 and 2.6** together carried −0.341 of −0.472, or **72.2% of the signed correction**. These are derivatives through the network, not raw attention probabilities.

We then restricted those heads at the newest query to their current-time value. On one different history per run, the correction fell **72.5%** (−0.486 → −0.134). This was the largest reduction among **all 90** ways to choose one head in block 1 and two in block 2. Full-grid MSE rose from 0.01650 to 0.03931 (**2.38×**, fourth-largest increase); electron-density MSE rose 2.08×. All eight runs worsened. These heads carry other information too: electron M1 accounted for most of the extra error. The intervention isolates a route, not a dedicated physical variable.

## 4 · Can we reuse the rule?

![Physical advection test and paired patch-alignment control](checks.png)

We tried a small forecast without the network: shift the current electron-density pattern periodically along y by the drift from the radial gradient of binormal-mean φ. Use either the current field or the eight measured lag coefficients. Score against actual **next-frame density fluctuations**, not network responses. Lower is better.

| Rule | Interior MSE | Outer MSE |
|---|---:|---:|
| Reverse the instantaneous drift | 0.071276 | 0.004648 |
| Persistence | 0.066716 | 0.003068 |
| Predict no fluctuations | 0.029060 | 0.005311 |
| Use network lag gains directly | 0.038591 | 0.002185 |
| Normalize those gains to sum to one | 0.024599 | 0.002043 |
| **Instantaneous E×B drift** | **0.024525** | **0.002016** |

These 3,582 origins exclude windows touching the discovery and check panels. Ordinary drift cut interior error **63.2%** versus persistence. Using the raw gains was **57.4% worse than ordinary drift**. Most of that gap comes from their sum of 0.695, which shrinks the displacement. Normalizing the two newest coefficients alone improved interior error by just 0.12% and worsened outer error by 0.37%. No consistent benefit from the inferred timing.

On the separate 32-window check, the full network reached **0.00357** interior fluctuation MSE versus **0.02249** for ordinary drift and **0.06049** for persistence. The lag coefficients describe the network's response near a real state. They are not a stand-alone velocity law.

## 5 · Local response or patch artifact?

- **Mostly local for this probe.** We applied opposite voltage changes on two neighboring radial shells. Only 0.04–0.15% of the squared electron-density fluctuation response appeared four or more cells (≥13.3 mm in x) from both shells, across four placements. The share on the two shells themselves fell from 92% to 54% when moving from cells 6–7 to 7–8, across a patch boundary. These are sensitivities at +2 µs, not a transport length.
- **The patch origin changes the answer.** Translate all inputs along periodic y, forecast, undo the translation. A one-cell shift changes the interior electron-density forecast by 31.8% of its fluctuation RMS. A two-cell shift preserves patch pairing: 1.5%. Geometry is constant along y.
- **Practical consequence.** On 256 further windows, averaging the original and one-cell-shifted forecasts lowered full-grid MSE **6.18%** (0.018699 → 0.017544), on 8/8 runs and all nine fields in aggregate. The two-cell control improved 0.01%. This costs two forwards and reduces electron M1 fluctuation RMS from 86.5% to 85.5% of truth. No claim about rollouts.

**Next test:** freeze the signed response and patch-shift checks, repeat on independent seeds, another architecture and unseen geometries. A true nonlocal transport claim needs [E9](../../PROTOCOL.md#e9--how-local-is-transport) signed flux targets and [E11](../../PROTOCOL.md#e11--try-to-break-the-rule) matched solver restarts. This pilot does not test heat-flux cancellation, infer a closure or establish a causal plasma mechanism.

Working research notes. Data: [Hoffmann et al.](https://doi.org/10.1088/1741-4326/ae4eff), [TCV scan](https://doi.org/10.5281/zenodo.20146930). Scientific, non-commercial use. Publication or presentation requires coordination and approved co-authorship with Antoine C.D. Hoffmann; approval outstanding.
