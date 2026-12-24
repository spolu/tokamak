# E5 · Physical quality during training

**Evaluation plan.** Use 40 saved checkpoints each from the original XL 400k and the two completed E5 1.6M fits. No training, checkpoint selection or test data. Reuse the three measured endpoints. For each of the 117 intermediate states, run the same 16 validation simulations twice in FP32, with TF32 off, one trajectory at a time per GPU.

- **Warm:** four native frames before the last 100 targets, then no observations. Measure radial turbulent particle flux error, fluctuation power, grid pass count and the continuous validity score below.
- **Cold:** the standardized initial frame and three null slots, then uninterrupted prediction to archive end. Measure final-window radial flux error and the number of cases reaching half the Gkeyll separatrix turbulent flux. The original 400k cold control also uses null slots, as in E4b.
- **Support:** matched final 200 µs. Archive each scored window and its clock privately. A numerical stop is a failed case, never a successful shortened window. Leave incomplete panel statistics undefined and report coverage. Never fill gaps from prediction MSE or neighboring steps.

## Whole-state physical correction MSE

For each predicted cell, compute the smallest squared change in the nine native fields needed to reach the **closed** set of admissible moments. Use common train32 field standard deviations as units. For each species require nonnegative density, nonnegative second moments, and $M_0 M_{2\\parallel} \\ge M_1^2$. Potential is unrestricted. The two species project independently; the parallel moment triplet must be corrected jointly. This is a diagnostic only: predictions feed back unchanged.

$$
L_{\\mathrm{phys}}=\\operatorname{mean}_{\\mathrm{run},t,x,y,z}
\\left[\\min_{v\\in\\mathcal C}\\frac{1}{9}\\sum_j\\left(\\frac{u_j-v_j}{\\sigma_{j,32}}\\right)^2\\right].
$$

Lower is better. Every cell contributes, including zero penalty for admissible cells. A violation twice as far outside the physical set costs four times as much. The metric does not divide by density and does not compare the prediction to future truth. A zero-temperature boundary has zero distance to the closed set but still fails the original strict positivity test. Keep that frequency-based test alongside the continuous curve. Neither metric certifies kinetic realizability, conservation or forecasting skill.

Radial error is the per-run sum of absolute differences divided by the sum of absolute Gkeyll values over all 34 interior radial cells, then the median over 16 cases. Power uses seven quantities at three sites, each with a panel median absolute log power ratio against a training-only P90 tolerance. Keep historical thresholds identifiable across campaigns. The half-flux count describes transport, not physical admissibility.

[Evaluation code](../../../e1/grid_path.py) · [Endpoint physics](../physics/README.md) · [Training and validation](../progress.md)
