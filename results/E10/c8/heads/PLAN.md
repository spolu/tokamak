# E10 · Which temporal heads carry information missing from one snapshot?

**Frozen C8 follow-up · 27 December 2026.** The [block experiment](../README.md) identified blocks 2 and 3. Inspect all 17 temporal heads in each, one-based. Use the same [verified endpoint](../PLAN.md), scales, evaluation precision and geometry split. No FAFT optimization, new simulation, cloud job or test access. Use only authenticated local exports. This is exploratory: the block choice and validation set are not blind.

## 1. Which heads matter?

At the last query of a head record its 32-dimensional history contribution, **D = attention output − latest value**, before output projection. It is the quantity removed by replacing this query’s weighted sum with its latest value. Earlier layers can already have mixed information into that value. Check D against explicit rotary attention. Report lag weights descriptively, not as evidence of causal use.

Individually remove each D, keeping the other heads and earlier queries intact. Compare next-frame standardized MSE in each of the nine fields and jointly, over all 16 validation simulations. Use origins 49, 99 and 149 in the last 200 real frames, as in the block study. Check the intact warm forecast and whole-block controls. Pool errors before ratios within each simulation. Compare the strongest single edits with removing an entire block; interactions need not add.

## 2. What can we reconstruct?

Use the eight original training pilots for all auxiliary linear fits. Only four validation simulations have locally cached, full, checksum-verifiable third-moment labels: both triangularity signs at both validation geometries, **1 MW only**. Never substitute another model’s prediction for a kinetic label. Use 19 disjoint history–target segments per simulation, last observations 9, 19, …, 189 in the final 200 frames. The origins used for the head edits are included. Keep all grid cells. No observation later than the origin in features.

Predict all eight cells of each patch from a common linear readout. Remove the binormal mean at each patch offset, radius, parallel location and time (12 patches around the periodic direction) from features and labels. This probes fluctuations, not static profiles. Use uncentered second moments of these contrasts, unit RMS per predictor on fitting runs, and ridge penalty 0.01 on coefficients with mean squared error. Keep parameters and rankings pilot-only. Score pooled spatial/temporal error per run, then report medians, ranges and run counts. Patches are not independent simulations.

- **Primary labels:** present, unobserved, flow-subtracted third moments, for both species, parallel and perpendicular. A support check found nonpositive densities, so use the division-free polynomials `n² M3par − 3 n M1 M2par + 2 M1³` and `n² M3perp − n M1 M2perp`. These equal `n²` times central moments for positive density. They weight dense regions strongly; they are not radial fluxes or a pointwise heat diagnostic in invalid cells. Use SI-consistent factors. Also score the four raw M3s.
- **Visible controls:** changes in all nine observed fields over the last 2 and 8 µs, and over the *next* 2 µs (label only). Ask if the heads primarily encode motion already apparent in the inputs.
- **Baselines:** latest patch X including known local flow products, X plus seven earlier patches H, X plus all 34 head values computed with the latest frame alone S (nonlinear, spatial, no history), and the combined H+S. Compare each to adding all 34 D vectors. Compare to misaligned D from halfway around the binormal domain. Report individual head gains over X. Raw histories are local, not the complete FAFT input. Gains over a linear decoder need not imply new information.

## 3. Does the decoded direction affect forecasting?

Choose one head and one of the four primary labels **without validation scores**, maximizing median fractional error reduction from X to X+D across eight held-out pilot runs, leaving out both signs at one power per fold. Break ties in block, head, label order. Even if all scores disappoint, report the best and the complete screen. Refit on all pilots. No further selection on validation.

For this head subtract the part of D linearly predicted by X. In the 32-dimensional coordinates of its projected contribution to the residual stream, remove the component of the remaining signal along the fitted label readout subspace (up to eight dimensions). Compare to eight fixed random rotations of the removed signal in the orthogonal complement within the same head, matching the size of the residual-stream edit at every patch. Use the usual three histories and all 16 validation runs. Verify how much label skill is actually lost on the four labeled simulations. Compare forecast MSE with intact and rotated edits, including the corresponding second-moment channel. A harmful edit could also disrupt other information in the same directions; neither decodability nor interventions on the network establish a physical kinetic closure.

[Parent study](../README.md) · [Native M3 channels](../../../E4/README.md) · [Solver moment kernels](https://github.com/ammarhakim/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/gyrokinetic/ker/gyrokinetic_mom/gyrokinetic_mom_3x2v_ser_p1.c#L99-L129)
