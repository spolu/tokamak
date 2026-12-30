# E10 · 16 µs kinetic comparison: implementation and decision rules

**Preflight only.** The two GPU libraries were cross-compiled on CPU from
Gkeyll `75c25360e3de`. The two host libraries differ but their embedded
SM90 device-code sections are byte identical. Both passed link checks
with CUDA 12.8 and cuDSS. This is not a GPU execution or memory test.
The [first-step experiment](FIRST.md) used the CPU build.

## Eight cold starts

Keep the [original plan](KINETIC-PLAN.md): two training shapes, four
interventions each, one distinct H100 per run. Require eight free
devices, verify executable and library hashes, resolve the dynamic
dependencies of both variants, then check the process-to-device
assignment on the worker. Use bounded runtime, independent shutdown,
exclusive output names and private off-host verification. No restarts
or replacement of failed cases. No sealed state or future field as input.

| Arm | Geometry at y ends | Inner potential | y cells |
|---|---|---|---:|
| base | original | grounded | 24 |
| seam | centred | grounded | 24 |
| wall | original | zero normal derivative | 24 |
| y48 | original | grounded | 48 |

The two shapes are 00194 (NT) and 00222 (PT). Both use the deck's
1 MW target per species. Only the seam arm changes the linked library.
The other changes use the same instrumented executable and stock library.
Build `a34ac6a`; [binary pins and clock](../../../../e1/gyrofluid/kinetic/panel.py),
[execution](../../../../e1/gyrofluid/kinetic/execute.py),
[verification](../../../../e1/gyrofluid/kinetic/readout.py),
[scoring](../../../../e1/gyrofluid/kinetic/spectrum.py).

## Readout

Keep all nine diagnostics, all eight coefficients per cell. Observe
frame zero, steps 1, 10, 50 and 100, then frames 1–8. Check the actual
accepted time of each step, the native trigger, all diagnostic headers,
hashes and the nine initial-field discrepancies. At 48 cells compare
initial y means to the reference. Never force a step to end at an output.
Compute the nonzero y spectrum on the cell means using equal cell weights,
one-sided power, Nyquist counted once. Retain the full spectrum, seam
pair and inner pair shares, RMS in the domain and inner strip, and
first observations strictly above 10⁻⁴ and 10⁻² of reference density.
Native-frame crossings are primary. Separately report crossings including
the early probes. A missing crossing by 16 µs is not evidence of stability.

**The two base runs must both reproduce the archived onset.** Test the
first regular frame with domain electron RMS above 10⁻⁴, requiring
>50% of power in x=0,1 and peak k=11 (NT) or 7 (PT). Do not look ahead for
a better frame. If either fails, no interpretation of the controls as
causes of the archived onset. On complete refined runs classify the peak
as fixed k, doubled k or other. A partial or failed run never qualifies,
even with a full final packet. Crossing the same threshold is not
evidence of the same growth mechanism.

## Check the initial spectral bias separately

The first-step density is close to a dipole at the periodic seam.
A dipole does **not** excite all sampled modes equally. For a ring
with +d in the last bin and −d in the first, the expected fraction
of its variance in mode k is

$$p_k = \frac{2m_k}{N_y} \sin^2(\pi k/N_y),\qquad
m_k = 2\ \text{except at Nyquist, where}\ m_k=1.$$

At 24 cells this puts the largest one-sided share at k=11 even
without any physical mode preference. Compare that fixed prediction
with the actual single-rank CPU first step in each species and shape,
and separately with the previously inspected archive at its first
10⁻⁴ electron-density crossing. Report both k=7 and 11. Do not divide
the two simulations to infer a temporal growth rate. This exploratory
contrast follows the observed dipole; it is not an independent test.

Reference: [Hoffmann et al.](https://doi.org/10.1088/1741-4326/ae4eff)
· [dataset](https://doi.org/10.5281/zenodo.20146930).
