# E10 · The field connection amplifies the wrong wave

[Plan](PLAN.md) · [Static checks](STATIC.md) · [Mechanism](MECHANISM.md) · [Audit](AUDIT.md) · [Reproduce](REPRODUCE.md)

**Changing only where the field solver samples the twist cut k4 amplitude
gain by a factor of 918 in negative triangularity (NT) and 102 in positive
triangularity (PT).** The plasma flux still used the original twist.
At the modes that peak in Gkeyll, the fluid response changed by just
−1.7% (k11 NT) and +6.1% (k7 PT). The result held at half the seed
amplitude and half the timestep, before any pressure correction.

This explains much of the [earlier fluid's k4 preference](../buffer/README.md).
It does **not** recover kinetic growth. At 4 µs both target waves still
have less amplitude than they started with. NT still favors k4 over k11.

![Gain versus time for k4 and the two kinetic-peak modes, with the original field and a shared radial-node shift](gain.png)

## What changed?

On closed magnetic field lines, the two ends of the parallel grid
represent connected plasma, not walls. The connection shifts the
binormal coordinate by an amount that varies with radius. After solving
for the electrostatic potential, the original code copies the upper
trace to the lower end with a different shift in each radial **cell**.
Adjacent cells can therefore assign two potentials to the **same node**.

In N, both cells use the shift at that shared node. No flux, closure,
source, pressure rule or open-line boundary changes. At 4 µs the original
radial jump in the signed k4 potential was **29.6% NT and 42.5% PT** of
the RMS free-end trace. With N both jumps fell below 4 × 10⁻¹⁵ V, at
roundoff. N also changes interpolation phase and smoothing; it is not
an experiment that removes only the jump.

On the **same archived states at 2 µs**, the difference between adjacent
traces contributed 95.45% NT and 96.39% PT of the signed electric-drift
term driving k4. The radial slope of that potential drives a binormal
number flux. Replacing the cell shift by the node shift turned the
instantaneous net k4 rate from +2.47 to −4.38/µs NT and +1.53 to −2.77/µs
PT. [Flux decomposition and independent check](MECHANISM.md). Those
rates hold the plasma fixed. The plot above instead follows the evolving
plasma from the start.

## The peak follows the copied potential

![Parallel and radial shares of k4 power at 4 µs, comparing the original, reversed and shared-node fields](location.png)

Reverse the **field overwrite** and keep the original plasma connection.
The largest parallel k4 share moves from z0 to z15 in both shapes, at
all three settings. The receiver has at least 3.15× the opposite end's
power in C and 5.10× in R. The radial peak also moves, from x3 to x1.
The reversed map creates a smaller wave than C, not a reflected copy.

| Field | NT: z0 / z15 | PT: z0 / z15 | Strongest z, NT / PT |
|---|---:|---:|---:|
| C · original | 48.3% / 15.3% | 42.5% / 13.3% | 0 / 0 |
| R · reverse | 13.0% / 66.5% | 13.0% / 69.4% | 15 / 15 |
| N · shared nodes | 3.0% / 2.8% | 2.4% / 2.2% | 12 / 10 |

Each entry is a fraction of that wave's own power. Primary setting.
[Switch tests](receiver.csv) · [Marginals](marginals.csv) · [Field jumps](seam.csv)

## Which changes are selective?

The [two training cases](PLAN.md) have κ = 1.7, δ = −0.6/+0.6 and
1 MW per species. A four-moment fluid evolves both species and computes
potential from charge at every stage. No neural or later kinetic inputs.
Seed one density cosine in both species, run both signs, then measure
the amplitude of the half-difference at the injected wavenumber. Divide
by its own measured initial amplitude. **All gains below are fluid gains.**
The targets are the modes of the earlier kinetic startup, not measured
kinetic gains on this interval.

| Connection | NT k4 | NT k11 | Ratio | PT k4 | PT k7 | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| C · original | 1,112.28 | 0.394 | 2,825 | 81.75 | 0.910 | 89.87 |
| N · shared nodes | 1.212 | 0.387 | 3.13 | 0.804 | 0.965 | **0.83** |
| O · free nonzonal ends | 1.064 | 0.396 | 2.69 | 0.762 | 1.153 | **0.66** |
| R · reverse field | 3.566 | 0.394 | 9.05 | 3.209 | 1.115 | 2.88 |
| Z · both straight | 3.930 | 0.945 | 4.16 | 1.322 | 1.192 | **1.11** |
| T · straight plasma only | unresolved | unresolved | — | stopped | stopped | — |
| F · straight field only | stopped | stopped | — | stopped | stopped | — |

Primary endpoint: 4.0022 µs NT, 4.0020 µs PT. Bold ratios meet the
prespecified test for loss of k4 preference (≤2) and retain at least
half the target gain at **every** setting. N also preserves the target's
spatial pattern relative to C: signed cosine +0.992 NT, +0.977 PT.
For k4 those cosines are +0.145 and −0.026. None measures agreement
with a future kinetic field.

**The plasma-only effect and the two-factor interaction remain unresolved.**
The mismatched connections T and F caused all 42 stops. Even the 14 NT
runs that finished with T failed to isolate the seeded waves. We can
attribute the C → N change to the field map with the original plasma
connection, not conclude that plasma transport is irrelevant.

[Responses](responses.csv) · [All contrasts](comparisons.csv) · [Raw ratios](ratios.csv) · [Target retention](specificity.csv) · [Timing](quarters.csv)

## Limits and next test

154/196 trajectories reached 4 µs. All 154 passed the full numerical
screen without pressure correction. All 24 archived control comparisons
passed. [Failure sites, balances and verification](AUDIT.md).

These are short responses to one spatial seed in two previously
inspected shapes. They do not establish a physical boundary condition,
an eigenmode, sustained turbulence, transport or speedup. The next
question is whether the shared-node field preserves the later measured
k11/k7 growth and phase while suppressing spontaneous k4. That requires
new trajectories; this panel stopped at frame 2.

Reference: Antoine C. D. Hoffmann and the Gkeyll team,
[dataset](https://doi.org/10.5281/zenodo.20146930) and
[paper](https://doi.org/10.1088/1741-4326/ae4eff).
