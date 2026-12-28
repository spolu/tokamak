# What we mean by a moving-wave representation of turbulence

**A density peak moving through the plasma can look like an arrow turning inside the network.** We found a pair of learned coordinates that behaves this way in one temporal attention head of [FAFT XL C8](README.md). The network uses the rotation to predict density. This note explains the evidence and the larger hypothesis it suggests.

## How a translation becomes a rotation

Imagine watching a peak pass a fixed point along the binormal direction y, across the magnetic field but along the magnetic surface.

```text
time       density along y →
 0 µs      ▁▂▄▆█▆▄▂▁▁▁▁▁▂▄▆█▆▄▂▁▁▁▁
 2 µs      ▁▁▁▂▄▆█▆▄▂▁▁▁▁▁▂▄▆█▆▄▂▁▁
 4 µs      ▁▁▁▁▁▂▄▆█▆▄▂▁▁▁▁▁▂▄▆█▆▄▂
```

This is an illustration, not simulation data. At one point, a density measurement alone cannot tell whether the peak is approaching or receding. The same value occurs on both sides. A second signal shifted by a quarter wavelength resolves that ambiguity for a sinusoid.

Take one traveling fluctuation with amplitude A, wavenumber k and frequency ω. Represent it by two numbers:

$$z_1=A\cos(ky-\omega t),\qquad z_2=A\sin(ky-\omega t).$$

Picture an arrow from the origin to $(z_1,z_2)$. Its length gives the amplitude and its angle gives the phase, i.e. where the observation falls in the wave's cycle. Writing $Z=z_1+i z_2=Ae^{i\theta}$ bundles both numbers into one complex number. For a rigid wave traveling at $v=\omega/k$,

$$\boxed{Z(y,t+\Delta t)=Z(y,t)\,e^{-ikv\Delta t}}.$$

A crest advancing one quarter wavelength turns the arrow by a quarter turn at a fixed point. On a ring with twelve patch locations, a mode with three cycles has a four-patch wavelength. Move that pattern forward by one patch and its phase at the original location changes by −90°. The sign depends on the coordinate convention.

This is why the representation is useful. A predictor can separate **where a pattern moves** from **how much stronger or weaker it becomes**. Neither motion of a density peak nor rotation of the arrow means individual particles follow that path. Several waves can overlap, change shape or interfere; the phase of a mixture need not give the speed of any one component.

## What we found inside FAFT

The model sees eight frames of electron and ion moments plus electric potential. It predicts the next frame, 2 µs later. We studied its frozen weights, not a network trained to output wave frequencies.

1. **Memory.** [Block 2, head 11](heads/README.md) was especially important for density. Replacing its eight-way attention with a learned blend of only its two newest values preserved **99.58% of that head's effect** on the next nine-field forecast. [The substitution](stencil/README.md) still uses upstream representations that have already seen older frames. It does not show that two raw frames suffice.
2. **Two coordinates.** At each patch this head emits 32 values. We measured them in coordinates that preserve their contribution after the output projection. Two pilot-derived principal directions account for **74.6%** of fluctuation power. A **separate** two-direction basis accounts for **79.8%** of adjacent-change power. We used the first, fluctuation basis for the rotation test. Neither percentage measures the fraction of all network information. [Value analysis](values/README.md)
3. **A quarter cycle apart.** Across five spatial Fourier modes, the two fluctuation coordinates show nearly the phase relation of cosine and sine. This is called a quadrature pair. It resembles an analytic signal, but the measured coherence is not one and the coordinates have no assigned physical units.

| Cycles around the simulated sector | Relative phase | Coherence |
|---:|---:|---:|
| 1 | 89.5° | 0.817 |
| 2 | 93.2° | 0.914 |
| 3 | 89.8° | 0.926 |
| 4 | 88.1° | 0.868 |
| 5 | 86.5° | 0.621 |

Spatial quadrature by itself does **not** show that anything is moving. A standing pattern can have the same relation. We therefore measured change over time and intervened inside the head.

## Does the rotation matter?

Keeping the original attention weights, means and other features, we changed just the preceding token’s pair as seen by the latest query. The [phase experiment](phase/README.md) scored the resulting density prediction against Gkeyll.

| Intervention | Median increase in next-frame electron density MSE |
|---|---:|
| Remove the amplitude change | 3.0% |
| Remove the phase rotation | **28.7%** |
| Remove both | 29.7% |

Under a symmetric decomposition, rotation accounts for 94.6% of the attention-weighted squared difference of this lag-one pair. This is evidence that **the network uses rotation**. It is not a measurement of how much plasma energy is in waves.

![Phase predictions and intervention results](phase/phase.png)

## From a learned rotation to a physical prediction

We asked what velocity would move the learned pattern to its next position. A useful approximation combines mean electric drift E with the signed electron pressure-gradient drift Sₑ:

$$v_{\rm phase}^y\approx E+\alpha S_e.$$

Eight training pilots gave α=0.4983 in an electron-only fit. Replacing the pair's measured rotation with the [rounded half-electron rule](diamagnetic/README.md) recovered **81.2% of the lost effect on the density forecast** relative to removing the rotation. Density MSE was still 5.87% higher than with intact FAFT. Faithfulness to the network and error against Gkeyll answer different questions.

We then removed FAFT from the test. On [212 other Gkeyll simulations](replication/README.md), adding half the electron drift improved whole-grid density phase prediction over measured E alone in 212/212. But:

- The advantage comes mostly from closed surfaces. On open lines α=½ helped only 53/212 times; 0.2 led the descriptive sweep.
- A fixed spatial correction was competitive. [At fixed locations](identification/README.md), pressure changes still helped, but the signed ion proxy often predicted changes better than the electron proxy.
- [Simple drift-wave theory](theory/README.md) did not derive a universal ½. [Changing the parallel connection](boundary/README.md) weakened the rule substantially, particularly at mode 5.

Thus the pair is not an identified plasma eigenmode. The architecture already uses Fourier mixing, and even raw density follows some of the same motion. What is distinctive is the combination of a compact learned pair, a measurable effect on forecasting and a physical prediction that can be challenged in the solver.

## Hypothesis: a reduced equation for the learned dynamics

Suppose we can describe a set of learned spatial modes by complex amplitudes $Z_k(x,z,t)$, with radius x and position z along the magnetic field. A candidate **equation pattern**, not an extracted law, is

$$\boxed{\frac{\partial Z_k}{\partial t} = \underbrace{-i\omega_k Z_k}_{\text{propagation}} + \underbrace{\gamma_k Z_k}_{\text{growth or damping}} + \underbrace{\mathcal N_k(Z)}_{\text{nonlinear interactions}}.}$$

- **Propagation:** a real $\omega_k$ turns the arrow. A first approximation is $\omega_k\approx k_y(E+\alpha_k S_e)$, where $k_y=2\pi k/L_y$ if k counts sector cycles. The coefficient might depend on radius, geometry, mode and plasma state.
- **Growth or damping:** a real $\gamma_k$ changes its length. With constant coefficients and no coupling, one step multiplies $Z_k$ by $\exp[(\gamma_k-i\omega_k)\Delta t]$.
- **Interactions:** $\mathcal N_k$ can change both length and phase by coupling modes. Parallel dynamics, radial transport, forcing or unresolved memory may require additional terms.

Only the propagation part has a tested approximation. A measured phase change is not automatically a linear frequency, nor is an amplitude change automatically a growth rate. Without constraints on the interaction term, one can move contributions between terms and fit the same observations. To distinguish them we need interventions with predictions fixed in advance.

The [X1 experiment](x1/README.md) took this test into Gkeyll. We applied [opposite pressure-gradient changes](x0/README.md) to the same turbulent start. If the observational velocity rule also gave the immediate response, the two patterns should separate by predictable angles. After 2 µs the phases separated much less: predicting zero separation beat the corresponding pressure rule in all four pairs. The electron perturbations gave a small component in the predicted direction on both shapes. That distinction matters: a rule can predict how a wave moves in existing turbulence without predicting how fast its motion changes when we intervene.

The longer-term question is whether a small state of amplitudes, phases and background profiles can evolve without repeated observations and predict transport as geometry changes. That would be a step toward closure. The current head analysis does not yet demonstrate it.
