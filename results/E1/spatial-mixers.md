# What would the spherical Fourier operator look like on a tokamak?

**Design comparison, not a benchmark.** Only Axial-T has trained in this comparison. The [E2 protocol](../../PROTOCOL.md#e2--fourier-vs-attention) includes FNO-T, optional AFNO-T and [FAFT — Field-Aligned Fourier Transformer](../E2d/FAFT.md). FAFT is the hybrid below, not the metric eigenbasis alternative.

## What changes between models?

Each E1 frame is nine fields on **36 × 24 × 16** cells. The encoder makes **18 × 12 × 8** patches with 192 channels. Keep the patch encoder, static inputs, causal temporal attention, feed-forward layers, residuals, latest-frame decoder and standardized loss fixed. Only compare the spatial mixing step inside each of six blocks. In particular, do not Fourier-transform time.

| Spatial mixer | How information moves | What the geometry implies |
|---|---|---|
| [Axial-T](../../e1/forecast/model.py) | Content-dependent attention along x, y and z in sequence. A block can connect any two patches through intermediate patches. | Geometry features and positions inform the learned weights. Neither periodicity nor the field-line connection is enforced. |
| [FNO-T](https://arxiv.org/abs/2010.08895) | Transform, apply a different learned linear channel map to each retained wavevector, transform back. Physical-space nonlinearities couple modes between layers. | Efficient global filters. A plain 3D FFT imposes circular convolution along **all three** axes. Padding can soften wraparound but cannot implement a radius-dependent parallel connection. |
| [AFNO-T](https://arxiv.org/abs/2111.13587) | Apply a shared nonlinear network to each frequency, in channel groups. Many frequencies can share few weights. | Can retain many more modes. Sharing across modes does not fix a wrong boundary. Generic real/imaginary nonlinearities need not preserve translation phase. |
| [SFNO](https://arxiv.org/abs/2306.03838) | Replace the flat spatial FFT on a sphere with spherical harmonics. In the rotationally equivariant scalar convolution, the map depends on degree ℓ and is shared across orders m. | The important idea is matching the transform and symmetries to the domain. A toroidal surface has no spherical poles and does not have the sphere's rotation group. |

**Budget.** The current model has 3,618,696 trainable parameters. Spatial Q/K/V/output projections share weights across three axes within a block, but execute three times. One head uses 1,728 × (18 + 12 + 8) = **65,664** spatial attention scores per frame per block versus 2,985,984 for full attention. This is not a GPU timing comparison.

| Per-block spatial weights, excluding biases and normalization | Real scalars |
|---|---:|
| Axial-T: four shared 192 × 192 matrices | 147,456 |
| E2b FNO-T: 192 ↔ 32 plus 64 independent complex 32 × 32 maps | 143,360 |
| E2c AFNO-T: four complex 48 → 192 → 48 networks | 147,456 |
| E2d [FAFT](../E2d/FAFT.md) | 147,456 |

Counts assume independent complex matrices as indicated, two real scalars per complex weight. Different reality constraints or real-valued AFNO implementations change the count. The small patch grid makes FFT overhead, bandwidth and projection cost important; asymptotic complexity alone cannot rank throughput.

## What symmetry do we actually have?

![A periodic sector and the field-aligned coordinate on a shaped magnetic surface](toroidal-domain.png)

- **y, binormal:** a periodic interval corresponding to 120° toroidally at fixed x,z. At native resolution there are 24 cells; after patching only 12 tokens. An FFT over those 12 tokens has seven nonredundant bins for real latent channels. A sector harmonic k corresponds to a full-torus toroidal mode of magnitude 3|k|, up to orientation. The patch spectrum is not the native diagnostic spectrum.
- **x, radial:** a bounded 12 cm interval. Do not identify the inner edge with the outer wall. The interface between the confined edge and scrape-off layer (SOL) lies after 12 native radial cells, exactly six patches. Allow radial communication across this interface.
- **z, parallel:** the 16 cells span one poloidal turn along the field. Inside the last closed surface, a field line comes back at a shifted y. The shift varies with x. Outside it, field lines terminate at the limiter, with sheath physics, not periodic continuation.

Fast motion along the field is not motion across the periodic y interval. Following an ideal field line at fixed x,y changes z **and** toroidal angle. At the last closed surface, the safety factor is 2.6. One poloidal turn advances 936° toroidally, or 96° modulo 120°, equivalently −24°. The smaller displacement has magnitude **4.8 native y cells**, not an integer. A simple array roll cannot represent it exactly. The sign of the y shift depends on the coordinate convention.

The periodic approximation assumes the sector is wide enough for the turbulence of interest ([Hoffmann et al., Appendix A](https://arxiv.org/abs/2605.01117)). It forbids toroidal modes 1 and 2, among others. To check for finite-sector bias, compare transport, fluctuation spectra and correlations at fixed spatial resolution against a wider or full-torus simulation. Replicating the same training data three times cannot test that assumption.

## Two ways to translate SFNO's idea

**1. Practical: use a Fourier transform only where translation is a symmetry.** Transform y. On closed surfaces, suppose the solver's identification is written as

$$f(x,y,z+2\pi)=f(x,y+\Delta(x),z).$$

With the convention $f=\sum_k \hat f_k e^{i k_y y}$, $k_y=2\pi k/L_y$, the shift is a phase:

$$\hat f_k(x,z+2\pi)=e^{i k_y\Delta(x)}\hat f_k(x,z).$$

Across the seam, apply that phase or its inverse to neighboring planes before mixing. Alternatively remove the phase ramp $e^{i k_y\Delta(x)(z+\pi)/(2\pi)}$ by division, Fourier-transform the periodic remainder in z, then restore the ramp. Do not do either on open field lines. For an even real grid, specify how to handle the Nyquist component of fractional shifts; a naive complex phase on that singleton does not give a real shift. Check against the [deck's shift convention](https://github.com/gkeyllorg/gkyl-paper-inp/blob/bcb47342f9c05f0fdf09491f557de6f181ff9c73/2026_PRL_tcv_miller_scan/tcv_miller_scan_input.c#L1055-L1150). Exact seam treatment requires the native radial positions and subpatch information; one shift per radial patch is an approximation.

[**FAFT**](../E2d/FAFT.md) uses this parameter-matched hybrid:

| Operation | Spatial weights |
|---|---:|
| Project 192 → 96 and back | 36,864 |
| FFT in y, three groups of 32 channels, per-bin maps, inverse FFT | 36,864 |
| Independent x and z attention at width 96, four projections each | 73,728 |

The spectral count is three groups × 32² × (two real bins + five complex bins). Keep all seven bins. Use non-wrapping radial attention. Give parallel attention shifted neighbor planes at closed ends only; distinguish SOL ends explicitly. This keeps the original parameter budget but changes width and sharing. Isolate the effect of geometry by comparing against the **same hybrid without the shift**. The unchanged absolute y embeddings and stride-two patches prevent a claim of exact native one-cell shift equivariance. Test equivariance separately with y embeddings removed and a shift-compatible encoder.

**2. Closer mathematical analogue: metric-aware harmonics.** On an ideal flat torus the analogue of spherical harmonics is the double Fourier basis $e^{i(m\theta+n\phi)}$. On a shaped Miller surface those are still coordinates, but they do not diagonalize its physical Laplacian. Axisymmetry preserves Fourier modes in toroidal angle φ, not translation in poloidal angle θ. A geometry-adapted basis can retain $e^{in\phi}$ and solve for the remaining mode shapes using the physical metric. One volume formulation is

$$-\frac{1}{J}\partial_i\!\left(J g^{ij}\partial_j u\right)=\lambda u,$$

with the domain's boundary conditions and a Jacobian-weighted inner product. An anisotropic variant can distinguish parallel and perpendicular derivatives using the field direction. On a single surface use its induced metric and area measure. The eigenfunctions are properties of a chosen spatial operator, **not** gyrokinetic eigenmodes. A small shared filter parameterized by eigenvalue and field direction avoids assigning unrelated weights to arbitrary mode indices across geometries. A single scalar Laplacian basis also cannot impose all species-dependent kinetic sheath conditions. Those need explicit modeling or conditioning.

**Recommendation:** retain Axial-T as the measured baseline. Test the prescribed FNO-T first. For the geometry-specific comparison, start with the hybrid, not a full eigenbasis. Examine errors on both sides of the separatrix, electron M1 fluctuation amplitude, spectra and signed fluxes in addition to aggregate MSE. Compare at matched targets and measured GPU time. A better architecture cannot restore modes absent from the source solver.
