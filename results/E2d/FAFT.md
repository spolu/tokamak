# FAFT · Field-Aligned Fourier Transformer

[Experiment E2d](../../PROTOCOL.md#e2--fourier-vs-attention) · [Geometry](../E1/training-data.md) · [Comparison with FNO, AFNO and SFNO](../E1/spatial-mixers.md)

**Default for future experiments: FAFT zero-shift** (`faft-zero`). It connects the two parallel endpoints on closed surfaces at the same binormal coordinate, Δ = 0. Open lines get no extra connection. Only the endpoint displacement is zero: the learned Fourier mixing along the periodic binormal direction remains active.

The original **FAFT** (`faft`) uses the analytical displacement below. Keep its historical results distinct. In the [200k comparison](../E2/README.md), applying that displacement reduced reset MSE by 0.12% but increased fourth-step MSE by 1.02%. The experiment did not establish a consistent benefit.

## One spatial block

Keep the [Axial-T](../../e1/forecast/model.py) input and output contract. Each frame has nine fields on 36 × 24 × 16 cells. The shared encoder maps 2 × 2 × 2 patches to an 18 × 12 × 8 grid of 192-channel tokens. Replace only the spatial mixer in each of the six blocks:

1. **Project** each token from 192 to 96 channels.
2. **Radial attention (x).** Attend across all 18 radial patches, including across the last closed flux surface. Do not wrap the inner edge onto the outer wall.
3. **Binormal Fourier mixing (y).** At each x,z, take a real FFT over the 12 binormal tokens. Keep all seven nonredundant bins. Split the 96 channels into three groups of 32. Apply a learned 32 × 32 matrix per bin and group, real at DC and Nyquist and complex elsewhere. Invert the transform back to 12 tokens.
4. **Field-aligned attention (z).** Attend along the eight parallel patches. On closed field lines, give each endpoint one extra key/value from the opposite end, shifted in y as defined below. On open lines, omit that connection. Use six heads of width 16 for each attention layer, with independent x and z projections.
5. **Project back** to 192 channels. Keep the causal temporal transformer, feed-forward layer, decoder, conditioning, training schedule and `moment9` loss unchanged. Do not transform time.

## Connecting the parallel ends

FAFT zero-shift uses the endpoint rule below with Δ fixed to zero, not the radius-dependent phase. Both models retain the same extra keys and values on closed lines.

![One periodic sector winding along the field](../E1/toroidal-domain.png)

The first six radial patches are inside the last closed flux surface; the other twelve are in the scrape-off layer (SOL). A full poloidal turn on a closed surface returns to a different binormal position. Define the signed displacement Δ(x) by

$$f(x,y,z+2\pi)=f(x,y+\Delta(x),z).$$

For a Fourier mode with binormal wavenumber $k_y=2\pi k/L_y$, shift the source plane by multiplying its coefficients by $e^{i k_y\Delta(x)}$. Use the opposite sign for the reverse crossing. At the real Nyquist bin use the cosine of the phase, the real trigonometric interpolant. This bin need not preserve amplitude under fractional shifts.

Compute the displacement at each radial patch center from the [Gkeyll field-line map](https://github.com/gkeyllorg/gkyl-paper-inp/blob/bcb47342f9c05f0fdf09491f557de6f181ff9c73/2026_PRL_tcv_miller_scan/tcv_miller_scan_input.c#L1055-L1150). In this threefold-periodic geometry, $\Delta/L_y=-3q(x)$ modulo one, for the convention above. At the last closed surface, $q=2.6$ gives a shift of 0.2 periods, or **2.4 binormal patches**. Rounding to an integer loses the alignment. One shift per patch approximates the variation across its two radial cells.

The SOL ends terminate at the limiter. No shifted or periodic neighbor is supplied there. This is an architectural distinction, not a kinetic sheath solver.

## Comparison and checks

| Spatial weights per block | Real scalars |
|---|---:|
| 192 → 96 → 192 projections | 36,864 |
| Independent radial and parallel attention: 2 × 4 × 96² | 73,728 |
| Binormal mixing: 3 × (2 real + 5 complex) × 32² | 36,864 |
| **Total, excluding biases and normalization** | **147,456** |

This matches Axial-T’s spatial matrix count, not necessarily its speed. Use the same histories, origins, seeds and evaluation windows for all models. Compare at matched parameters and equal GPU-hours.

- **Geometry control:** set Δ to zero on closed lines only, retaining the same extra keys, weight count and SOL handling. This isolates the shift from changes in width and weight sharing.
- **Before training:** check the shift sign against the field-line map, test fractional shifts on individual harmonics and verify no wraparound connection at either SOL end. The patch encoder and absolute position embeddings do not guarantee exact native-grid translation equivariance.
- **Evaluation:** use the protocol’s next-frame and free-rollout scorecards. Break out errors near the parallel ends and on each side of the separatrix. Compare electron M1 fluctuation amplitude, spectra and signed fluxes, not only mean squared error.
