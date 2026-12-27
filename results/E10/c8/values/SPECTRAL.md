# E10-C8-V · Does looking along the binormal direction help?

**Exploratory follow-up after the primary and spatial results.** Two pilot directions retained 91.6% of the density correction on the spatial panel. Block 2’s binormal path had the largest signed contribution. The individual directions correlated with electric or density gradients, and band 3–6 had most history power. This suggests two related questions: are the two principal directions in quadrature, and can a simple circular filter on physical fields recover the values?

Keep the original pilot fits and PCA basis. Fit a separate linear, translation-equivariant map for each of the seven real-FFT bins of the 12-patch periodic y axis. Equivalently, each output is a sum of circular convolutions, independent of the radial and parallel patch coordinates. Compare:

- Common density alone, potential alone and the two together, each averaged over x and z in a patch, retaining the two within-patch y samples. The joint input has four real numbers per patch.
- The full nine-channel local patch (72 numbers), and the previous 28-field physical dictionary (224 numbers). Include a matched local mapping for each feature family.

Use the pilot-only RMS scaling and ridge penalty 0.01 of the [primary readouts](PLAN.md) in real-space coordinates, orthonormal transforms and no k = 0 contribution for binormal fluctuations. Keep the 152 pilot histories. Validate at 11, 61, 111 and 161 of each 200-frame tail. These are separate last observations but share some input frames with earlier studies. No new geometry groups or blind tests.

Report explained squared norm for all projected coordinates and the leading pair for both V fluctuations and adjacent changes. Use the change map to substitute the full attention-weighted history contribution, holding the rest of the model fixed. Compare forecast recovery with the unmodified model and error against Gkeyll. Measure complex coherence between PC1 and PC2 per bin across patches and histories in each run, including phase; a large imaginary component would support a shifted pair. Exclude the zero bin from the phase comparison, and do not infer wave propagation or a physical instability from a spatial phase. No further candidate search.
