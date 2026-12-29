# Equations, scope and reproduction

## Which reduction?

* [Scott, GEM](https://arxiv.org/abs/physics/0501124) evolves six moments
  per species including two heat flows and treats energy consistency.
  [Jorge, Ricci & Loureiro](https://arxiv.org/abs/1709.01411) derive a
  drift-kinetic hierarchy and its collisional limit for the SOL. Neither
  says four moments per species close this particular device.
* [Hunana et al., Eqs. 572, 585](https://arxiv.org/abs/1901.09360) give
  distinct parallel and perpendicular energy-flow closures along a field
  line. [Zhu et al., §4](https://arxiv.org/abs/2102.04976) bridge local and
  nonlocal limits in BOUT++. We test the gradient and quadrature directions,
  not either code's full model.
* [Frei et al.](https://arxiv.org/abs/2411.09232) retain velocity space in
  a spectral basis. Their [TCV-X21 comparison](https://arxiv.org/abs/2505.04832)
  motivates pressure anisotropy. A (4,2) spectral calculation is **not**
  four fields per species. Magnetic heat drift involves higher moments;
  their spectral discussion identifies at least (5,3) to include the
  relevant kinetic terms. See also their Eqs. 35–37 for the drift ordering.
* [Shukla et al.](https://arxiv.org/abs/2504.09002) show why matching the
  collision operator matters even for fluid-vs-Gkeyll SOL comparisons.
  [Mencke et al.](https://arxiv.org/abs/2608.12205) treat gyromoment sheath
  boundaries in a linear device. That is not a turnkey tokamak sheath model.

Our target is the [Hoffmann et al.](https://arxiv.org/abs/2605.01117)
long-wavelength electrostatic TCV scan. Its instantaneous state has eight
native gyrocentre moments and potential, not nine independently evolving
variables. The field solve uses reference polarization density. The deck
also uses a Dougherty collision model, adaptive sources, absorbing radial
boundaries, conducting sheaths and a shifted closed-line connection.
**We evaluate two equations per species**, not an implementation of any
of the full systems above. All state values are observed at the origin.

## Balance

Use SI, magnetic field magnitude B, unit vector b, Jacobian J, species mass
m, charge sign s, positive elementary charge e. Weight the kinetic equation
by 1 and by magnetic moment divided by e, respectively. Take B*∥ ≈ B in
the drift denominator, as in the spectral comparison. Omitting collision,
source and unresolved terms, the resolved contribution to ∂ₜf is

$$
\mathcal L(f)=-\nabla\cdot\left[f\mathbf v_E+\mathbf b F+
 s\left(\frac{K}{B}\nabla\times\mathbf b+
 \frac{G}{B^2}\mathbf b\times\nabla B\right)\right],\qquad
\mathbf v_E=\frac{\mathbf b\times\nabla\phi}{B}.
$$

Use the raw parallel second moment $P=m M_{2\parallel}/e$ **including flow**,
and $U=m M_{2\perp}/(2e)$. Write N, V and T for the instantaneous binormal
mean density, mean M1 divided by N, and mean U divided by N. Put
$\theta=(U-Tn)/N$. Linearize products and ratios about this ring, not an
individual low-density cell. A bi-Maxwellian fourth-moment approximation
gives the following table:

| Weight | f | F | K | G |
|---|---|---|---|---|
| 1 | n | M1 | P | U |
| μ/e | U/B | (T M1 + V N θ)/B | (T P + mean(P) θ)/B | 2 T (U + N θ)/B |

For the magnetic-moment equation, the actual parallel flux is
$m M_{3\perp}/(2eB)$. Both native kernels use two perpendicular velocity
degrees of freedom ([kernel](https://github.com/gkeyllorg/gkeyll/blob/6362e2a19fa52eb7fc095023a14a2939504ecacc/gyrokinetic/ker/gyrokinetic_mom/gyrokinetic_mom_3x2v_ser_p1.c#L77-L129)). Restore the export's 10³⁰ factor first. The `heat` target
is the measured flux minus the approximation, multiplied by B and stripped
of its binormal mean. It includes errors in linearization and in using cell
means. It is not the radial covariance in the shaping problem.

The D, H, J columns for this target are $-Nc\nabla_\parallel\theta$,
$Nc\mathcal H\theta$, $T(M_{1s}-M_{1,other})$, respectively, with
$c=\sqrt{2(100\,\mathrm{eV})/(\pi m)}$ in m/s. D's coefficient has units of
length. H uses −i sign(k) in field-line angle, **not** physical arc length;
untwist binormal mode j by 1.5 j q turns on closed lines using the
[deck convention](../sep/TRACE.md). Open ends use an even extension, not a
kinetic boundary condition. No fluctuating magnetic field. For the equation
regressions add the streaming divergence of these candidates divided by B.
The true M3 term replaces the linearized flux for `measured`; `oracle` fits
a separate coefficient on the missing part. No M3 in the primary models.

The [implementation](../../../e1/gyrofluid/balance.py) expands the divergence
by the product rule using covariant bᵢ, bᶻ=1/b_z and the actual metric
Jacobian. This is not a reconstruction of DG interface fluxes. x and z
centered differences, periodic y. Score x=2…11 and 12…33, all y, z=2…13;
outer cells supply stencil values. No outcome-dependent mask. Profiles
use interior J-weighted sums normalized separately at each x. `thermal`
subtracts T/B times the density increment from the magnetic-moment increment
and every predictor, using T at the forecast origin. It is not a temperature
ratio. Two-sided `center` is a balance diagnostic only.

## From a rate to a step

Let Aₜ translate a scalar by Δt times the binormal mean E×B y-speed at
each (x,z) via trigonometric interpolation, with real Nyquist projection.
Use Δt=2 µs and the actual consecutive native frames. Define

$$
R_t=\Delta t(\mathcal L(f_t)+\overline{v_E^y}_t\partial_y f_t),\qquad
L_t=f_t-A_{t-1}f_{t-1}.
$$

The [three-term prediction](../../../e1/gyrofluid/experiment.py) is

$$
\widehat f_{t+1}=A_t(f_t+a R_t+b L_t+c A_{t-1}R_{t-1}).
$$

For each design [fit](../../../e1/gyrofluid/scores.py) the same coefficients
across runs, minimizing mean per-run SSE divided by each run's no-change SSE.
Fit each species, field, region, projection and order independently on the
eight pilots only. Both binormal subtraction and the profile average are
linear projections applied to the increment and all columns. The shifted
control is identical to aligned history on profiles by construction. The
rounded rule is shared by all fields. A coefficient can absorb truncation,
subgrid physics, sources, collisions and temporal aliasing: it is **not** a
transport coefficient.

Use 98 consecutive overlapping (past, present, next) triples per run; no
target-time rotation, centering baseline or fitting on validation. Reuse
[Deep XL](https://github.com/spolu/tokamak/tree/deep-xl-2712/results/E5/deep-xl)
terminal MSE warm predictions after the genuine eight-frame start. No new
training or inference. [Data checks](../../../e1/gyrofluid/inputs.py) pin
E0 receipts, rosters, geometry, clocks, training transforms, actual terminal
checkpoint and rollout bodies. See the [transfer note](TRANSFER.md) on two
unsupported outer corners.

From the repository root with the E1 locked environment, set PRIVATE to
the approved local cache and OUT to an empty private output directory:

```sh
export PYTHONPATH="$PWD/e1:$PWD"
python -m gyrofluid.experiment "$PRIVATE" "$OUT/gram" pilot
python -m gyrofluid.experiment "$PRIVATE" "$OUT/gram" validation
python -m gyrofluid.scores "$OUT/gram" "$OUT/results"
python -m pytest -q e1/tests/test_gyrofluid.py
```
