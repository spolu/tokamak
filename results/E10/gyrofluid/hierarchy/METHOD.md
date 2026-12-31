# E10 hierarchy · spatial and velocity discretization

[Plan](PLAN.md) · [input screen](ADMISSION.md) · [work audit](WORK.md)
· [C++ model](../../../../e1/gyrofluid/ladder/system.hpp)
· [velocity basis](../../../../e1/gyrofluid/ladder/basis.hpp).

## State

Use the [four-moment coordinates, geometry and units](../autonomous/METHOD.md).
For species s, v = v∥/vₛ and w = μB/(mₛ vₛ²), with vₛ² = 100 eV/mₛ.
Write Rₚⱼ = ∫vᵖ wʲ f / n₀ using the physical gyrotropic measure, so R₀₀ = n.
Only the following 3D fields evolve, nested by **velocity degree** p + 2j:

| Up to degree | Per species | Added weights |
|---|---:|---|
| 2 | 4 | 1, v, v², w |
| 3 | 6 | v³, vw |
| 4 | 9 | v⁴, v²w, w² |
| 5 | 12 | v⁵, v³w, vw² |

Store H = R₂₀/2 + R₀₁ in place of R₂₀. Solve for φ from charge at every
stage; no velocity mesh. The native M2⊥ and M3⊥ each contain twice the
corresponding w moment. Remove that factor **after** restoring the 10³⁰
scale of the third-moment exports. Use genuine frame-zero fields or a
separate single measured initialization for each challenge. A worker sees
only those initial moments, geometry, duration and numerical options.
Never use a later frame as forcing or a temperature repair.

## From six to twelve

Let u, t, h be the normalized parallel flow, parallel thermal variance
and perpendicular temperature. Use monic Hermite polynomials centred at
u with variance t and monic Laguerre polynomials at scale h. Define
Zₐᵦ = ⟨Hₐ(v)Lᵦ(w)⟩ per particle. Z₀₀ = 1; degree one and two terms
vanish by definition. Evaluate the remaining averages by triangular
inversion. Set **only omitted polynomial averages** to zero and reconstruct

$$
R_{pj} = n \sum_{a\le p,b\le j}
{p\choose a}\, E_M[v^{p-a}] {j\choose b} \frac{j!}{b!}h^{j-b}Z_{ab},
$$

where M is the unit Gaussian with mean u and variance t. This gives
moments through degree D+2 for the flux of a retained degree D term.
At initialization degrees 4 and 5 are unobserved, so even the higher
orders start with those Z set to zero. This is a closure assumption,
not a measurement of the kinetic state. The [four-moment control](../autonomous/METHOD.md)
uses its original limited gradient heat approximation rather than zero
third moments; comparing four with six also changes that approximation.

## Spatial equations

Use [the same](../autonomous/METHOD.md) J-weighted electric drift A,
parallel coefficient D, curvature C, grad-B drift G and charge sign σ.
The flux for Rₚⱼ is

$$
F_{pj}= A R_{pj}+D R_{p+1,j}
+\sigma (C R_{p+2,j} + G R_{p,j+1}).
$$

For non-energy variables transport Rₚⱼ/Bʲ conservatively at the face,
using the arithmetic face B. This accounts for w varying with B. In
addition to transport, apply parallel acceleration to the raw moment:

$$
-p\left[
\sigma D\cdot\nabla\phi R_{p-1,j}
+C\cdot\nabla\phi R_{p,j}
+D\cdot\nabla\ln B R_{p-1,j+1}
+\sigma C\cdot\nabla\ln B R_{p,j+1}
\right].
$$

For p=0 the term vanishes. For H use F₂₀/2 + F₀₁ and the electric
work of the actual numerical particle flux. Retain the path model's
internal work split and record it; it does not change total energy.
[Correction to that split](WORK.md). Piecewise linear minmod in n,u,t,h
and Z, symmetric Rusanov flux with the **same penalty estimate** as four.
It is not a proven upper bound for the higher systems. SSPRK3. No claim
of hyperbolicity, spatial convergence or positivity preservation.

Use the same absorbing radial split, closed-line shift and open-line
barrier as four. Higher moments leaving through a sheath use truncated
local bi-Maxwellian integrals: include twice the sub-barrier reflected
contribution for odd parallel powers. Thus the sheath is not a kinetic
trace of the extra coefficients. Inject zero-flow Maxwellian moments at
the adaptive source temperatures. The input source temperature bounds
are not clamps on the simulated plasma.

Use the four-moment collision increments for the low variables. For
higher orders use an isotropic thermalizing velocity-space drift-diffusion
model. Write ν for summed rates, d = νu + (∂ₜR₁₀)coll/n and
b = νh + (∂ₜR₀₁)coll/(2n). The collision rate for Rₚⱼ is

$$
-(p+2j)\nu R_{pj}+p d R_{p-1,j}
+p(p-1)b R_{p-2,j}+2j^2 b R_{p,j-1}.
$$

Terms with zero coefficient are absent. This matches the pairwise
momentum and energy exchange of the control, not the full velocity-grid
operator in Gkeyll.

## Verification

[Independent quadrature](../../../../e1/tests/test_ladder.py) checks all
reconstructed moments through degree seven for known polynomial distributions.
[Solver checks](../../../../e1/gyrofluid/ladder/check.cpp) test the moment
transform, third-moment factors, truncated boundary integrals, isotropic
collision equilibria, semidiscrete energy and particle balances, and
agreement with one original four-moment step. Verify the raw Gram matrices
independently of the solver's Schur-complement implementation. For six
moments this check concerns the **implied fourth moments**; at nine and
twelve it concerns the evolved state. The Gram checks are necessary, not
sufficient, and apply to saved samples, not all intermediate stages.
