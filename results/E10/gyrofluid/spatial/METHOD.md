# E10 · Spatial DG equations and checks

[Design](PLAN.md) · [admission](ADMISSION.md) ·
[nodal update](../../../../e1/gyrofluid/spatial/dg.hpp) ·
[polarization](../../../../e1/gyrofluid/spatial/poisson.hpp) ·
[input adapter](../../../../e1/gyrofluid/spatial/cases.py).

## Reduction

Two gyrotropic species in three spatial dimensions. No velocity
mesh. Each cell has 8 spatial coefficients per scalar. 64 or 96
evolved numbers per cell versus 9,216 in the kinetic distribution,
not a measured speed ratio. Potential is derived, not evolved.
Use the [previous variables and units](../autonomous/METHOD.md)
and [raw-moment algebra](../hierarchy/METHOD.md):
parallel velocity v in species thermal units, w = v⊥²/2,
Rₚⱼ = ∫vᵖ wʲ f d³v. Retain all p+2j ≤ 2 (four) or ≤ 3 (six).
Use n, M, H = R₂₀/2 + R₀₁, P = R₀₁, then R₃₀, R₁₁.
Truncate the shifted Hermite × Laguerre expansion at the chosen
degree at each Gauss node for fluxes up to two degrees higher.
Both orders start with zero local central thirds. Six evolves them.
Four retains that algebraic closure, not the gradient rule in
the earlier finite-volume solver. The prior 13-field mean packets
cannot supply full third-moment spatial coefficients on both grids.

Keep the same axisymmetric Miller metric and magnetic drift
approximation, constant within each cell. With A the J-weighted
E×B velocity, D = r L êᶻ, C the curvature coefficient,
G the grad-B coefficient, σ the charge sign, r = vₛ/cₛ:

$$F_{pj}= A R_{pj} + D R_{p+1,j}
    + \sigma(C R_{p+2,j} + G R_{p,j+1}).$$

Use J ∂τRₚⱼ + ∇·Fₚⱼ = Sₚⱼ before collisions and injection, where

$$S_{pj}=-p[(\sigma D R_{p-1,j}+C R_{pj})\cdot\nabla\phi
       +(D R_{p-1,j+1}+\sigma C R_{p,j+1})\cdot\nabla\ln B]
       +j F_{pj}\cdot\nabla\ln B.$$

For H use F₂₀/2 + F₀₁ and −σF₀₀·∇φ, plus paired surface work.
This discretization does not carry over the finite-volume numerical
pressure redistribution. Collisions use the previous pair exchange
and matched Ornstein–Uhlenbeck action on higher moments.

## Spatial discretization

Store the tensor P1 polynomial through its values at the eight
reference Gauss points (±1/√3 along each axis). These values are
a change of basis, not eight independent cell averages. The code
uses the native modal ordering 1,x,y,z,xy,xz,yz,xyz and the
normalized eight-coefficient transform; native output divided by
√8 and channel scales. All modal cross terms are present.

For a line of two nodes with spacing parameter Δ, the derivative
is √3 (φ₊−φ₋)/Δ. The two endpoint extrapolation weights are
(1±√3)/2. With the diagonal Gauss mass, weak volume terms are
∓√3 (F₊+F₋)/Δ. Each shared face adds ∓2 F* /Δ times the
neighboring endpoint basis weights. F* is the mean of the two
extrapolated **flux** polynomials minus half the penalty speed
times the jump in the state polynomial. This differs from
evaluating nonlinear closures on a face trace. Nonphysical
traces still count against physical admission. The penalty uses
the largest of the four adjacent Gauss-node speeds,

$$|A| + |D|(|u|+2.3344142\sqrt t)
  + |C|(u^2+6t+4|u|\sqrt t) + 3.5 |G| h,$$

where coefficients denote normal components and t,h are the
parallel and perpendicular temperatures. This common dissipation
scale is not a proven characteristic bound for nonlinear states.
No slope limiter or positivity repair. Use SSPRK3. Reconstruct
the field at each stage. The first nonpositive or nonfinite
evolved node or mean stops the run. Check closure-implied fourth
moment Gram conditions on six at stages and saved outputs.
The first failure index encodes the RK input stage. Count face and
corner violations at saved observations, not continuously in time.

## Projection and work

Use the [all-eight charge projection](../hierarchy/SPATIAL.md):
a consistent continuous parallel mass solve with free segment
ends, followed by periodic bilinear perpendicular finite elements,
radial Dirichlet walls and grounded limiter corner at the two
end planes. Solve by Fourier transform in y and tridiagonal
factorization in x. Apply the approximate closed-line twist
after the perpendicular solve, then evaluate the trilinear
potential at every Gauss point. The shift uses linear overlap at
fixed cell x, not the exact sheared remap. Lower-end radial
continuity and reciprocity need not hold.

The same shift pairs the parallel ends of the closed region by two
fractional shared fluxes. At a paired face from a to b, deposit
−σ F₀₀* (φ_b−φ_a)/2 on each side (with the face measure). This
cancels the numerical transport contribution when the charge equation
is tested with φ. The volume work uses the same Gauss gradients
and fluxes as the weak number equation.

Define ρ = nᵢ−nₑ, φ = Lρ and diagnostic field energy
U = ⟨ρ,φ⟩/2, using the J-weighted quadrature. Compute a second
linear solve Lρ̇ for diagnostics only. It never feeds back into the
equations. The exact semidiscrete identity for kinetic plus field
energy is

$$\dot K+\dot U=I-D_{loss}+W_{source}-W_{loss}
   +\tfrac12(\langle\rho,L\dot\rho\rangle-\langle\dot\rho,L\rho\rangle).$$

Here I,D are injected and lost kinetic energy; the two W terms
are potential work of charge supplied and lost. The last term
measures nonreciprocity. Report the **full** discrepancy relative
to the four physical budget terms and separately the residual after
integrating this defect with RK weights 1/6,1/6,2/3. Neither small
budget error nor a necessary Gram check proves realizability.

Use the nearest interior node for each external face flux, not
an adaptive fallback. Radial boundaries absorb the outward parts
of both magnetic drift coefficients. Open parallel ends use the
[truncated path sheath](../autonomous/VARIANTS.md). Reference lost
kinetic energy to the face, shifting it by σ(φ_node−φ_face) times
lost particles, and count the remaining electrostatic debit at
φ_face. The momentum and third-moment integrals use the departure
Maxwellian. This mixed-reference closure need not correspond to a
single nonnegative face distribution. It is not a kinetic sheath.

Return inner particles through the normalized core source with
the previous 0.1–50 normalized source-temperature bounds. Recycle
at the ion wall loss rate for both species, temperature 0.1. No
state is clipped. Distinguish the requested 1 MW per species from
realized core heating, calculated from successive cumulative energy
integrals. This is not a measurement of native deposition.
