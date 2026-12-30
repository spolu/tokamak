# Which four-moment equations?

A long-wavelength, electrostatic reduction of the scan, **not** a port of
FELTOR or a reproduction of the full electromagnetic, finite-Larmor-radius
system of [Wiesenberger & Held (2022)](https://doi.org/10.1088/1742-6596/2397/1/012015).
Compare their §§4.2–4.6 and Eqs. 41–42. Our kinetic characteristics and
fixed polarization coefficient target [Hoffmann et al.](https://doi.org/10.1088/1741-4326/ae4eff)
and the [published input deck](https://github.com/gkeyllorg/gkyl-paper-inp/blob/bcb47342f9c05f0fdf09491f557de6f181ff9c73/2026_PRL_tcv_miller_scan/tcv_miller_scan_input.c).
The [upstream executions](UPSTREAM.md) are separate problems.

## State and units

E0 provides cell means, not the DG coefficients. Start from exactly one
archived frame. Per species the physical state is number density M₀,
parallel momentum mM₁, total kinetic energy m(M₂∥ + M₂⊥)/2 and perpendicular
pressure mM₂⊥/2. Subtract the last two to recover parallel energy; do not
subtract parallel flow energy twice. We use 2 × 10¹⁹ m⁻³, T₀ = 100 eV,
100 V and vₛ = √(eT₀/mₛ) as reference units. Lengths in metres, time
τ = cₛt with cₛ = vᵢ. In normalized units:

$$U=(n,M,H,P)=\left(n,nu,\frac{n(u^2+T_\parallel)}{2}+P,nT_\perp\right).$$

Use both species, physical mass ratio, signs σ = −1,+1. Reconstruct the
potential from the charge even at t = 0 (equal densities give zero, native
φ below 10⁻⁶ V). No velocities drawn from a fitted distribution at startup.
[Adapter and wire format](../../../../e1/gyrofluid/start.py) ·
[fluxes and collision algebra](../../../../e1/gyrofluid/four.hpp) ·
[discretization](../../../../e1/gyrofluid/four.cpp).

## Fluxes

Let J be the spatial Jacobian, b the magnetic unit vector, z the field-line
angle and b_z its covariant component. Set r = vₛ/cₛ, ρ₀ = mᵢcₛ/e, L = J/b_z.
Use the actual Miller metric and field, not a circular fit. The following
contravariant coefficients include J:

$$A=\rho_0 J\, b\times\nabla\phi/B,\quad D=rL\,\hat e^z,\quad C=\rho_0 J\,\nabla\times b/B,\quad G=\rho_0 J\, b\times\nabla\ln B/B.$$

Here D has only a z component. Write t = T∥, h = T⊥ and let q, w be the
central third moments of parallel velocity cubed and of parallel velocity
times perpendicular energy, respectively (q is **twice** parallel conductive
energy flux in species units). The parallel raw moments and mixed moments are

$$W=n(u^2+t),\quad K=nu(u^2+3t)+q,\quad R=n(u^4+6u^2t+3t^2)+4uq,$$

$$V=uP+w,\qquad B_m=hW+2uw,\qquad B_p=2hP.$$

These are bi-Maxwellian central fourth moments. They do not reconstruct the
distribution or guarantee realizability of arbitrary heat fluxes. For each
coordinate face the inviscid fluxes are

$$\Gamma=An+DM+\sigma(CW+GP),$$

$$\Pi=AM+DW+\sigma(CK+GV),$$

$$F_P=AP+DV+\sigma(CB_m+GB_p),$$

$$F_H=F_P+\tfrac12(AW+DK+\sigma(CR+GB_m)).$$

The equations have the form J∂τ U + ∂ₐ Fᵃ = S + J(collision + injection).
The number source Sₙ is zero and the remaining continuum forces are

$$S_M=-\sigma nD\cdot\nabla\phi-M C\cdot\nabla\phi-P D\cdot\nabla\ln B-\sigma V C\cdot\nabla\ln B,$$

$$S_H=-\sigma\Gamma\cdot\nabla\phi,\qquad S_P=F_P\cdot\nabla\ln B.$$

The primary scheme discretizes S_H via electric work of the numerical number
flux and S_P by transport of P/B. It does **not** reduce exactly to the
continuum thermal-energy equation after discretization. [Failure analysis
and subsequent numerical exchange](PRIMARY.md).

## Heat and collisions

We implement a local gradient **model of the form** of Eq. 41, not its
unique calibration. No neural or measured conductivity. Put

$$\ell=\ell_0/(1+\ell_0\nu/(v_s\sqrt t)),\qquad
q=-n\sqrt{t}\,\ell\,\nabla_\parallel t,\qquad
w=-n\sqrt{t}\,\ell\,\nabla_\parallel h/3.$$

Here ν is the sum of physical self and cross rates, ∇∥ = (L/J)∂z and
ℓ₀ = 0.5 m, an assumed free-path cap, **not** a flux or temperature floor.
At parallel interfaces use two-point temperature differences and mean
conductivity. At cell centres use limited gradients. No relative-current
term from Eq. 42, collisionless Landau operator or independent heat-flux
evolution. The earlier [diagnostics](../HEAT.md) do not supply forcing.

The [collision routine](../../../../e1/gyrofluid/four.hpp) uses a Coulomb
rate estimate with fixed log Λ = 14 and multiplier 1/2. Pair drag conserves
mass-weighted momentum; frictional heating, thermal exchange and relaxation
toward (T∥ + 2T⊥)/3 preserve summed kinetic energy. This is not Gkeyll's
velocity-space Lenard–Bernstein update, nor the complete collisional and
neutral model of Wiesenberger & Held.

## Field and time integration

With reference field 1.129 T and fixed reference densities the normalized
perpendicular solve at a parallel node is

$$-\partial_a\!\left[J(1+m_e/m_i)(\rho_0/B_{ref})^2 g^{ab}\partial_b\phi\right]
=J(n_i-n_e),\quad a,b\in\{x,y\}.$$

We load charge onto z faces with the transpose of linear interpolation
back to cell centres, including the fractional twist. Open ends have half
the dual volume. Use a Hermitian finite-volume operator with cross metric,
Fourier transform in y and tridiagonal elimination in x. Ground both radial
boundaries and the radial separatrix face **only at z = ±π**. Use the
[deck shift](../../sep/TRACE.md) +1.5q periods for the lower donor, sharing
the same split flux between the two cells. This mass-lumped linear scheme
is not the archive's finite-element projection. The original independent
cell-plane inversion failed the parallel checkerboard test in practice.

Minmod linear reconstruction of primitive variables, local Rusanov flux,
SSPRK(3,3), double precision. Recompute the field, losses, sources, rates
and budgets at each stage. 250 substeps/output; saved 2 µs cadence is not
the integration timestep. With J weighting the field map is symmetric, so
half the integrated charge times potential is the polarization energy.
Include that energy, external particle/energy sources, potential work on
injection, radial and sheath losses in global checks. No step rejection or
positivity clipping. [Tests](../../../../e1/gyrofluid/check.cpp).

## Boundaries and sources

* Periodic y. Connect x cells 0–11 across the twist. For x = 12–35 at the
  parallel ends use half-space Maxwellian losses above the electrostatic
  barrier and reflected stress below it. Not kinetic sheath traces. Radial
  faces absorb outward curvature and grad-B flux components separately;
  omit the normal E×B flux at grounded radial faces. This approximation
  does not integrate a velocity-dependent combined radial cutoff.
* Inject each species' inner radial losses at x = 0 with z centres +π/2
  for electrons and −π/2 for ions. Target lost kinetic power plus one sixth
  of 1 MW per species in the 120° sector. **Correction: the benchmark
  used this value, but the [actual deck target](POWER.md) is six times
  larger.** Use the deck's **source**
  temperature interval 10–5,000 eV and log actual heating. No adjustment of
  evolved temperatures. Recycle the outgoing ion count from the outer wall
  and both sheaths into both species at 10 eV, centred at x = 0.02 m, z = π.
  Normalize cell-integrated Gaussians with J; no velocity-grid truncation,
  DG projection or source-tail floor. Only the solver's own losses feed back.
* Compare with the [E0 convention](../../../../e1/freerun/radial.py) on the
  34 interior radial cells at z index 8. The archive's one-sided y endpoints,
  trapezoidal weights and signed conductive covariances differ from the
  solver's periodic face fluxes. Keep these diagnostic and dynamical fluxes
  distinct. [Scoring code](../../../../e1/gyrofluid/benchmark.py).
