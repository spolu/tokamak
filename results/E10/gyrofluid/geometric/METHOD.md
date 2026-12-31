# E10 · One static geometry for polarization and transport

[Prediction](PLAN.md) · [moment equations](../spatial/METHOD.md) ·
[limiter operator](../limiter/METHOD.md) · [previous voltage test](../limiter/VOLTAGE.md)
· [source](../../../../e1/gyrofluid/geometric)

## What changes

Keep the previous state packets and velocities, worked on by exactly
the same two-species four- and six-moment equations. Reconstruct static
coefficients from one chart per shape; use no measured electric field,
thermal rate, future moment, phase, or neural dynamics. Compare against
[the previous 112 integrations](../limiter/README.md).

1. Infer nodal **static** J, B and transverse drift coefficients from
   their cell means. In periodic z invert the averaging map
   $(a_j+a_{j+1})/2$ with minimum norm. Project out the alternating
   mode when inferring the slope only. Use centred differences along
   x, second-order one-sided at both ends. Include the mixed xz
   coefficient from the radial derivative of the z slope. Match each
   supplied cell mean exactly up to quadrature roundoff. None of this
   joins the two open ends of a plasma field.
2. With $E_i=\rho_0 b_i/B$ a geometry coefficient, **not** the
   electric field, reconstruct Eᵧ,E_z periodically. Eₓ contains shear;
   use nonperiodic differences in z with one-sided ends for it.
   Derive the streaming and magnetic terms from those same nodal
   polynomials, rather than interpolating their products independently:

$$ L=\rho_0 J/(B E_z),\quad
   \ell=\nabla B/B,\quad G=E\times\ell,\quad
   C=\nabla\times E-G.$$

   Use coordinate derivatives of the reconstructed polynomials.
   This enforces the local product identities $G\cdot\ell=0$ and
   $LBE_z=\rho_0 J$. It does not impose exact discrete equilibrium:
   along z the maximum range of LB divided by its mean is 2.23% NT,
   1.13% PT across fixed radial Gauss points.
3. For each polarization plane scale the old positive definite
   xx,xy,yy tensor by reconstructed xx divided by old xx. This keeps
   the old tensor shape; it does not reconstruct the exact shear
   variation. Independently imposing periodicity on all components
   would give **negative** determinants, down to −1.08 × 10⁻⁹ NT
   and −1.17 × 10⁻⁹ PT. Minimum determinant after positive rescaling
   is 3.45 × 10⁻¹² across both charts. See [geometry.csv](geometry.csv).
4. Project J times the evolving charge at all eight Gauss points.
   The same J divides the transport update and weights charge work,
   particle counts, energy and sources. Fluxes already include J;
   surface ledgers do not multiply by J twice. Use geometry at the
   departure node for the wall flux. Keep the core and recycling
   profiles cell constant. Since the cell mean of J is preserved
   (max discrepancy 4.45 × 10⁻¹⁶), the integrated source profiles
   still have unit normalization. Fixed **unweighted** initial moments
   need not have identical **J-weighted** totals across geometries.
5. The numerical penalty-work intervention still uses weights
   proportional to n T∥, not J n T∥. These no longer imply identical
   fractional heating even within a cell, because neighboring nodes
   can have unequal J. Both splits give the same total work at fixed
   state. Continue to measure nonreciprocity of the field map:
   mass inversion, plane solves and twist do not in general define a
   self-adjoint operator.

## Before advancing

The [initial RHS](initial.csv) isolates the change at the PT upper
limiter node x12 y0 z15 b4. Heat-rate units below: eV/ns. The CSV uses
100 eV/µs (multiply by 0.1). Four and six agree at this instant.
The field-only and transport-only columns are counterfactuals at one
state, not separate time integrations or compatible energy schemes.

| Ny, frame | Legacy | Field only | Transport only | Coupled | Coupled, pressure split |
|---|---:|---:|---:|---:|---:|
| 24, 6 | −1.148 | −0.234 | −1.134 | −0.232 | +2.516 |
| 48, 5 | −1.079 | −0.209 | −1.066 | −0.207 | +2.447 |
| 48, 6 | −1.156 | −0.242 | −1.142 | −0.239 | +2.516 |

The [signed prediction](PLAN.md) passes 3/3: **79–81% less initial
cooling** under equal sharing. Almost all the change comes from the
field. The full tendency remains negative, unlike the pressure-split
variant. A [one-term sensitivity](../limiter/README.md) suggested
near cancellation; changing the field consistently also changes
acceleration, transport, speed estimates and boundary loss.
At the lower end (b0) equal-share coupled rates are +0.060, −0.026
and −0.347 eV/ns. No inference of sustained positivity.

The [independent real-space assembly](../../../../e1/gyrofluid/geometric/reference.py)
solves the continuous z mass matrix, then explicitly integrates and
solves the sparse periodic x,y Q1 systems, including the lower-end
post-shift. It agrees with the C++ potential to within 9 × 10⁻¹² V
on the five native starts, using charge only even at the two origins
rejected for fluid evolution. The zonal face and drop checks against
the [earlier diagnostic](../limiter/VOLTAGE.md) agree to 10⁻⁸ V.
[Initial gradient errors](gradient.csv) at the six nonzero target
modes are 6.1–9.1%. Five improve, PT 48 k22 worsens slightly. The
older estimate uses the continuous slope identity; the new result
uses the actual y-odd coefficient. Errors cover all cells.

All 27 admitted inputs pass the [semidiscrete checks](../../../../e1/gyrofluid/geometric/check.cpp)
at both velocity orders. The test suite also checks ellipticity,
coordinate shear, invariants, the old constant-geometry limit and
the shifted lower plane, not just the zonal mode.
