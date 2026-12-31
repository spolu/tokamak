# E10 hierarchy · mixed fourth-moment work correction

Code review during the first panel found that the **numerical pressure
exchange**, unlike the transport flux, still used the six-moment reduction
of one magnetic term at orders 9 and 12. This alters the split of energy
between parallel and perpendicular motion, not the total energy equation.
A global budget check cannot detect it.

Write Rₚⱼ = ∫vᵖwʲ f, u = R₁₀/n, P = R₀₁, t = T∥, q = R₁₁ − uP.
The force on parallel momentum includes −σ R₁₁ C·∇ln B, whereas perpendicular
energy receives +σ R₂₁ C·∇ln B. Subtract perpendicular and mean flow work
from total kinetic work. The multiplier of −σ C·∇ln B in parallel *internal*
energy is

    R₂₁ − uR₁₁ = Pt + u q + n ⟨[(v−u)²−t] (w−P/n)⟩.

The last term vanishes by construction up to six moments. It is an
independent fourth moment at nine and twelve. The first implementation
omitted it when computing the reference for the [shared numerical
work](../autonomous/PRIMARY.md). The corrected version uses the full
difference, tested independently with a nonzero mixed coefficient.
No change to the polarization, collision, sheath, heating, initial states,
grids, times or scoring windows.

**Separate follow-up:** preserve the first 48 attempts at revision
`fab6027`, including all errors. Run the 24 changed order-9 and order-12
cases only, matching the original packets and clocks. Report both versions
and the effect of this correction on each comparison. Extend the budget
log with signed pressure exchange, recycled particle count and a breakdown
of the energy budget. The [inadmissible late test](ADMISSION.md) stays
rejected. No convergence or long-time transport claim.
