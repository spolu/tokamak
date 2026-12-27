# E10-C8-T · Secondary finite-ion-radius checks

After reading [Helander, Proll & Plunk, Eqs. (9), (13)](https://arxiv.org/pdf/1311.3095), before computing [T](PLAN.md) scores: include two no-fit kinetic comparators **on the closed region**. Use Γⱼ=exp(−bᵢ) Iⱼ(bᵢ), bᵢ=b Tᵢ/Tₑ with the local b from the plan and Tₛ=p̄⊥ₛ/n̄ₛ. Evaluate

    [N Γ₀ − M bᵢ (Γ₀ − Γ₁)] / [1 + (Tₑ/Tᵢ)(1 − Γ₀)]

pointwise before patch averaging. One arm sets M=0, one uses M=−mean_y(F) (Tₑ/e) (∂x Tᵢ)/Tᵢ, converted to displacement like N. The latter is N ηᵢ in the quasineutral, smooth-density approximation, without dividing by the density gradient. Keep all signed inputs and flag the whole comparison if nonpositive mean temperatures invalidate it. Report the two temperature ratio strata split at Tᵢ/Tₑ=1 if supported; otherwise show ratios by run. For T's mechanism check project N, H and each theoretical correction on S with uniform patch weights and, separately, density endpoint Fourier amplitude product weights times k² (small displacement-error approximation). Do not fit on these projections.

These are collisionless, small trapped-fraction slab limits, **not** the solver dispersion relation. No arbitrary radial wavelength, trapped fraction, collision rate or spectral peak selection. No model selection or changes to I/R.
