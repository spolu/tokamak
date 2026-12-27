# E10-C8-T · Why half the electron pressure drift?

**The simplest drift-wave theories explain the direction and much of the motion, but they do not predict ½ here.** Inside the last closed flux surface, the tested limits give an effective correction of **0.71–0.87** times the electron pressure drift. Half the drift is still the better overall predictor. The exception is informative: at binormal mode 3, a warm-ion formula beats the half rule in **14/16** simulations. At modes 4 and 5 it wins only **3/16** and **1/16**.

[Plan](PLAN.md) · [Warm-ion specification](FLR.md) · [Earlier finding](../diamagnetic/README.md) · [Measurements and reproduction](METHOD.md) · [Figure](theory.png)

![Predicted fractions of electron pressure drift in 16 runs and density phase skill by mode](theory.png)

## What rotates?

Measure the phase of each Fourier component of the **Gkeyll density pattern** in the periodic binormal direction y, at a fixed radius and location along the magnetic field. Predict how far it will move in 2 µs from the current state. In the [earlier study](../diamagnetic/README.md), a similar motion appeared in a pair of internal FAFT features. Here no network is needed for the primary test.

The observed rule is mean electric drift **E** plus half the signed electron pressure drift **S**. Both are binormal velocities, not radial particle fluxes. The factor ½ was rounded from a pilot estimate, not supplied by theory. We compare it with predictions using no newly fitted parameters. The 16 simulations are development cases in two geometry groups, not blind tests.

| Added to mean E×B | Closed density phase skill | Runs beating ½ |
|---|---:|---:|
| Nothing | 67.7% | 0/16 |
| Full pressure drift S | 71.6% | 0/16 |
| Temperature-related part H | 78.8% | 0/16 |
| Density-gradient part N | 86.9% | 1/16 |
| N with local polarization | 87.0% | 2/16 |
| N with the deck’s fixed polarization | 86.8% | 2/16 |
| Warm ions, no ion temperature gradient | 87.3% | 3/16 |
| Warm ions including ion temperature gradient | 87.3% | 3/16 |
| **½ S** | **89.8%** | — |

Median reduction in amplitude-weighted modal phase loss vs no motion. Sum modes 1–5 before taking each run’s ratio. **Not** the pointwise analytic-signal score of E10-C8-D. Half the pressure drift removes a further **69.5%** of the remaining error vs E alone (53.4–81.7%, 16/16) and **17.1%** vs the warm-ion gradient formula (13/16). The latter wins in `00045`, `00051` and `00226`. [All scores](scores.csv) · [Run-level results](cases.csv)

## Two ways a half could arise

Write $F=b_z/(JB)$ and use binormal means of electron perpendicular pressure $p$ and density $n$. Temperature $T=p/n$ is an energy and the electron charge is $-e$. Suppressing the bar on the mean geometry factor,

$$S=-\frac{F}{en}\partial_x p,\qquad N=-\frac{FT}{e}\partial_x\ln n,\qquad H=S-N.$$

In the continuum $H=-F\partial_xT/e$. In the measurement H is the exact remainder, including the small product-rule discrepancy of a discrete derivative. The density-gradient drift N, **not** S, sets the usual drift-wave frequency $\omega_{*e}=k_y N$.

Take a locally uniform flow, a plane wave proportional to $\exp[i(k_y y-\omega t)]$, adiabatic electron density response $e\tilde\phi/T$ and cold-ion polarization. Balancing the time derivative of the density plus polarization response against E×B advection of the background density gives

$$(\omega-k_y E)(1+b)\frac{e\tilde\phi}{T}=k_y N\frac{e\tilde\phi}{T},\qquad b=k_\perp^2\frac{m_i T}{e^2 B^2}.$$

Thus the predicted residual velocity is $N/(1+b)$. The full Doppler shift here is a local frame change, not the response of an arbitrary sheared equilibrium. See [Panico et al., §3, Eq. 3.13](https://doi.org/10.1017/S0022377824001624). For smooth gradients with $\eta_e=\partial_x\ln T/\partial_x\ln n$, the fraction of S becomes

$$\alpha=\frac{1}{(1+\eta_e)(1+b)}.$$

One half requires $(1+\eta_e)(1+b)=2$. For example, equal logarithmic density and temperature gradients can do it at very long wavelengths; polarization alone can do it at $k_\perp\rho_s=1$ with a flat temperature profile. **Neither explanation follows from the value ½ alone.** We evaluate the velocities directly, not ratios at points where gradients vanish.

### How large are these effects in the data?

Project each predicted correction onto S over the closed region. Weight by density amplitude at both endpoints and by $k^2$ to approximate sensitivity to displacement error. This is a descriptive projection of the formulas, not another fit to the observed phase.

| Correction | Median projection on S | Range over runs |
|---|---:|---:|
| N | 0.868 | 0.737–0.968 |
| N with local polarization | 0.768 | 0.686–0.874 |
| N with fixed polarization | 0.715 | 0.606–0.838 |
| Warm ions plus ion gradient | 0.711 | 0.637–0.823 |

The temperature-related remainder contributes **0.132** in this projection, not the 0.5 expected from equal gradient contributions. Median weighted $b$ is **0.068**, or **0.124** using the deck's polarization coefficient. Uniform weights give the same qualitative answer: 0.884 for N and 0.791 for warm ions including the gradient. These are averages over a broad spectrum. They do not rule out a local factor of ½.

### Does kinetic theory supply the missing factor?

Allowing finite ion gyroradius changes both the driving and polarization terms. In the collisionless small-trapped-fraction limit, [Helander, Proll & Plunk, Eq. 9](https://arxiv.org/pdf/1311.3095) give

$$\frac{\omega-k_y E}{k_y N}=\frac{\Gamma_0-\eta_i b_i(\Gamma_0-\Gamma_1)}{1+(T_e/T_i)(1-\Gamma_0)},\quad \Gamma_j=e^{-b_i}I_j(b_i),\quad b_i=b\,T_i/T_e.$$

This predicts wavelength and temperature-ratio dependence, not a constant ½. The two warm-ion variants differ little here. Where $T_i>T_e$, the gradient version wins against the half rule on 8/15 supported runs; where $T_i\le T_e$, 6/16. One run had no patches in the former stratum. These are **perpendicular** temperatures used as proxies in an isotropic theory.

Trapped electrons change the problem. The bounce-averaged response in [Eq. 13](https://arxiv.org/pdf/1311.3095) contains a resonance denominator $\omega' - \overline{\omega}_{de}$ and a velocity-dependent numerator $\omega' - \omega_{*e}^{T}$, with $\omega'=\omega-k_y E$. The magnetic drift, bounce orbit, mode structure and temperature gradient matter. That equation does not reduce to a universal half-pressure rule. The more general [slab dispersion, Landreman et al., Eq. A1](https://arxiv.org/pdf/1501.02980) also depends on parallel streaming and species response.

[Hoffmann et al., §§II and V](https://doi.org/10.1088/1741-4326/ae4eff) find a trapped-electron regime in their separate linear analysis, with a median peak near $k_y\rho_s=0.35$ and propagation in the electron diamagnetic direction at that scale. They did not identify this particular nonlinear phase coefficient. Their nonlinear Gkeyll deck retains finite-radius effects only in polarization with a fixed reference weight. **The warm-ion formula is a comparator, not an equation advanced by this deck.** Our local approximation also sets radial and parallel wave numbers to zero when estimating $k_\perp$; unresolved radial structure could increase it. No linear mode calculation or instability identification here.

## Where the rule breaks

- **Wavelength:** mode 3 favors the warm-ion gradient prediction by a median **21.4%** in remaining loss. The same formula costs **34.9%** at mode 4 and **50.2%** at mode 5. The pooled result hides the reversal. These are cycles in the simulated sector, not full-torus mode numbers.
- **Region:** outside the last closed surface, ½ S beats E alone only 9/16 times (47.1% vs 45.7% median skill). H alone gives 52.9% and beats ½ S in 15/16. The closed-region argument need not apply on field lines ending at the sheath.
- **Signal:** on closed surfaces ½ S gives 85.6% for both the learned pair and potential. N alone gives 82.5% and 85.8%, respectively. The same ordering does not hold for every observable.
- **Power and geometry:** closed-density skill of the half rule falls from 92.1% at 0.1 MW to 85.3% at 5 MW. It is 88.7% at κ=1.2 and 91.8% at κ=1.8; |δ| changes with κ, so this is not an isolated elongation effect.

**Next:** [I](../identification/PLAN.md) subtracts motion at the same location at two times. This cancels any fixed spatial correction and asks whether *changes* in pressure predict *changes* in phase. [R](../replication/PLAN.md) tests the fixed rule on 220 training simulations, separating the eight original pilots. Neither requires new simulator runs.
