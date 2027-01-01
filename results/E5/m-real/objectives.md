# Single-step auxiliary losses

**Only the first auxiliary term is active.** The [weight comparison](PLAN.md) changes its coefficient, not the architecture. Terms 2–5 are proposals, not training configuration or measured improvements. All use one prediction from an observed or startup-padded history, never a sequence of model calls.

Let $u$ be the physical next frame and $\hat u$ its prediction, $q$ one of nine fields, and $\sigma_q$ its training standard deviation. Angle brackets average over the batch and indicated indices. The baseline uses all cells:

$$L_0=\left\langle \frac{(\hat u_q-u_q)^2}{\sigma_q^2}\right\rangle_{q,x,y,z}.$$

## 1. Moment realizability — active

For each species use $n_*=\sigma_{M_0}$ and $v_*^2=\sigma_{M_{2\parallel}}/n_*$. At each cell define

$$a=\frac{\hat M_0}{n_*},\qquad b=\frac{\hat M_1}{n_*v_*},\qquad c=\frac{\hat M_{2\parallel}}{n_*v_*^2},\qquad d=\frac{\hat M_{2\perp}}{n_*v_*^2}.$$

$$\ell=\frac{a+c}{2}-\sqrt{\left(\frac{a-c}{2}\right)^2+b^2},\quad [w]_+=\max(w,0).$$

$$L_R=\frac12\left\langle[10^{-4}-\ell]_+^2+[10^{-4}-d]_+^2\right\rangle_{s,x,y,z},\qquad L=L_0+\lambda_R L_R.$$

$\ell$ is the smaller eigenvalue of the symmetric matrix with diagonal $(a,c)$ and off-diagonal $b$. This encourages $M_0>0$, $M_0M_{2\parallel}>M_1^2$ and $M_{2\perp}>0$ without dividing by predicted density. The [FP32 implementation](../../../e1/forecast/realizability.py) penalizes violations; it does not guarantee positivity. A and D used 0 and 1. The new fits use 0.1 and 0.3. Validation remains unpenalized.

## 2. Radial normalization — proposed

$$L_{\mathrm{radial}}=\left\langle\frac{(\hat u_q-u_q)^2}{\sigma_{q,x}^2+\epsilon_q^2}\right\rangle_{q,x,y,z}.$$

Measure $\sigma_{q,x}$ at each radius instead of across the entire volume. A positive fixed floor $\epsilon_q$ limits amplification of quiet regions. This changes the relative weight of errors, not the realizability conditions. No cells are removed.

## Single-frame midplane terms — proposed

Use the 34 interior radial cells at the outboard midplane. A bar denotes a binormal average at one radius and time with normalized Jacobian and trapezoid weights. For a quantity $f$, define $\Delta f=f(\hat u)-f(u)$. Each $S$ below is a fixed positive scale for that observable and radius, not the current target magnitude. Estimate all scales from training data only. The floors, scales and objective coefficients for these proposals have not been selected.

### 3. Thermal energy profile

$$U_s=\frac{m_s}{2}\left(M_{2\parallel,s}+M_{2\perp,s}-\frac{M_{1,s}^2}{M_{0,s}}\right),\qquad L_T=\left\langle\frac{(\Delta\overline{U_s})^2}{S_{U,s,x}^2}\right\rangle_{s,x}.$$

This targets mean energy rather than eddy phase. In the [moment convention](../../../e0/moment9.py), the perpendicular moment already includes both perpendicular degrees of freedom. Exact thermal energy requires positive density. With an unconstrained head, a division-free alternative is $K_s=m_s(M_{2\parallel,s}+M_{2\perp,s})/2$. Replace $U_s$ by $K_s$ in both prediction and target, with its own training scale. This measures **total kinetic energy including parallel flow**, not thermal energy alone.

### 4. Radial E×B drift

$$v_r(\phi)=\frac{b_y\partial_z\phi-b_z\partial_y\phi}{J B},\qquad L_v=\left\langle\frac{\overline{(\Delta v_r)^2}}{S_{v,x}^2}\right\rangle_x.$$

Use the same geometry, covariant unit-field components, Jacobian and [finite differences](../../../e1/freerun/radial.py) for model and reference. This compares local signed velocity before averaging, not potential amplitude or mean flow alone.

### 5. Instantaneous turbulent particle flux

$$\Gamma_x=\overline{(n_e-\overline{n_e})(v_r-\overline{v_r})},\qquad L_\Gamma=\left\langle\frac{(\Delta\Gamma_x)^2}{S_{\Gamma,x}^2}\right\rangle_x.$$

Compute each covariance from its own density and potential. Subtract the signed fluxes before squaring. Reversed and near-zero fluxes remain measurable. This spatial covariance is not the 100-frame transport diagnostic, which also includes time variation of the binormal means.

All proposals reuse the single model output. Additional reductions and derivatives still have a cost. None establishes that an autonomous forecast will preserve heating response, turbulent transport or long-term stability.
